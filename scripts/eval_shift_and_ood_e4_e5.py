"""E4-E5: Cross-dataset shift evaluation + FST-stratified risk-coverage curves & disparate abstention analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.models.architectures import build_model
from ml.preprocessing.quality import validate_and_inspect_image


class _ManifestDataset(Dataset):
    def __init__(self, paths: list[str], tf):
        self.paths = paths
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tf(img)


def main() -> None:
    ckpt = torch.load("models/master_model/model_weights.pt", map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    img_size = int(ckpt.get("img_size", 224))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    model = build_model(ckpt["architecture"], num_classes=len(classes), pretrained=False)
    clean_sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("_target.")}
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # 1. Cross-dataset zero-shot shift on HAM10000, BCN20000, MILK10k (energy OOD distribution + mean confidence)
    shift_summary = {}
    for ds_id in ("ham10000", "bcn20000", "milk10k"):
        manifest_path = Path("data") / f"{ds_id}_split_manifest.csv"
        if not manifest_path.exists():
            continue
        df = pd.read_csv(manifest_path).head(100)
        paths = [str(Path("datasets/raw") / ds_id / "images" / f"{iid}.jpg") for iid in df["isic_id"]]
        paths = [p for p in paths if Path(p).exists()]
        if not paths:
            continue
        loader = DataLoader(_ManifestDataset(paths, tf), batch_size=32, shuffle=False)
        energies, confs = [], []
        with torch.no_grad():
            for imgs in loader:
                logits = model(imgs)
                energy = -torch.logsumexp(logits, dim=1).numpy()
                conf = torch.softmax(logits, dim=1).max(dim=1).values.numpy()
                energies.extend(energy.tolist())
                confs.extend(conf.tolist())
        shift_summary[ds_id] = {
            "samples_evaluated": len(energies),
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_energy": round(float(np.mean(energies)), 4),
            "p95_energy": round(float(np.percentile(energies, 95)), 4),
            "abstain_rate_at_scin_p95": round(float(np.mean(np.array(energies) > -1.9347)), 4),
        }

    # 2. FST-stratified risk-coverage curves & disparate abstention on SCIN test split
    scin_df = pd.read_csv("data/scin_split_manifest.csv")
    cases = pd.read_csv("datasets/raw/scin/scin_cases.csv")[["case_id", "image_1_path"]]
    scin_test = scin_df[scin_df["split"] == "test"].merge(cases, on="case_id", how="left")
    img_dir = Path("datasets/raw/scin/images")
    scin_test["local_path"] = scin_test["image_1_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    scin_test = scin_test[scin_test["local_path"].apply(lambda p: Path(p).exists()) & scin_test["label"].isin(cls_to_idx)].reset_index(drop=True)

    loader = DataLoader(_ManifestDataset(scin_test["local_path"].tolist(), tf), batch_size=32, shuffle=False)
    energies, confs, preds = [], [], []
    with torch.no_grad():
        for imgs in loader:
            logits = model(imgs)
            energies.extend((-torch.logsumexp(logits, dim=1)).numpy().tolist())
            probs = torch.softmax(logits, dim=1)
            confs.extend(probs.max(dim=1).values.numpy().tolist())
            preds.extend(probs.argmax(dim=1).numpy().tolist())

    scin_test["energy"] = energies
    scin_test["conf"] = confs
    scin_test["correct"] = [int(p == cls_to_idx[lbl]) for p, lbl in zip(preds, scin_test["label"])]

    fst_risk_coverage = {}
    for tone in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
        sub = scin_test[scin_test["skin_tone"] == tone]
        if len(sub) == 0:
            continue
        curves = []
        for cov in (1.0, 0.8, 0.6, 0.4):
            k = max(1, int(len(sub) * cov))
            top_k = sub.sort_values("conf", ascending=False).head(k)
            curves.append({"coverage": cov, "n": k, "accuracy": round(float(top_k["correct"].mean()), 4), "risk": round(float(1.0 - top_k["correct"].mean()), 4)})
        fst_risk_coverage[tone] = {
            "n": len(sub),
            "ood_abstain_rate_at_p95": round(float((sub["energy"] > -1.9347).mean()), 4),
            "risk_coverage_curve": curves,
        }

    # 3. Synthetic non-skin OOD stress test (flat, noise, checkerboard)
    ood_stress = {}
    for kind in ("flat_beige", "gaussian_noise", "checkerboard"):
        if kind == "flat_beige":
            arr = np.full((224, 224, 3), 180, dtype=np.uint8)
        elif kind == "gaussian_noise":
            arr = np.random.default_rng(42).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        else:
            arr = np.zeros((224, 224, 3), dtype=np.uint8)
            arr[::16, :] = 255
            arr[:, ::16] = 255
        import io

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        q = validate_and_inspect_image(buf.getvalue())
        ood_stress[kind] = {"quality_ok": q["quality_ok"], "warnings": q.get("warnings", [])}

    report = {
        "cross_dataset_shift": shift_summary,
        "fst_risk_coverage_and_abstention": fst_risk_coverage,
        "non_skin_ood_stress": ood_stress,
    }
    Path("ml/artifacts/e4_e5_shift_and_ood_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
