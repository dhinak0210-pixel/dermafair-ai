"""Evaluate the deployed 117-class Master Model on the held-out SCIN test split and compute real metrics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.architectures import build_model
from scripts.train_scin_fairness_gpu import _download_one, _map_fst, _parse_top_label


class EvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["local_path"]).convert("RGB")
        return self.tf(img), int(row["label_idx"]), str(row["skin_tone"])


def main() -> None:
    ckpt_path = Path("models/master_model/model_weights.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    img_size = int(ckpt.get("img_size", 224))
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    data_dir = Path("datasets/raw/scin")
    cases = pd.read_csv(data_dir / "scin_cases.csv")
    labels = pd.read_csv(data_dir / "scin_labels.csv")
    df = cases.merge(labels, on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    df = df.dropna(subset=["label", "image_1_path"]).copy()
    df = df[df["label"].isin(cls_to_idx)].copy()

    fst_raw = df.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(df.get("fitzpatrick_skin_type", "UNANNOTATED"))
    df["skin_tone"] = fst_raw.apply(_map_fst)
    df["label_idx"] = df["label"].map(cls_to_idx)

    # Check local cached images first; only fetch missing test images if needed
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    df["local_path"] = df["image_1_path"].apply(lambda p: str(img_dir / Path(str(p)).name) if (img_dir / Path(str(p)).name).exists() else None)
    missing = df[df["local_path"].isna()]
    if len(missing) > 0:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=16) as pool:
            fetched = list(pool.map(_download_one, [(str(p), img_dir) for p in missing["image_1_path"]]))
        df.loc[missing.index, "local_path"] = fetched

    df = df.dropna(subset=["local_path"]).reset_index(drop=True)
    counts = df["label_idx"].value_counts()
    df = df[df["label_idx"].isin(counts[counts >= 2].index)].reset_index(drop=True)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _tr_idx, te_idx = next(splitter.split(df, df["label_idx"]))
    df["split"] = "train"
    df.loc[te_idx, "split"] = "test"
    Path("data").mkdir(parents=True, exist_ok=True)
    df[["case_id", "label", "skin_tone", "split"]].to_csv("data/scin_split_manifest.csv", index=False)

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(EvalDataset(test_df, tf), batch_size=32, shuffle=False)

    model = build_model(ckpt["architecture"], num_classes=len(classes), pretrained=False)
    clean_sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("_target.")}
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    all_probs, all_y, all_tones = [], [], []
    top5_hits = 0
    with torch.no_grad():
        for imgs, ys, tones in loader:
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).numpy()
            all_probs.append(probs)
            all_y.extend(ys.tolist())
            all_tones.extend(list(tones))
            top5 = torch.topk(logits, k=min(5, len(classes)), dim=1).indices
            top5_hits += sum(int(ys[i]) in top5[i].tolist() for i in range(len(ys)))

    probs_np = np.vstack(all_probs)
    y_true = np.array(all_y)
    y_pred = np.argmax(probs_np, axis=1)

    acc = round(float(accuracy_score(y_true, y_pred)), 4)
    top5_acc = round(float(top5_hits / max(1, len(y_true))), 4)
    bal_acc = round(float(balanced_accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    ece = expected_calibration_error(probs_np, y_true)
    fairness = compute_subgroup_fairness(y_true, y_pred, probs_np, all_tones)

    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    cfg = {
        "master_model_name": "dermafair_master_114_v1",
        "selected_architecture": ckpt["architecture"],
        "is_ensemble": False,
        "num_classes": len(classes),
        "dataset": "scin",
        "is_synthetic": False,
        "img_size": img_size,
        "test_samples": len(y_true),
        "test_accuracy": acc,
        "test_top5_accuracy": top5_acc,
        "test_balanced_accuracy": bal_acc,
        "test_macro_f1": macro_f1,
        "test_ece": ece,
        "ood_energy_threshold_p95": float(ckpt.get("ood_energy_threshold", -1.9347)),
        "model_size_mb": size_mb,
    }
    Path("models/master_model/model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    entry = {
        "architecture": "dermafair_master_114_v1",
        "backbone_architecture": ckpt["architecture"],
        "dataset": "scin (117 skin conditions, SCIN Data Use Public License)",
        "is_synthetic": False,
        "test_samples": len(y_true),
        "accuracy": acc,
        "top5_accuracy": top5_acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "ece": ece,
        "model_size_mb": size_mb,
        "fairness": fairness,
    }
    Path("ml/artifacts/evaluation_summary.json").write_text(
        json.dumps({"classes": classes, "master_model": cfg, "models": [entry]}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
