"""Train a Multi-Dataset 100+ Class Master Model across all 6 publicly accessible real datasets:
  1. SCIN (Google Research, all 3 views)
  2. HAM10000 (ISIC collection 212)
  3. PAD-UFES-20 (ISIC collection 406)
  4. BCN20000 (ISIC collection 249)
  5. MILK10k (ISIC collection 425)
  6. ISIC Archive Public (general public images)

Explicitly excludes:
  - DDI (REQUIRES_INSTITUTIONAL_ACCESS via Stanford AIMI DUA)
  - Fitzpatrick17k (PENDING_EXTERNAL_DOWNLOAD; broken external dermaamin links)
  - Synthetic Demo Fixture (never mix synthetic fixtures into real clinical training)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import DenseNet121_Weights, densenet121

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.multimodal_ensemble import ModelEMA
from scripts.run_multiseed_mitigations import fit_temperature
from scripts.scale_datasets_e1 import scale_collection
from scripts.train_100plus_master import load_scin_100plus, set_seed, topk_acc

ISIC_COLLECTIONS = {
    "ham10000": 212,
    "bcn20000": 249,
    "pad_ufes_20": 406,
    "milk10k": 425,
}

# Canonical label harmonization for ISIC diagnoses -> SCIN-compatible condition names
DIAG_HARMONIZE = {
    "melanoma": "Melanoma",
    "nevus": "Melanocytic Nevus",
    "melanocytic nevus": "Melanocytic Nevus",
    "basal cell carcinoma": "Basal cell carcinoma",
    "squamous cell carcinoma": "SCC/SCCIS",
    "actinic keratosis": "Actinic Keratosis",
    "seborrheic keratosis": "Seborrheic Keratosis",
    "solar lentigo": "Solar Lentigo",
    "lichenoid keratosis": "Lichenoid Keratosis",
    "dermatofibroma": "Dermatofibroma",
    "vascular lesion": "Vascular Lesion",
}


class MultiDatasetImageSet(Dataset):
    def __init__(self, paths: list[str], y: np.ndarray, groups: list[str], tf: transforms.Compose):
        self.paths = paths
        self.y = torch.tensor(y, dtype=torch.long)
        self.groups = groups
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.tf(Image.open(self.paths[idx]).convert("RGB"))
        return img, self.y[idx], self.groups[idx]


def load_isic_manifests(target_per_collection: int = 800) -> pd.DataFrame:
    rows = []
    seen_hashes: set[str] = set()
    for ds_id, col_id in ISIC_COLLECTIONS.items():
        try:
            scale_collection(
                ds_id,
                {"collection_id": col_id, "target": target_per_collection, "license": "CC-BY-NC-4.0"},
                target_per_collection,
                seen_hashes,
            )
        except Exception as exc:
            print(f"[warn] collection {ds_id} skipped/partial: {exc}")
        manifest = Path(f"data/{ds_id}_split_manifest.csv")
        if manifest.exists():
            mdf = pd.read_csv(manifest)
            for _, r in mdf.iterrows():
                raw_lbl = str(r.get("diagnosis_3") or r.get("diagnosis_1") or r.get("original_label") or "").strip()
                norm = DIAG_HARMONIZE.get(raw_lbl.lower(), raw_lbl.title() if raw_lbl else "")
                lp = str(r.get("image_path", ""))
                if norm and norm.lower() != "unknown" and lp and Path(lp).exists():
                    rows.append({
                        "local_path": lp,
                        "label": norm,
                        "case_id": f"{ds_id}:{r.get('lesion_id', lp)}",
                        "skin_tone": str(r.get("skin_tone", "UNANNOTATED") or "UNANNOTATED"),
                        "source_dataset": ds_id,
                    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-cases", type=int, default=3)
    parser.add_argument("--isic-per-collection", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.check_only:
        print(json.dumps({"device": device, "collections": list(ISIC_COLLECTIONS.keys()) + ["scin"]}, indent=2))
        return
    if device != "cuda":
        raise SystemExit("CUDA GPU required. Run on Colab T4 via notebooks/colab_train_multidataset_100plus.ipynb.")

    set_seed(args.seed)
    scin_tr, scin_va, scin_te, _ = load_scin_100plus(Path("datasets/raw/scin"), min_cases_per_class=args.min_cases, seed=args.seed)
    scin_all = pd.concat([scin_tr, scin_va, scin_te], ignore_index=True)[["local_path", "label", "case_id", "skin_tone"]]
    scin_all["source_dataset"] = "scin"

    isic_df = load_isic_manifests(target_per_collection=args.isic_per_collection)
    full_df = pd.concat([scin_all, isic_df], ignore_index=True).drop_duplicates(subset=["local_path"]).reset_index(drop=True)

    counts_case = full_df.groupby("label")["case_id"].nunique()
    classes = sorted(counts_case[counts_case >= args.min_cases].index.tolist())
    full_df = full_df[full_df["label"].isin(classes)].copy()
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    full_df["y"] = full_df["label"].map(cls_to_idx)

    rng = np.random.default_rng(args.seed)
    tr_c, va_c, te_c = set(), set(), set()
    for _, grp in full_df.groupby("label"):
        cids = np.sort(grp["case_id"].unique())
        rng.shuffle(cids)
        n = len(cids)
        if n == 1:
            tr_c.add(cids[0])
        elif n == 2:
            tr_c.add(cids[0])
            te_c.add(cids[1])
        else:
            n_tr = max(1, int(0.70 * n))
            n_va = max(1, int(0.15 * n))
            tr_c.update(cids[:n_tr])
            va_c.update(cids[n_tr : n_tr + n_va])
            te_c.update(cids[n_tr + n_va :])

    df_tr = full_df[full_df["case_id"].isin(tr_c)].reset_index(drop=True)
    df_va = full_df[full_df["case_id"].isin(va_c) & ~full_df["case_id"].isin(tr_c)].reset_index(drop=True)
    df_te = full_df[full_df["case_id"].isin(te_c) & ~full_df["case_id"].isin(tr_c | va_c)].reset_index(drop=True)
    print(f"Multi-dataset 100+ classes={len(classes)} | train={len(df_tr)} | val={len(df_va)} | test={len(df_te)}")
    print("Sources:", full_df["source_dataset"].value_counts().to_dict())

    tf_tr = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandAugment(num_ops=2, magnitude=6),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_va = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(MultiDatasetImageSet(df_tr["local_path"].tolist(), df_tr["y"].values, df_tr["skin_tone"].tolist(), tf_tr),
                           batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(MultiDatasetImageSet(df_va["local_path"].tolist(), df_va["y"].values, df_va["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(MultiDatasetImageSet(df_te["local_path"].tolist(), df_te["y"].values, df_te["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    counts = np.bincount(df_tr["y"].values, minlength=len(classes)).astype(np.float32)
    cls_w = torch.tensor(np.where(counts > 0, np.sqrt(counts.sum() / np.maximum(counts, 1.0)), 0.0), dtype=torch.float32, device=device)
    cls_w = cls_w / cls_w.mean().clamp_min(1e-6)

    model = densenet121(weights=DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, len(classes))
    model = model.to(device)
    ema = ModelEMA(model, decay=0.992)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    for _ in range(args.epochs):
        model.train()
        for imgs, y, _ in tr_loader:
            imgs, y = imgs.to(device), y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=True):
                loss = F.cross_entropy(model(imgs), y, weight=cls_w, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
        sched.step()

    def predict(loader: DataLoader):
        ema.ema.eval()
        logits_all, y_all, g_all = [], [], []
        with torch.no_grad():
            for imgs, y, g in loader:
                logits_all.append(ema.ema(imgs.to(device)).cpu().numpy())
                y_all.append(y.numpy())
                g_all.extend(list(g))
        return np.concatenate(logits_all, axis=0), np.concatenate(y_all, axis=0), g_all

    va_logits, y_va, _ = predict(va_loader)
    te_logits, y_te, g_te = predict(te_loader)
    opt_T = fit_temperature(va_logits, y_va)
    z = te_logits / max(opt_T, 1e-3)
    z = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    va_energies = -np.log(np.exp(va_logits - va_logits.max(axis=1, keepdims=True)).sum(axis=1)) - va_logits.max(axis=1)
    ood_thresh = round(float(np.percentile(va_energies, 95)), 4)

    out_dir = Path("models/master_model")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model_weights.pt"
    torch.save({
        "architecture": "densenet121",
        "master_model_name": f"dermafair_master_multidataset_{len(classes)}class_v3",
        "num_classes": len(classes),
        "classes": classes,
        "img_size": args.img_size,
        "temperature": float(opt_T),
        "ood_energy_threshold": ood_thresh,
        "state_dict": ema.ema.state_dict(),
    }, ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    report = {
        "master_model_name": f"dermafair_master_multidataset_{len(classes)}class_v3",
        "selected_architecture": "densenet121",
        "is_ensemble": False,
        "num_classes": len(classes),
        "dataset": "multi-dataset (SCIN + HAM10000 + PAD-UFES-20 + BCN20000 + MILK10k)",
        "source_counts": {str(k): int(v) for k, v in full_df["source_dataset"].value_counts().items()},
        "is_synthetic": False,
        "img_size": args.img_size,
        "test_samples": len(y_te),
        "test_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "test_top3_accuracy": round(topk_acc(probs, y_te, 3), 4),
        "test_top5_accuracy": round(topk_acc(probs, y_te, 5), 4),
        "test_balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
        "test_macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        "test_ece": round(float(expected_calibration_error(probs, y_te)), 4),
        "ood_energy_threshold_p95": ood_thresh,
        "optimal_T": float(opt_T),
        "model_size_mb": size_mb,
        "sha256": sha256,
        "fairness": compute_subgroup_fairness(y_te, preds, probs, g_te),
    }
    Path("ml/artifacts/master_multidataset_100plus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(json.dumps({str(i): c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
