"""Train a 100+ Class Skin Disease Master Model on SCIN (all 3 views, >=3 images/class) for Colab T4 GPU.

Exports a single Render-compatible checkpoint to models/master_model/ with:
  - Case-level 70/15/15 train/val/test split (zero view leakage)
  - RandAugment + class-balanced label-smoothed CE + ModelEMA + FP16 AMP
  - Validation-fitted temperature scaling + p95 OOD energy threshold
  - Top-1, Top-3, Top-5, Balanced Acc, Macro F1, ECE, and FST subgroup fairness
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
from scripts.train_scin_fairness_gpu import SCIN_BASE, _download_one, _map_fst, _parse_top_label


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SCINImageDataset(Dataset):
    def __init__(self, paths: list[str], labels: np.ndarray, groups: list[str], tf: transforms.Compose):
        self.paths = paths
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.groups = groups
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.tf(Image.open(self.paths[idx]).convert("RGB"))
        return img, self.labels[idx], self.groups[idx]


def topk_acc(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in topk[i] for i in range(len(y))]))


def load_scin_100plus(data_dir: Path, min_cases_per_class: int = 3, seed: int = 42):
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("scin_cases.csv", "scin_labels.csv"):
        p = data_dir / fname
        if not p.exists():
            url = f"{SCIN_BASE}/dataset/{fname}"
            if not url.startswith(("https://", "http://")):
                raise ValueError(f"Unsupported URL scheme: {url}")
            urllib.request.urlretrieve(url, p)  # nosec B310

    cases = pd.read_csv(data_dir / "scin_cases.csv")
    labels = pd.read_csv(data_dir / "scin_labels.csv")
    df = cases.merge(labels, on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    df = df.dropna(subset=["label"]).copy()
    df = df[df["label"].astype(str).str.strip() != ""].copy()

    case_counts = df.groupby("label")["case_id"].nunique()
    valid_classes = sorted(case_counts[case_counts >= min_cases_per_class].index.tolist())
    df = df[df["label"].isin(valid_classes)].copy()

    fst_raw = df.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(
        df.get("fitzpatrick_skin_type", "UNANNOTATED")
    )
    df["skin_tone"] = fst_raw.apply(_map_fst)

    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    expanded = []
    for _, row in df.iterrows():
        for col in ("image_1_path", "image_2_path", "image_3_path"):
            p = row.get(col)
            if pd.notna(p) and str(p).strip():
                r = row.to_dict()
                r["view_path"] = str(p)
                expanded.append(r)
    vdf = pd.DataFrame(expanded)

    missing = [p for p in vdf["view_path"].unique() if not (img_dir / Path(str(p)).name).exists()]
    if missing:
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_download_one, [(str(p), img_dir) for p in missing]))

    vdf["local_path"] = vdf["view_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    vdf = vdf[vdf["local_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    classes = sorted(vdf["label"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    vdf["y"] = vdf["label"].map(cls_to_idx)

    # Case-level 70/15/15 split ensuring every class has at least 1 train case
    rng = np.random.default_rng(seed)
    tr_cases, va_cases, te_cases = set(), set(), set()
    for _, grp in vdf.groupby("label"):
        cids = np.sort(grp["case_id"].unique())
        rng.shuffle(cids)
        n = len(cids)
        if n == 1:
            tr_cases.add(cids[0])
        elif n == 2:
            tr_cases.add(cids[0])
            te_cases.add(cids[1])
        else:
            n_tr = max(1, int(0.70 * n))
            n_va = max(1, int(0.15 * n))
            tr_cases.update(cids[:n_tr])
            va_cases.update(cids[n_tr : n_tr + n_va])
            te_cases.update(cids[n_tr + n_va :])

    df_tr = vdf[vdf["case_id"].isin(tr_cases)].reset_index(drop=True)
    df_va = vdf[vdf["case_id"].isin(va_cases) & ~vdf["case_id"].isin(tr_cases)].reset_index(drop=True)
    df_te = vdf[vdf["case_id"].isin(te_cases) & ~vdf["case_id"].isin(tr_cases | va_cases)].reset_index(drop=True)
    return df_tr, df_va, df_te, classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-cases", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.check_only:
        print(json.dumps({"device": device, "img_size": args.img_size, "min_cases": args.min_cases}, indent=2))
        return
    if device != "cuda":
        raise SystemExit("CUDA GPU required. Run on Google Colab T4 via notebooks/colab_train_100plus.ipynb.")

    set_seed(args.seed)
    df_tr, df_va, df_te, classes = load_scin_100plus(Path("datasets/raw/scin"), min_cases_per_class=args.min_cases, seed=args.seed)
    print(f"SCIN 100+ classes={len(classes)} | train={len(df_tr)} | val={len(df_va)} | test={len(df_te)}")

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

    tr_loader = DataLoader(SCINImageDataset(df_tr["local_path"].tolist(), df_tr["y"].values, df_tr["skin_tone"].tolist(), tf_tr),
                           batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(SCINImageDataset(df_va["local_path"].tolist(), df_va["y"].values, df_va["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(SCINImageDataset(df_te["local_path"].tolist(), df_te["y"].values, df_te["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    counts = np.bincount(df_tr["y"].values, minlength=len(classes)).astype(np.float32)
    cls_weights = torch.tensor(np.where(counts > 0, np.sqrt(counts.sum() / np.maximum(counts, 1.0)), 0.0), dtype=torch.float32, device=device)
    cls_weights = cls_weights / cls_weights.mean().clamp_min(1e-6)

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
                logits = model(imgs)
                loss = F.cross_entropy(logits, y, weight=cls_weights, label_smoothing=0.05)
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
        "master_model_name": f"dermafair_master_{len(classes)}class_v3",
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
        "master_model_name": f"dermafair_master_{len(classes)}class_v3",
        "selected_architecture": "densenet121",
        "is_ensemble": False,
        "num_classes": len(classes),
        "dataset": "scin (all-3-view 100+ conditions, SCIN Data Use Public License)",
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
    Path("ml/artifacts/master_100plus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(json.dumps({str(i): c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
