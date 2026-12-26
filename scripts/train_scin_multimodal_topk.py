"""Track A & C: 5-Class SCIN Multimodal Metadata Fusion + Soft Multi-Rater Labels + Top-1/2/3 Eval.

Supports:
  - Image + clinical metadata fusion (keeps metadata at inference!)
  - Soft dermatologist multi-rater label training (KL loss against weighted_skin_condition_label)
  - Backbones: dinov2_vitb14, biomedclip (microsoft/BiomedCLIP via open_clip, ungated), densenet121
  - Honest leak-free case-level 70/15/15 split
  - Top-1, Top-2, Top-3 accuracy, Balanced Accuracy, Macro F1, ECE, FST subgroup fairness
"""

from __future__ import annotations

import argparse
import ast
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

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.multimodal_ensemble import ModelEMA, MultimodalFusionHead, encode_scin_metadata
from scripts.run_multiseed_mitigations import fit_temperature
from scripts.train_scin_fairness_gpu import SCIN_BASE, _download_one, _map_fst, _parse_top_label

TOP5_CLASSES = [
    "Eczema",
    "Allergic Contact Dermatitis",
    "Urticaria",
    "Insect Bite",
    "Folliculitis",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_soft_label(raw_val: object, classes: list[str], fallback_idx: int) -> np.ndarray:
    """Parse SCIN weighted_skin_condition_label dict into a normalized soft target vector."""
    dist = np.zeros(len(classes), dtype=np.float32)
    if isinstance(raw_val, str) and raw_val.strip().startswith("{"):
        try:
            parsed = ast.literal_eval(raw_val)
            if isinstance(parsed, dict):
                for i, cls in enumerate(classes):
                    if cls in parsed:
                        dist[i] = float(parsed[cls])
        except (ValueError, SyntaxError):
            pass
    if dist.sum() > 0:
        return dist / dist.sum()
    # Mild label smoothing fallback
    eps = 0.05
    dist[:] = eps / max(len(classes) - 1, 1)
    dist[fallback_idx] = 1.0 - eps
    return dist


class SCINMultimodalSoftDataset(Dataset):
    def __init__(self, paths: list[str], meta: np.ndarray, hard_y: np.ndarray, soft_y: np.ndarray, groups: list[str], tf: transforms.Compose):
        self.paths = paths
        self.meta = torch.tensor(meta, dtype=torch.float32)
        self.hard_y = torch.tensor(hard_y, dtype=torch.long)
        self.soft_y = torch.tensor(soft_y, dtype=torch.float32)
        self.groups = groups
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.tf(Image.open(self.paths[idx]).convert("RGB"))
        return img, self.meta[idx], self.hard_y[idx], self.soft_y[idx], self.groups[idx]


def build_encoder(name: str, unfreeze_blocks: int = 2) -> tuple[nn.Module, int, int]:
    """Return (backbone_module, feature_dim, default_img_size)."""
    if name == "biomedclip":
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        visual = clip_model.visual
        for p in visual.parameters():
            p.requires_grad_(False)
        if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks") and unfreeze_blocks > 0:
            for blk in visual.trunk.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        return visual, 512, 224

    if name == "dinov2_vitb14":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True)
        for p in m.parameters():
            p.requires_grad_(False)
        if hasattr(m, "blocks") and unfreeze_blocks > 0:
            for blk in m.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        if hasattr(m, "norm"):
            for p in m.norm.parameters():
                p.requires_grad_(True)
        return m, 768, 224

    from torchvision.models import DenseNet121_Weights, densenet121

    m = densenet121(weights=DenseNet121_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.features.denseblock4.parameters():
        p.requires_grad_(True)
    m.classifier = nn.Identity()
    return m, 1024, 224


def topk_acc(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([y[i] in topk[i] for i in range(len(y))]))


def load_scin_data(data_dir: Path, seed: int = 42):
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("scin_cases.csv", "scin_labels.csv"):
        p = data_dir / fname
        if not p.exists():
            urllib.request.urlretrieve(f"{SCIN_BASE}/dataset/{fname}", p)  # nosec B310

    cases = pd.read_csv(data_dir / "scin_cases.csv")
    labels = pd.read_csv(data_dir / "scin_labels.csv")
    df = cases.merge(labels, on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    df = df[df["label"].isin(TOP5_CLASSES)].copy()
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
    cls_to_idx = {c: i for i, c in enumerate(TOP5_CLASSES)}
    vdf["y"] = vdf["label"].map(cls_to_idx)

    soft_col = "weighted_skin_condition_label"
    soft_arr = np.stack([
        parse_soft_label(row.get(soft_col, ""), TOP5_CLASSES, int(row["y"]))
        for _, row in vdf.iterrows()
    ])

    rng = np.random.default_rng(seed)
    unique_cases = np.sort(vdf["case_id"].unique())
    rng.shuffle(unique_cases)
    n_tr = int(0.70 * len(unique_cases))
    n_va = int(0.15 * len(unique_cases))
    tr_cases = set(unique_cases[:n_tr])
    va_cases = set(unique_cases[n_tr : n_tr + n_va])

    idx_tr = vdf["case_id"].isin(tr_cases).values
    idx_va = vdf["case_id"].isin(va_cases).values
    idx_te = ~(idx_tr | idx_va)

    df_tr, df_va, df_te = vdf[idx_tr].reset_index(drop=True), vdf[idx_va].reset_index(drop=True), vdf[idx_te].reset_index(drop=True)
    m_tr, vocab = encode_scin_metadata(df_tr, cat_vocab=None)
    m_va, _ = encode_scin_metadata(df_va, cat_vocab=vocab)
    m_te, _ = encode_scin_metadata(df_te, cat_vocab=vocab)
    return (df_tr, m_tr, soft_arr[idx_tr]), (df_va, m_va, soft_arr[idx_va]), (df_te, m_te, soft_arr[idx_te])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="biomedclip", choices=["biomedclip", "dinov2_vitb14", "densenet121"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.check_only:
        print(json.dumps({"device": device, "backbone": args.backbone, "classes": TOP5_CLASSES}, indent=2))
        return
    if device != "cuda":
        raise SystemExit("CUDA GPU required. Run on Google Colab T4 via notebooks/colab_abc_all_tracks.ipynb.")

    set_seed(args.seed)
    (df_tr, m_tr, s_tr), (df_va, m_va, s_va), (df_te, m_te, s_te) = load_scin_data(Path("datasets/raw/scin"), seed=args.seed)
    bb, img_dim, img_size = build_encoder(args.backbone, unfreeze_blocks=args.unfreeze_blocks)
    head = MultimodalFusionHead(img_dim=img_dim, meta_dim=m_tr.shape[1], num_classes=len(TOP5_CLASSES))
    model = nn.ModuleDict({"backbone": bb, "head": head}).to(device)
    ema = ModelEMA(model, decay=0.992)

    tf_tr = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandAugment(num_ops=2, magnitude=6),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_va = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(SCINMultimodalSoftDataset(df_tr["local_path"].tolist(), m_tr, df_tr["y"].values, s_tr, df_tr["skin_tone"].tolist(), tf_tr),
                           batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(SCINMultimodalSoftDataset(df_va["local_path"].tolist(), m_va, df_va["y"].values, s_va, df_va["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader = DataLoader(SCINMultimodalSoftDataset(df_te["local_path"].tolist(), m_te, df_te["y"].values, s_te, df_te["skin_tone"].tolist(), tf_va),
                           batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    for _ in range(args.epochs):
        model.train()
        for imgs, meta, hard_y, soft_y, _ in tr_loader:
            imgs, meta, hard_y, soft_y = imgs.to(device), meta.to(device), hard_y.to(device), soft_y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=True):
                feats = model["backbone"](imgs)
                logits = model["head"](feats, meta)
                # Blend soft multi-rater KL loss + hard CE loss
                loss_soft = -(soft_y * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss_hard = F.cross_entropy(logits, hard_y)
                loss = 0.7 * loss_soft + 0.3 * loss_hard
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
        sched.step()

    def predict(loader: DataLoader):
        ema.ema.eval()
        logits_all, y_all, g_all = [], [], []
        with torch.no_grad():
            for imgs, meta, y, _, g in loader:
                imgs, meta = imgs.to(device), meta.to(device)
                feats = ema.ema["backbone"](imgs)
                logits_all.append(ema.ema["head"](feats, meta).cpu().numpy())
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

    ckpt_dir = Path("models/track_ac")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"scin_multimodal_{args.backbone}.pt"
    torch.save({
        "architecture": args.backbone,
        "multimodal_meta_dim": int(m_tr.shape[1]),
        "classes": TOP5_CLASSES,
        "img_size": img_size,
        "temperature": float(opt_T),
        "state_dict": ema.ema.state_dict(),
    }, ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    report = {
        "track": "A+C (Multimodal Metadata Fusion + Soft Multi-Rater Labels + Top-1/2/3)",
        "backbone": args.backbone,
        "dataset": "scin (5-class all-3-view + clinical metadata, SCIN Data Use Public License)",
        "n_train": len(df_tr),
        "n_val": len(df_va),
        "n_test": len(df_te),
        "top1_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "top2_accuracy": round(topk_acc(probs, y_te, 2), 4),
        "top3_accuracy": round(topk_acc(probs, y_te, 3), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        "ece": round(float(expected_calibration_error(probs, y_te)), 4),
        "optimal_T": float(opt_T),
        "sha256": sha256,
        "fairness": compute_subgroup_fairness(y_te, preds, probs, g_te),
    }
    out_path = Path("ml/artifacts/track_ac_scin_multimodal_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
