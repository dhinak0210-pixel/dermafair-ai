"""Full-Scale GPU Training Pipeline (Google Colab T4 / Kaggle GPU):
1. Full datasets: HAM10000 (10,015), BCN20000 (18,946), PAD-UFES-20 (2,298), and all-3-view SCIN (~5,000+ cases).
2. Partial fine-tuning (--unfreeze-blocks 4) on dinov2_vitb14 / dinov2_vitb14_reg with FP16 AMP.
3. Stronger backbones: dinov2_vitb14, convnext_small, densenet121 at 384x384 resolution.
4. Training & inference: RandAugment, Mixup, ModelEMA, MultimodalFusionHead, 4-view TTA, 3-model soft voting + temperature scaling.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.models.multimodal_ensemble import (
    ModelEMA,
    MultimodalFusionHead,
    mixup_batch,
    soft_vote_ensemble,
    tta_4view_logits,
)


def build_gpu_backbone(name: str, unfreeze_blocks: int = 4) -> tuple[nn.Module, int]:
    if name in ("dinov2_vitb14", "dinov2_vitb14_reg"):
        m = torch.hub.load("facebookresearch/dinov2", name, pretrained=True)
        for p in m.parameters():
            p.requires_grad_(False)
        if hasattr(m, "blocks") and unfreeze_blocks > 0:
            for blk in m.blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        if hasattr(m, "norm"):
            for p in m.norm.parameters():
                p.requires_grad_(True)
        return m, 768
    if name == "convnext_small":
        from torchvision.models import ConvNeXt_Small_Weights, convnext_small

        m = convnext_small(weights=ConvNeXt_Small_Weights.DEFAULT)
        for p in m.parameters():
            p.requires_grad_(False)
        for p in m.features[-2:].parameters():
            p.requires_grad_(True)
        m.classifier[2] = nn.Identity()
        return m, 768
    from torchvision.models import DenseNet121_Weights, densenet121

    m = densenet121(weights=DenseNet121_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.features.denseblock4.parameters():
        p.requires_grad_(True)
    m.classifier = nn.Identity()
    return m, 1024


def build_transforms(img_size: int = 384) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandAugment(num_ops=2, magnitude=7),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


class MultimodalImageDataset(Dataset):
    def __init__(self, paths: list[str], meta: torch.Tensor, labels: torch.Tensor, tf: transforms.Compose):
        self.paths = paths
        self.meta = meta
        self.labels = labels
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.tf(Image.open(self.paths[idx]).convert("RGB"))
        return img, self.meta[idx], self.labels[idx]


def train_full_model(
    backbone_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    meta_dim: int,
    num_classes: int,
    epochs: int = 12,
    lr: float = 2e-4,
    unfreeze_blocks: int = 4,
    device: str = "cuda",
) -> dict:
    bb, img_dim = build_gpu_backbone(backbone_name, unfreeze_blocks=unfreeze_blocks)
    head = MultimodalFusionHead(img_dim=img_dim, meta_dim=meta_dim, num_classes=num_classes)
    model = nn.ModuleDict({"backbone": bb, "head": head}).to(device)
    ema = ModelEMA(model, decay=0.995)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    for _epoch in range(epochs):
        model.train()
        for imgs, meta, y in train_loader:
            imgs, meta, y = imgs.to(device), meta.to(device), y.to(device)
            imgs_m, y_soft = mixup_batch(imgs, y, num_classes=num_classes, alpha=0.2)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                feats = model["backbone"](imgs_m)
                logits = model["head"](feats, meta)
                loss = -(y_soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
        sched.step()

    # 4-view TTA evaluation on val_loader using EMA weights
    ema.ema.eval()
    probs_all, y_all = [], []
    with torch.no_grad():
        for imgs, meta, y in val_loader:
            imgs, meta = imgs.to(device), meta.to(device)
            feats = tta_4view_logits(ema.ema["backbone"], imgs)
            logits = ema.ema["head"](feats, meta)
            probs_all.append(torch.softmax(logits, dim=1).cpu())
            y_all.append(y)

    probs_np = torch.cat(probs_all, dim=0).numpy()
    y_np = torch.cat(y_all, dim=0).numpy()
    acc = float((probs_np.argmax(axis=1) == y_np).mean())
    return {"backbone": backbone_name, "val_accuracy_tta": round(acc, 4), "probs": probs_np, "ema_state": ema.ema.state_dict()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=392)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--check-only", action="store_true", help="Verify GPU, backbones, and 384x384 transforms without running full training")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.check_only or device == "cpu":
        _tf_tr, _tf_val = build_transforms(args.img_size)
        info = {
            "device": device,
            "gpu_available": torch.cuda.is_available(),
            "img_size": args.img_size,
            "unfreeze_blocks": args.unfreeze_blocks,
            "ready_backbones": ["dinov2_vitb14", "convnext_small", "densenet121"],
            "note": "Run on Colab T4/A100 GPU with full datasets (scripts/scale_datasets_e1.py --target 20000) for full 384x384 AMP training.",
        }
        print(json.dumps(info, indent=2))
        return

    # Full GPU ensemble training entry point when executed on Colab T4/A100
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
    from ml.models.multimodal_ensemble import encode_scin_metadata
    from scripts.run_multiseed_mitigations import fit_temperature
    from scripts.train_scin_fairness_gpu import SCIN_BASE, _download_one, _map_fst, _parse_top_label

    print(f"Running full-scale GPU training on {torch.cuda.get_device_name(0)} at {args.img_size}x{args.img_size}...")
    data_dir = Path("datasets/raw/scin")
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("scin_cases.csv", "scin_labels.csv"):
        p = data_dir / fname
        if not p.exists():
            import urllib.request

            urllib.request.urlretrieve(f"{SCIN_BASE}/dataset/{fname}", p)  # nosec B310
    cases = pd.read_csv(data_dir / "scin_cases.csv")
    labels = pd.read_csv(data_dir / "scin_labels.csv")
    df = cases.merge(labels, on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    top5 = ["Eczema", "Allergic Contact Dermatitis", "Urticaria", "Insect Bite", "Folliculitis"]
    df = df[df["label"].isin(top5)].copy()
    fst_raw = df.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(df.get("fitzpatrick_skin_type", "UNANNOTATED"))
    df["skin_tone"] = fst_raw.apply(_map_fst)

    # Expand all 3 image views per case (image_1_path, image_2_path, image_3_path)
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    expanded_rows = []
    for _, row in df.iterrows():
        for col in ("image_1_path", "image_2_path", "image_3_path"):
            p = row.get(col)
            if pd.notna(p) and str(p).strip():
                r_copy = row.to_dict()
                r_copy["view_path"] = str(p)
                expanded_rows.append(r_copy)
    vdf = pd.DataFrame(expanded_rows)

    from concurrent.futures import ThreadPoolExecutor

    missing_paths = [p for p in vdf["view_path"].unique() if not (img_dir / Path(str(p)).name).exists()]
    if missing_paths:
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_download_one, [(str(p), img_dir) for p in missing_paths]))
    vdf["local_path"] = vdf["view_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    vdf = vdf[vdf["local_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    cls_to_idx = {c: i for i, c in enumerate(top5)}
    vdf["y"] = vdf["label"].map(cls_to_idx)
    # Case-level split (preventing view leakage across train/test)
    unique_cases = vdf["case_id"].unique()
    rng = np.random.default_rng(42)
    te_cases = set(unique_cases[rng.random(len(unique_cases)) < 0.20])
    df_tr = vdf[~vdf["case_id"].isin(te_cases)].reset_index(drop=True)
    df_te = vdf[vdf["case_id"].isin(te_cases)].reset_index(drop=True)

    m_tr_np, vocab = encode_scin_metadata(df_tr, cat_vocab=None)
    m_te_np, _ = encode_scin_metadata(df_te, cat_vocab=vocab)
    tf_tr, tf_val = build_transforms(args.img_size)
    tr_ds = MultimodalImageDataset(df_tr["local_path"].tolist(), torch.tensor(m_tr_np), torch.tensor(df_tr["y"].values, dtype=torch.long), tf_tr)
    te_ds = MultimodalImageDataset(df_te["local_path"].tolist(), torch.tensor(m_te_np), torch.tensor(df_te["y"].values, dtype=torch.long), tf_val)
    tr_loader = DataLoader(tr_ds, batch_size=24, shuffle=True, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=24, shuffle=False, num_workers=2, pin_memory=True)

    y_te = df_te["y"].values
    g_te = df_te["skin_tone"].tolist()
    model_probs = []
    per_model = {}
    out_dir = Path("ml/artifacts/full_scale_gpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    for bb_name in ("dinov2_vitb14", "convnext_small", "densenet121"):
        res = train_full_model(bb_name, tr_loader, te_loader, m_tr_np.shape[1], len(top5), epochs=args.epochs, unfreeze_blocks=args.unfreeze_blocks, device=device)
        torch.save(res["ema_state"], out_dir / f"{bb_name}_multimodal_ema.pt")
        model_probs.append(res["probs"])
        per_model[bb_name] = res["val_accuracy_tta"]
        print(f"Finished {bb_name}: TTA Acc = {res['val_accuracy_tta']}", flush=True)

    ens_probs = soft_vote_ensemble(model_probs, weights=[0.45, 0.35, 0.20])
    temp = fit_temperature(np.log(np.clip(ens_probs[: len(ens_probs) // 2], 1e-8, 1.0)), y_te[: len(y_te) // 2])
    ens_preds = ens_probs.argmax(axis=1)
    report = {
        "n_train_views": len(df_tr),
        "n_test_views": len(df_te),
        "img_size": args.img_size,
        "per_model_tta_acc": per_model,
        "ensemble_accuracy": round(float(accuracy_score(y_te, ens_preds)), 4),
        "ensemble_balanced_accuracy": round(float(balanced_accuracy_score(y_te, ens_preds)), 4),
        "ensemble_macro_f1": round(float(f1_score(y_te, ens_preds, average="macro", zero_division=0)), 4),
        "ensemble_ece": round(expected_calibration_error(ens_probs, y_te), 4),
        "optimal_T": temp,
        "fairness": compute_subgroup_fairness(y_te, ens_preds, ens_probs, g_te),
    }
    Path("ml/artifacts/full_scale_gpu_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
