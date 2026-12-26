"""Combine & Knowledge-Distill the 3 5-class SCIN models into ONE Master Model.

Teachers (same 5-class SCIN label space):
  1. colab_t4_392_multimodal_ensemble (dinov2_vitb14 + convnext_small + densenet121 + metadata, 4-view TTA)
  2. dinov2_vits14 + GroupDRO (seed 202)
  3. dinov2_vits14 + CE (seed 202)

Student (single deployed checkpoint):
  - densenet121 (compact, fast, CPU-friendly for Render free tier) trained with:
      L = (1 - alpha) * CE(logits, y) + alpha * T^2 * KL(log_softmax(logits/T), softmax(teacher_logits/T))

Strict leak-free protocol:
  - Split by case_id into 70% train / 15% val / 15% test.
  - Ensemble weights & temperature scaling are fit ONLY on val.
  - Final metrics & FST subgroup fairness are reported ONLY on held-out test.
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
from ml.models.multimodal_ensemble import (
    ModelEMA,
    MultimodalFusionHead,
    encode_scin_metadata,
    mixup_batch,
    tta_4view_logits,
)
from scripts.run_multiseed_mitigations import fit_temperature
from scripts.train_full_scale_gpu import build_gpu_backbone, build_transforms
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


class SCINViewDataset(Dataset):
    def __init__(self, paths: list[str], meta: np.ndarray, labels: np.ndarray, groups: list[str], tf: transforms.Compose):
        self.paths = paths
        self.meta = torch.tensor(meta, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.groups = groups
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self.tf(Image.open(self.paths[idx]).convert("RGB"))
        return img, self.meta[idx], self.labels[idx], self.groups[idx]


def load_scin_splits(data_dir: Path, seed: int = 42, max_workers: int = 16):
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
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_download_one, [(str(p), img_dir) for p in missing]))

    vdf["local_path"] = vdf["view_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    vdf = vdf[vdf["local_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    cls_to_idx = {c: i for i, c in enumerate(TOP5_CLASSES)}
    vdf["y"] = vdf["label"].map(cls_to_idx)

    # Case-level 70/15/15 split (zero view leakage)
    rng = np.random.default_rng(seed)
    unique_cases = np.sort(vdf["case_id"].unique())
    rng.shuffle(unique_cases)
    n_cases = len(unique_cases)
    n_tr = int(0.70 * n_cases)
    n_va = int(0.15 * n_cases)
    tr_cases = set(unique_cases[:n_tr])
    va_cases = set(unique_cases[n_tr : n_tr + n_va])

    df_tr = vdf[vdf["case_id"].isin(tr_cases)].reset_index(drop=True)
    df_va = vdf[vdf["case_id"].isin(va_cases)].reset_index(drop=True)
    df_te = vdf[~vdf["case_id"].isin(tr_cases | va_cases)].reset_index(drop=True)

    m_tr, vocab = encode_scin_metadata(df_tr, cat_vocab=None)
    m_va, _ = encode_scin_metadata(df_va, cat_vocab=vocab)
    m_te, _ = encode_scin_metadata(df_te, cat_vocab=vocab)
    return (df_tr, m_tr), (df_va, m_va), (df_te, m_te)


def train_multimodal_teacher(
    bb_name: str,
    tr_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    meta_dim: int,
    num_classes: int,
    epochs: int,
    lr: float,
    unfreeze_blocks: int,
    device: str,
    seed: int,
) -> dict[str, np.ndarray]:
    set_seed(seed)
    bb, img_dim = build_gpu_backbone(bb_name, unfreeze_blocks=unfreeze_blocks)
    head = MultimodalFusionHead(img_dim=img_dim, meta_dim=meta_dim, num_classes=num_classes)
    model = nn.ModuleDict({"backbone": bb, "head": head}).to(device)
    ema = ModelEMA(model, decay=0.995)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    for _ in range(epochs):
        model.train()
        for imgs, meta, y, _ in tr_loader:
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

    ema.ema.eval()
    out = {}
    with torch.no_grad():
        for split, loader in eval_loaders.items():
            logits_all = []
            for imgs, meta, _, _ in loader:
                imgs, meta = imgs.to(device), meta.to(device)
                feats = tta_4view_logits(ema.ema["backbone"], imgs)
                logits_all.append(ema.ema["head"](feats, meta).cpu())
            out[split] = torch.cat(logits_all, dim=0).numpy()
    return out


def extract_dinov2_s14_features(loaders: dict[str, DataLoader], device: str) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).to(device).eval()
    feats_by_split = {}
    with torch.no_grad():
        for split, loader in loaders.items():
            xs, ys, gs = [], [], []
            for imgs, _, y, g in loader:
                f = model(imgs.to(device)).cpu().numpy()
                xs.append(f)
                ys.append(y.numpy())
                gs.extend(list(g))
            feats_by_split[split] = (np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), gs)
    return feats_by_split


def train_dinov2_linear_head(
    feats_by_split: dict[str, tuple[np.ndarray, np.ndarray, list[str]]],
    num_classes: int,
    use_group_dro: bool,
    seed: int,
    epochs: int = 40,
    lr: float = 1e-2,
    dro_eta: float = 0.05,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    set_seed(seed)
    x_tr, y_tr, g_tr = feats_by_split["train"]
    x_t = torch.tensor(x_tr, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=device)

    uniq_groups = sorted(set(g_tr))
    g_to_idx = {g: i for i, g in enumerate(uniq_groups)}
    g_t = torch.tensor([g_to_idx[g] for g in g_tr], dtype=torch.long, device=device)
    q = torch.ones(len(uniq_groups), device=device) / len(uniq_groups)

    head = nn.Sequential(nn.LayerNorm(x_tr.shape[1]), nn.Dropout(0.2), nn.Linear(x_tr.shape[1], num_classes)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)

    for _ in range(epochs):
        head.train()
        opt.zero_grad()
        logits = head(x_t)
        losses = F.cross_entropy(logits, y_t, reduction="none")
        if use_group_dro and len(uniq_groups) > 1:
            group_losses = []
            for gi in range(len(uniq_groups)):
                mask = g_t == gi
                if mask.any():
                    group_losses.append(losses[mask].mean())
                else:
                    group_losses.append(torch.tensor(0.0, device=device))
            gl_t = torch.stack(group_losses)
            q = q * torch.exp(dro_eta * gl_t.detach())
            q = q / q.sum()
            loss = (q * gl_t).sum()
        else:
            loss = losses.mean()
        loss.backward()
        opt.step()

    head.eval()
    out = {}
    with torch.no_grad():
        for split, (xs, _, _) in feats_by_split.items():
            out[split] = head(torch.tensor(xs, dtype=torch.float32, device=device)).cpu().numpy()
    return out


def optimize_val_weights(teacher_val_probs: list[np.ndarray], y_val: np.ndarray) -> list[float]:
    best_w = [1.0 / len(teacher_val_probs)] * len(teacher_val_probs)
    best_score = -1.0
    grid = np.linspace(0.0, 1.0, 11)
    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-9:
                continue
            w2 = max(0.0, float(w2))
            probs = w0 * teacher_val_probs[0] + w1 * teacher_val_probs[1] + w2 * teacher_val_probs[2]
            score = f1_score(y_val, probs.argmax(axis=1), average="macro", zero_division=0)
            if score > best_score:
                best_score = score
                best_w = [round(float(w0), 3), round(float(w1), 3), round(float(w2), 3)]
    return best_w


def distill_student_densenet121(
    tr_loader: DataLoader,
    va_loader: DataLoader,
    te_loader: DataLoader,
    teacher_train_probs: np.ndarray,
    num_classes: int,
    epochs: int = 12,
    lr: float = 3e-4,
    alpha: float = 0.6,
    kd_temp: float = 3.0,
    fair_lambda: float = 0.0,
    dro_eta: float = 0.05,
    device: str = "cuda",
    seed: int = 42,
):
    """Train compact DenseNet121 student with DermaFair-KD composite objective:
    L_total = (1 - alpha) * L_CE + alpha * L_KD + fair_lambda * L_fair (GroupDRO).
    Setting fair_lambda=0.0 reproduces standard knowledge distillation baseline.
    """
    set_seed(seed)
    student = densenet121(weights=DenseNet121_Weights.DEFAULT)
    student.classifier = nn.Linear(student.classifier.in_features, num_classes)
    student = student.to(device)
    ema = ModelEMA(student, decay=0.99)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))

    t_probs_tensor = torch.tensor(teacher_train_probs, dtype=torch.float32)
    group_names = ["FST_I_II", "FST_III_IV", "FST_V_VI", "UNANNOTATED"]
    g_to_idx = {g: i for i, g in enumerate(group_names)}
    q_weights = torch.ones(len(group_names), device=device) / len(group_names)

    for _ in range(epochs):
        student.train()
        offset = 0
        for imgs, _, y, g in tr_loader:
            bsz = imgs.size(0)
            t_p = t_probs_tensor[offset : offset + bsz].to(device)
            offset += bsz
            imgs, y = imgs.to(device), y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = student(imgs)
                ce_per_sample = F.cross_entropy(logits, y, reduction="none")
                ce_loss = ce_per_sample.mean()
                s_log_p = F.log_softmax(logits / kd_temp, dim=1)
                t_p_soft = F.softmax(torch.log(t_p.clamp_min(1e-8)) / kd_temp, dim=1)
                kd_loss = F.kl_div(s_log_p, t_p_soft, reduction="batchmean") * (kd_temp ** 2)
                loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
                if fair_lambda > 0.0:
                    g_idx = torch.tensor([g_to_idx.get(name, 3) for name in g], dtype=torch.long, device=device)
                    g_losses = []
                    for gi in range(len(group_names)):
                        mask = g_idx == gi
                        g_losses.append(ce_per_sample[mask].mean() if mask.any() else torch.tensor(0.0, device=device))
                    gl_t = torch.stack(g_losses)
                    q_weights = q_weights * torch.exp(dro_eta * gl_t.detach())
                    q_weights = q_weights / q_weights.sum().clamp_min(1e-8)
                    fair_loss = (q_weights * gl_t).sum()
                    loss = loss + fair_lambda * fair_loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(student)
        sched.step()

    def predict(loader: DataLoader) -> tuple[np.ndarray, np.ndarray, list[str]]:
        ema.ema.eval()
        logits_all, y_all, g_all = [], [], []
        with torch.no_grad():
            for imgs, _, y, g in loader:
                logits_all.append(ema.ema(imgs.to(device)).cpu().numpy())
                y_all.append(y.numpy())
                g_all.extend(list(g))
        return np.concatenate(logits_all, axis=0), np.concatenate(y_all, axis=0), g_all

    return ema.ema, predict(va_loader), predict(te_loader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-size", type=int, default=392)
    parser.add_argument("--student-img-size", type=int, default=224)
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--student-epochs", type=int, default=12)
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--kd-alpha", type=float, default=0.6, help="Weight on KD loss (1-alpha on CE)")
    parser.add_argument("--fair-lambda", type=float, default=0.0, help="DermaFair-KD GroupDRO fairness weight (0.0 = standard KD)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.check_only:
        print(json.dumps({"device": device, "gpu_available": torch.cuda.is_available(), "classes": TOP5_CLASSES}, indent=2))
        return
    if device != "cuda":
        raise SystemExit("CUDA GPU required. Run this script on Google Colab T4 GPU via notebooks/colab_distill_5class_master.ipynb.")

    print(f"Distilling 3 teachers into ONE 5-class Master Model on {torch.cuda.get_device_name(0)}...")
    (df_tr, m_tr), (df_va, m_va), (df_te, m_te) = load_scin_splits(Path("datasets/raw/scin"), seed=42)
    print(f"Splits (case-level): train={len(df_tr)}, val={len(df_va)}, test={len(df_te)}")

    tf_tr_t, tf_va_t = build_transforms(args.img_size)
    tf_tr_s, tf_va_s = build_transforms(args.student_img_size)

    tr_ds_t = SCINViewDataset(df_tr["local_path"].tolist(), m_tr, df_tr["y"].values, df_tr["skin_tone"].tolist(), tf_tr_t)
    va_ds_t = SCINViewDataset(df_va["local_path"].tolist(), m_va, df_va["y"].values, df_va["skin_tone"].tolist(), tf_va_t)
    te_ds_t = SCINViewDataset(df_te["local_path"].tolist(), m_te, df_te["y"].values, df_te["skin_tone"].tolist(), tf_va_t)

    # Ordered loader (shuffle=False) for teacher logit extraction
    tr_loader_t_shuf = DataLoader(tr_ds_t, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    tr_loader_t_ord = DataLoader(SCINViewDataset(df_tr["local_path"].tolist(), m_tr, df_tr["y"].values, df_tr["skin_tone"].tolist(), tf_va_t),
                                 batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    va_loader_t = DataLoader(va_ds_t, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader_t = DataLoader(te_ds_t, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    eval_loaders = {"train": tr_loader_t_ord, "val": va_loader_t, "test": te_loader_t}

    # Teacher 1: colab_t4_392_multimodal_ensemble (dinov2_vitb14 + convnext_small + densenet121)
    t1_weights = [0.45, 0.35, 0.20]
    t1_logits = {s: 0.0 for s in ("train", "val", "test")}
    for w, bb in zip(t1_weights, ("dinov2_vitb14", "convnext_small", "densenet121"), strict=True):
        print(f"Training Teacher 1 component: {bb}...")
        out = train_multimodal_teacher(bb, tr_loader_t_shuf, eval_loaders, m_tr.shape[1], len(TOP5_CLASSES),
                                       epochs=args.teacher_epochs, lr=2e-4, unfreeze_blocks=args.unfreeze_blocks,
                                       device=device, seed=42)
        for s in ("train", "val", "test"):
            t1_logits[s] = t1_logits[s] + w * out[s]

    # Teachers 2 & 3: dinov2_vits14 + GroupDRO (seed 202) and dinov2_vits14 + CE (seed 202)
    print("Extracting dinov2_vits14 features for Teachers 2 & 3...")
    feats = extract_dinov2_s14_features(eval_loaders, device=device)
    t2_logits = train_dinov2_linear_head(feats, len(TOP5_CLASSES), use_group_dro=True, seed=202, device=device)
    t3_logits = train_dinov2_linear_head(feats, len(TOP5_CLASSES), use_group_dro=False, seed=202, device=device)

    def softmax_np(x: np.ndarray) -> np.ndarray:
        z = x - x.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    y_va = df_va["y"].values
    teacher_va_probs = [softmax_np(t1_logits["val"]), softmax_np(t2_logits["val"]), softmax_np(t3_logits["val"])]
    weights = optimize_val_weights(teacher_va_probs, y_va)
    print(f"Validation-selected teacher weights (T1_mm_ens, T2_groupdro, T3_ce): {weights}")

    teacher_train_probs = (
        weights[0] * softmax_np(t1_logits["train"])
        + weights[1] * softmax_np(t2_logits["train"])
        + weights[2] * softmax_np(t3_logits["train"])
    )

    # Distill into ONE single student DenseNet121 (224x224, CPU-deployable)
    print("Distilling combined 3-teacher ensemble into single DenseNet121 Master Model...")
    tr_loader_s = DataLoader(SCINViewDataset(df_tr["local_path"].tolist(), m_tr, df_tr["y"].values, df_tr["skin_tone"].tolist(), tf_tr_s),
                             batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    va_loader_s = DataLoader(SCINViewDataset(df_va["local_path"].tolist(), m_va, df_va["y"].values, df_va["skin_tone"].tolist(), tf_va_s),
                             batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    te_loader_s = DataLoader(SCINViewDataset(df_te["local_path"].tolist(), m_te, df_te["y"].values, df_te["skin_tone"].tolist(), tf_va_s),
                             batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    student, (va_logits, y_va_s, g_va_s), (te_logits, y_te_s, g_te_s) = distill_student_densenet121(
        tr_loader_s, va_loader_s, te_loader_s, teacher_train_probs, len(TOP5_CLASSES),
        epochs=args.student_epochs, alpha=args.kd_alpha, fair_lambda=args.fair_lambda, device=device, seed=args.seed
    )

    from ml.ood.conformal import MondrianConformalCalibrator

    opt_T = fit_temperature(va_logits, y_va_s)
    va_probs = softmax_np(va_logits / max(opt_T, 1e-3))
    te_probs = softmax_np(te_logits / max(opt_T, 1e-3))
    te_preds = te_probs.argmax(axis=1)

    conformal = MondrianConformalCalibrator(alpha=0.10, min_group_size=20).fit(va_probs, y_va_s, g_va_s)
    conformal_eval = conformal.evaluate_coverage(te_probs, y_te_s, g_te_s, TOP5_CLASSES)

    out_dir = Path("models/master_model")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model_weights.pt"
    torch.save({
        "architecture": "densenet121",
        "master_model_name": "dermafair_master_5class_distilled_v2",
        "num_classes": len(TOP5_CLASSES),
        "classes": TOP5_CLASSES,
        "img_size": args.student_img_size,
        "temperature": float(opt_T),
        "state_dict": student.state_dict(),
    }, ckpt_path)

    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    fairness = compute_subgroup_fairness(y_te_s, te_preds, te_probs, g_te_s)
    report = {
        "master_model_name": "dermafair_master_5class_distilled_v2",
        "selected_architecture": "densenet121",
        "is_ensemble": False,
        "distilled_from": [
            "colab_t4_392_multimodal_ensemble",
            "dinov2_vits14 + GroupDRO (seed 202)",
            "dinov2_vits14 + CE (seed 202, unmitigated)",
        ],
        "teacher_val_weights": weights,
        "num_classes": len(TOP5_CLASSES),
        "dataset": "scin (5-class all-3-view distilled, SCIN Data Use Public License)",
        "is_synthetic": False,
        "img_size": args.student_img_size,
        "test_samples": len(y_te_s),
        "test_accuracy": round(float(accuracy_score(y_te_s, te_preds)), 4),
        "test_balanced_accuracy": round(float(balanced_accuracy_score(y_te_s, te_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_te_s, te_preds, average="macro", zero_division=0)), 4),
        "test_ece": round(float(expected_calibration_error(te_probs, y_te_s)), 4),
        "optimal_T": float(opt_T),
        "kd_alpha": args.kd_alpha,
        "fair_lambda": args.fair_lambda,
        "seed": args.seed,
        "conformal": {
            "alpha": conformal.alpha,
            "global_q_hat": round(conformal.global_q_hat, 4),
            "group_q_hats": {k: round(v, 4) for k, v in conformal.group_q_hats.items()},
            "group_counts": conformal.group_counts,
            "test_coverage": conformal_eval,
        },
        "model_size_mb": size_mb,
        "sha256": sha256,
        "fairness": fairness,
    }
    Path("ml/artifacts/distilled_5class_master_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "model_config.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(json.dumps({str(i): c for i, c in enumerate(TOP5_CLASSES)}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
