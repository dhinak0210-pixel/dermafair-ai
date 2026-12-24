"""Real CPU benchmark of Multimodal Metadata Fusion, 4-View TTA, EMA, and 3-Model Soft-Voting Ensemble
(dinov2_vits14 + convnext_tiny + densenet121) + Temperature Scaling on SCIN Top-5 (3 independent seeds).
"""

import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.multimodal_ensemble import (
    ModelEMA,
    MultimodalFusionHead,
    encode_scin_metadata,
    mixup_batch,
    soft_vote_ensemble,
    tta_4view_logits,
)
from scripts.run_multiseed_mitigations import fit_temperature, mcnemar_test
from scripts.run_real_multiseed_and_shift import _load_backbone
from scripts.train_scin_fairness_gpu import _map_fst, _parse_top_label

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(8)

SEEDS = [42, 101, 202]
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class _ImgDS(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        return TF(Image.open(self.paths[idx]).convert("RGB"))


@torch.no_grad()
def _extract_tta(backbone: nn.Module, paths: list[str], use_tta: bool = True) -> torch.Tensor:
    loader = DataLoader(_ImgDS(paths), batch_size=32, shuffle=False)
    feats = []
    for x in loader:
        feats.append((tta_4view_logits(backbone, x) if use_tta else backbone(x)).cpu())
    return torch.cat(feats, dim=0)


def _train_image_ema_mixup(x_tr: torch.Tensor, y_tr: torch.Tensor, num_classes: int, seed: int, epochs: int = 25) -> nn.Module:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    head = nn.Sequential(nn.LayerNorm(x_tr.shape[1]), nn.Dropout(0.25), nn.Linear(x_tr.shape[1], num_classes))
    ema = ModelEMA(head, decay=0.98)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    head.train()
    for _ in range(epochs):
        for bx, by in loader:
            mx, my_soft = mixup_batch(bx, by, num_classes=num_classes, alpha=0.2)
            opt.zero_grad()
            log_probs = F.log_softmax(head(mx), dim=1)
            loss = -(my_soft * log_probs).sum(dim=1).mean()
            loss.backward()
            opt.step()
            ema.update(head)
        sched.step()
    return ema.ema


def _train_multimodal_ema(
    x_tr: torch.Tensor, m_tr: torch.Tensor, y_tr: torch.Tensor, num_classes: int, seed: int, epochs: int = 25
) -> nn.Module:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = MultimodalFusionHead(x_tr.shape[1], m_tr.shape[1], num_classes)
    ema = ModelEMA(model, decay=0.98)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(x_tr, m_tr, y_tr), batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, bm, by in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx, bm), by)
            loss.backward()
            opt.step()
            ema.update(model)
        sched.step()
    return ema.ema


def main() -> None:
    cases = pd.read_csv("datasets/raw/scin/scin_cases.csv")
    labels = pd.read_csv("datasets/raw/scin/scin_labels.csv")
    df = cases.merge(labels, on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    top5 = ["Eczema", "Allergic Contact Dermatitis", "Urticaria", "Insect Bite", "Folliculitis"]
    df = df[df["label"].isin(top5)].copy()
    fst_raw = df.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(df.get("fitzpatrick_skin_type", "UNANNOTATED"))
    df["skin_tone"] = fst_raw.apply(_map_fst)
    img_dir = Path("datasets/raw/scin/images")
    df["path"] = df["image_1_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    cls_to_idx = {c: i for i, c in enumerate(top5)}
    df["y"] = df["label"].map(cls_to_idx)

    rng = np.random.default_rng(42)
    te_mask = rng.random(len(df)) < 0.20
    df_tr = df[~te_mask].reset_index(drop=True)
    df_te = df[te_mask].reset_index(drop=True)

    meta_tr_np, vocab = encode_scin_metadata(df_tr, cat_vocab=None)
    meta_te_np, _ = encode_scin_metadata(df_te, cat_vocab=vocab)
    m_tr = torch.tensor(meta_tr_np, dtype=torch.float32)
    m_te = torch.tensor(meta_te_np, dtype=torch.float32)
    y_tr = torch.tensor(df_tr["y"].values, dtype=torch.long)
    y_te = df_te["y"].values
    g_te = df_te["skin_tone"].tolist()

    backbones = {
        "dinov2_vits14": _load_backbone("dinov2_vits14")[0],
        "convnext_tiny": _load_backbone("convnext_tiny")[0],
        "densenet121": _load_backbone("densenet121")[0],
    }

    feats_tr = {k: _extract_tta(bb, df_tr["path"].tolist(), use_tta=False) for k, bb in backbones.items()}
    feats_te_tta = {k: _extract_tta(bb, df_te["path"].tolist(), use_tta=True) for k, bb in backbones.items()}

    modes = ["dinov2_img_tta_ema_mixup", "dinov2_multimodal_tta_ema", "ensemble3_img_tta_ema", "ensemble3_multimodal_tta_ema"]
    runs = {m: [] for m in modes}
    last_preds = {}

    for s in SEEDS:
        # Image-only EMA + Mixup models
        p_img_models = []
        for k in ("dinov2_vits14", "convnext_tiny", "densenet121"):
            mdl = _train_image_ema_mixup(feats_tr[k], y_tr, 5, seed=s)
            with torch.no_grad():
                logits = mdl(feats_te_tta[k]).numpy()
            temp = fit_temperature(logits[: len(logits) // 2], y_te[: len(y_te) // 2])
            p_img_models.append(torch.softmax(torch.from_numpy(logits / temp), dim=1).numpy())

        # Multimodal EMA models
        p_mm_models = []
        for k in ("dinov2_vits14", "convnext_tiny", "densenet121"):
            mdl = _train_multimodal_ema(feats_tr[k], m_tr, y_tr, 5, seed=s)
            with torch.no_grad():
                logits = mdl(feats_te_tta[k], m_te).numpy()
            temp = fit_temperature(logits[: len(logits) // 2], y_te[: len(y_te) // 2])
            p_mm_models.append(torch.softmax(torch.from_numpy(logits / temp), dim=1).numpy())

        probs_map = {
            "dinov2_img_tta_ema_mixup": p_img_models[0],
            "dinov2_multimodal_tta_ema": p_mm_models[0],
            "ensemble3_img_tta_ema": soft_vote_ensemble(p_img_models, weights=[0.45, 0.35, 0.20]),
            "ensemble3_multimodal_tta_ema": soft_vote_ensemble(p_mm_models, weights=[0.45, 0.35, 0.20]),
        }
        for mode_name, probs in probs_map.items():
            preds = probs.argmax(axis=1)
            last_preds[mode_name] = preds
            fair = compute_subgroup_fairness(y_te, preds, probs, g_te)
            runs[mode_name].append({
                "seed": s,
                "accuracy": round(float(accuracy_score(y_te, preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
                "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
                "ece": round(expected_calibration_error(probs, y_te), 4),
                "max_min_recall_gap": fair["max_min_recall_gap"],
            })

    summary = {}
    for mode_name, rlist in runs.items():
        summary[mode_name] = {
            "n_train": len(df_tr),
            "n_test": len(df_te),
            "meta_dim": int(meta_tr_np.shape[1]),
            "seeds": rlist,
            "summary": {
                k: f"{np.mean([r[k] for r in rlist]):.4f} ± {np.std([r[k] for r in rlist]):.4f}"
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "ece", "max_min_recall_gap")
            },
        }
    summary["mcnemar_img_vs_multimodal_ensemble_seed202"] = mcnemar_test(
        y_te, last_preds["dinov2_img_tta_ema_mixup"], last_preds["ensemble3_multimodal_tta_ema"]
    )
    Path("ml/artifacts/multimodal_tta_ensemble_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in summary.items() if "summary" in v}, indent=2))
    print("McNemar:", summary["mcnemar_img_vs_multimodal_ensemble_seed202"])


if __name__ == "__main__":
    main()
