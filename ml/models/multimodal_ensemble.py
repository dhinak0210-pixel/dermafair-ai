"""Multimodal metadata fusion, EMA weights, Mixup, 4-view TTA, and soft-voting ensemble utilities."""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.transforms import functional as TF

SCIN_BINARY_META_COLS = [
    "textures_raised_or_bumpy",
    "textures_flat",
    "textures_rough_or_flaky",
    "textures_fluid_filled",
    "body_parts_head_or_neck",
    "body_parts_arm",
    "body_parts_palm",
    "body_parts_back_of_hand",
    "body_parts_torso_front",
    "body_parts_torso_back",
    "body_parts_genitalia_or_groin",
    "body_parts_buttocks",
    "body_parts_leg",
    "body_parts_foot_top_or_side",
    "body_parts_foot_sole",
    "body_parts_other",
    "condition_symptoms_bothersome_appearance",
    "condition_symptoms_bleeding",
    "condition_symptoms_increasing_size",
    "condition_symptoms_darkening",
    "condition_symptoms_itching",
    "condition_symptoms_burning",
    "condition_symptoms_pain",
]

SCIN_CAT_COLS = ["sex_at_birth", "age_group", "condition_duration"]


def encode_scin_metadata(df: pd.DataFrame, cat_vocab: dict[str, list[str]] | None = None) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Encode non-sensitive clinical metadata (textures, body sites, symptoms, age, sex, duration).
    Excludes skin-tone/race columns to prevent sensitive-attribute leakage.
    """
    cols: list[np.ndarray] = []
    for c in SCIN_BINARY_META_COLS:
        if c in df.columns:
            vals = df[c].map(lambda v: 1.0 if str(v).strip().upper() in {"YES", "TRUE", "1", "1.0"} else 0.0).to_numpy(dtype=np.float32)
        else:
            vals = np.zeros(len(df), dtype=np.float32)
        cols.append(vals[:, None])

    vocab = {} if cat_vocab is None else cat_vocab
    for c in SCIN_CAT_COLS:
        series = df[c].fillna("UNKNOWN").astype(str) if c in df.columns else pd.Series(["UNKNOWN"] * len(df))
        if cat_vocab is None:
            vocab[c] = sorted(series.unique().tolist())
        cats = vocab[c]
        oh = np.zeros((len(df), len(cats)), dtype=np.float32)
        cat_to_idx = {k: i for i, k in enumerate(cats)}
        for row_i, val in enumerate(series):
            if val in cat_to_idx:
                oh[row_i, cat_to_idx[val]] = 1.0
        cols.append(oh)

    return np.concatenate(cols, axis=1), vocab


class MultimodalFusionHead(nn.Module):
    """Fuses image embeddings with clinical tabular metadata via residual MLP."""

    def __init__(self, img_dim: int, meta_dim: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.img_norm = nn.LayerNorm(img_dim)
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(img_dim + 64, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, img_feat: torch.Tensor, meta_feat: torch.Tensor) -> torch.Tensor:
        x_img = self.img_norm(img_feat)
        x_meta = self.meta_mlp(meta_feat)
        return self.classifier(torch.cat([x_img, x_meta], dim=1))


class ModelEMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(self.decay * v + (1.0 - self.decay) * msd[k].detach())
            else:
                v.copy_(msd[k])


def mixup_batch(x: torch.Tensor, y: torch.Tensor, num_classes: int, alpha: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixup augmentation returning mixed inputs and soft targets."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    y_oh = torch.zeros(x.size(0), num_classes, device=x.device)
    y_oh.scatter_(1, y.unsqueeze(1), 1.0)
    y_perm = torch.zeros_like(y_oh)
    y_perm.scatter_(1, y[idx].unsqueeze(1), 1.0)
    return mixed_x, lam * y_oh + (1.0 - lam) * y_perm


@torch.no_grad()
def tta_4view_logits(backbone: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    """Extract averaged features across 4 geometric views (orig, hflip, vflip, hvflip)."""
    views = [
        imgs,
        TF.hflip(imgs),
        TF.vflip(imgs),
        TF.vflip(TF.hflip(imgs)),
    ]
    feats = [backbone(v) for v in views]
    return torch.stack(feats, dim=0).mean(dim=0)


def soft_vote_ensemble(probs_list: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    """Weighted soft-voting probability average across multiple models."""
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    total_w = sum(weights)
    out = np.zeros_like(probs_list[0], dtype=np.float64)
    for p, w in zip(probs_list, weights):
        out += (w / total_w) * p
    return out
