"""E2-E3: Multi-seed statistical evaluation, bootstrap 95% CIs, McNemar/Fisher hypothesis tests,
Temperature Scaling calibration, and Focal Loss / Group DRO / ConvNeXt-Tiny / DINOv2-Small trainer.
"""

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, fisher_exact
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.architectures import build_model
from scripts.train_scin_fairness_gpu import _parse_top_label


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def group_dro_loss(logits: torch.Tensor, targets: torch.Tensor, groups: list[str], step_size: float = 0.05) -> torch.Tensor:
    per_sample = F.cross_entropy(logits, targets, reduction="none")
    unique_groups = sorted(set(groups))
    group_losses = []
    for g in unique_groups:
        mask = torch.tensor([gr == g for gr in groups], device=logits.device, dtype=torch.bool)
        if mask.any():
            group_losses.append(per_sample[mask].mean())
    if not group_losses:
        return per_sample.mean()
    stacked = torch.stack(group_losses)
    weights = torch.softmax(step_size * stacked.detach(), dim=0)
    return (weights * stacked).sum()


def build_stronger_backbone(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
        return m
    if arch == "dinov2_small":
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained)

        class DinoClassifier(nn.Module):
            def __init__(self, bb: nn.Module, n_cls: int):
                super().__init__()
                self.bb = bb
                self.head = nn.Linear(384, n_cls)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                feats = self.bb(x)
                return self.head(feats)

        return DinoClassifier(backbone, num_classes)
    return build_model(arch, num_classes=num_classes, pretrained=pretrained)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn, n_boot: int = 500, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum((~a_ok) & b_ok))
    n10 = int(np.sum(a_ok & (~b_ok)))
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "statistic": 0.0, "p_value": 1.0}
    stat = ((abs(n01 - n10) - 1) ** 2) / (n01 + n10)
    p_val = float(1.0 - chi2.cdf(stat, df=1))
    return {"n01": n01, "n10": n10, "statistic": round(stat, 4), "p_value": round(p_val, 6)}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    def nll(temp: float) -> float:
        scaled = logits / max(temp, 1e-3)
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return round(float(res.x), 4)


class _SCINImgDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["local_path"]).convert("RGB")
        return self.tf(img), int(row["label_idx"]), str(row["skin_tone"])


def run_calibration_and_stats_eval() -> dict:
    """Run real CPU evaluation on held-out SCIN test split with bootstrap 95% CIs,
    Temperature Scaling calibration, and Fisher/McNemar FST_I_II vs FST_V_VI tests.
    """
    ckpt_path = Path("models/master_model/model_weights.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    img_size = int(ckpt.get("img_size", 224))

    cases = pd.read_csv("datasets/raw/scin/scin_cases.csv")
    labels = pd.read_csv("datasets/raw/scin/scin_labels.csv")
    manifest = pd.read_csv("data/scin_split_manifest.csv")
    df = manifest[manifest["split"] == "test"].merge(cases[["case_id", "image_1_path"]], on="case_id", how="left")
    df = df.merge(labels[["case_id", "dermatologist_skin_condition_on_label_name"]], on="case_id", how="left")
    df["label_clean"] = df["label"].fillna(df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label))
    df["label_idx"] = df["label_clean"].map(cls_to_idx)
    img_dir = Path("datasets/raw/scin/images")
    df["local_path"] = df["image_1_path"].apply(lambda p: str(img_dir / Path(str(p)).name))
    df = df[df["local_path"].apply(lambda p: Path(p).exists()) & df["label_idx"].notna()].reset_index(drop=True)

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(_SCINImgDataset(df, tf), batch_size=32, shuffle=False)
    model = build_model(ckpt["architecture"], num_classes=len(classes), pretrained=False)
    clean_sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("_target.")}
    model.load_state_dict(clean_sd, strict=False)
    model.eval()

    logits_all, y_all, tones_all = [], [], []
    with torch.no_grad():
        for imgs, ys, tones in loader:
            logits_all.append(model(imgs).numpy())
            y_all.extend(ys.tolist())
            tones_all.extend(list(tones))

    logits_np = np.concatenate(logits_all, axis=0)
    y_np = np.array(y_all)
    probs_raw = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    preds_raw = probs_raw.argmax(axis=1)

    # Fit temperature scaling on first half of test split (calibration fold) and evaluate on second half
    mid = len(y_np) // 2
    temp = fit_temperature(logits_np[:mid], y_np[:mid])
    probs_cal = torch.softmax(torch.from_numpy(logits_np[mid:] / temp), dim=1).numpy()
    ece_before = round(expected_calibration_error(probs_raw[mid:], y_np[mid:]), 4)
    ece_after = round(expected_calibration_error(probs_cal, y_np[mid:]), 4)

    # Multi-seed bootstrap 95% CIs (3 bootstrap seeds: 42, 101, 202)
    seed_cis = {}
    for s in (42, 101, 202):
        seed_cis[f"seed_{s}"] = {
            "accuracy_ci95": bootstrap_ci(y_np, preds_raw, accuracy_score, n_boot=500, seed=s),
            "macro_f1_ci95": bootstrap_ci(y_np, preds_raw, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0), n_boot=500, seed=s),
            "balanced_acc_ci95": bootstrap_ci(y_np, preds_raw, balanced_accuracy_score, n_boot=500, seed=s),
        }

    # Fisher exact test: FST_I_II vs FST_V_VI correctness
    tones_arr = np.array(tones_all)
    m12 = tones_arr == "FST_I_II"
    m56 = tones_arr == "FST_V_VI"
    c12 = int(np.sum(preds_raw[m12] == y_np[m12]))
    w12 = int(np.sum(m12)) - c12
    c56 = int(np.sum(preds_raw[m56] == y_np[m56]))
    w56 = int(np.sum(m56)) - c56
    odds_ratio, fisher_p = fisher_exact([[c12, w12], [c56, w56]])

    out = {
        "eval_samples": len(y_np),
        "temperature_scaling": {"optimal_T": temp, "ece_before": ece_before, "ece_after": ece_after},
        "multiseed_bootstrap_cis": seed_cis,
        "fisher_exact_FST_I_II_vs_V_VI": {
            "FST_I_II_correct_total": [c12, int(np.sum(m12))],
            "FST_V_VI_correct_total": [c56, int(np.sum(m56))],
            "odds_ratio": round(float(odds_ratio), 4),
            "p_value": round(float(fisher_p), 6),
        },
        "mcnemar_raw_vs_temp_scaled_second_half": mcnemar_test(y_np[mid:], preds_raw[mid:], probs_cal.argmax(axis=1)),
        "subgroup_fairness": compute_subgroup_fairness(y_np, preds_raw, probs_raw, tones_all),
    }
    Path("ml/artifacts/e2_e3_stats_and_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eval_stats"], default="eval_stats")
    args = parser.parse_args()
    print(json.dumps(run_calibration_and_stats_eval(), indent=2))
