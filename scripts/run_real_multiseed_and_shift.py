"""True 3-seed independent training (seeds 42, 101, 202), stronger baselines (dinov2_vits14, resnet50/convnext_tiny),
fairness/calibration mitigations (FocalLoss, GroupDRO, Temperature Scaling), harmonized cross-dataset zero-shot shift
(HAM10000 -> BCN20000 & MILK10k), and real non-skin OOD evaluation (CIFAR-100 AUROC & FPR@95TPR).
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR100

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from scripts.run_multiseed_mitigations import FocalLoss, fit_temperature, group_dro_loss, mcnemar_test
from scripts.train_scin_fairness_gpu import _map_fst, _parse_top_label

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(8)

SEEDS = [42, 101, 202]
TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class _PathDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        return TF(Image.open(self.paths[idx]).convert("RGB"))


def _load_backbone(name: str) -> tuple[nn.Module, int, str]:
    if name == "dinov2_vits14":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
        m.eval()
        return m, 384, "dinov2_vits14"
    if name == "convnext_tiny":
        try:
            from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

            m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
            m.classifier[2] = nn.Identity()
            m.eval()
            return m, 768, "convnext_tiny"
        except Exception:
            from torchvision.models import ResNet50_Weights, resnet50

            m = resnet50(weights=ResNet50_Weights.DEFAULT)
            m.fc = nn.Identity()
            m.eval()
            return m, 2048, "resnet50"
    from torchvision.models import DenseNet121_Weights, densenet121

    m = densenet121(weights=DenseNet121_Weights.DEFAULT)
    m.classifier = nn.Identity()
    m.eval()
    return m, 1024, "densenet121"


@torch.no_grad()
def _extract_features(backbone: nn.Module, paths: list[str]) -> torch.Tensor:
    loader = DataLoader(_PathDataset(paths), batch_size=32, shuffle=False)
    feats = [backbone(x).cpu() for x in loader]
    return torch.cat(feats, dim=0)


@torch.no_grad()
def _extract_cifar_features(backbone: nn.Module, n: int = 500) -> torch.Tensor:
    ds = CIFAR100(root="datasets/raw/cifar100", train=False, download=False)
    imgs = torch.stack([TF(ds[i][0]) for i in range(n)])
    feats = []
    for i in range(0, len(imgs), 32):
        feats.append(backbone(imgs[i : i + 32]).cpu())
    return torch.cat(feats, dim=0)


def _train_head_seed(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    g_tr: list[str] | None,
    num_classes: int,
    seed: int,
    mitigation: str = "ce",
    epochs: int = 25,
) -> nn.Module:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    in_dim = x_tr.shape[1]
    head = nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Dropout(0.25),
        nn.Linear(in_dim, num_classes),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    idx_ds = TensorDataset(x_tr, y_tr, torch.arange(len(y_tr)))
    loader = DataLoader(idx_ds, batch_size=64, shuffle=True)
    focal = FocalLoss(gamma=2.0)

    head.train()
    for _ in range(epochs):
        for bx, by, bi in loader:
            opt.zero_grad()
            logits = head(bx)
            if mitigation == "focal":
                loss = focal(logits, by)
            elif mitigation == "group_dro" and g_tr is not None:
                bg = [g_tr[int(i)] for i in bi.tolist()]
                loss = group_dro_loss(logits, by, bg, step_size=0.05)
            else:
                loss = F.cross_entropy(logits, by)
            loss.backward()
            opt.step()
        sched.step()
    head.eval()
    return head


def _fpr_at_95_tpr(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    # Higher score = more ID
    thresh = np.percentile(id_scores, 5.0)
    return round(float(np.mean(ood_scores >= thresh)), 4)


def run_binary_shift_and_ood(backbones: dict[str, tuple[nn.Module, int, str]]) -> dict:
    """Task A + C: HAM10000 -> BCN20000 & MILK10k harmonized Benign/Malignant shift + CIFAR-100 OOD."""
    dfs = {}
    for ds_id in ("ham10000", "bcn20000", "milk10k"):
        df = pd.read_csv(f"data/{ds_id}_split_manifest.csv")
        df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])].copy()
        df["y"] = (df["diagnosis_1"] == "Malignant").astype(int)
        df["path"] = df["isic_id"].apply(lambda x, d=ds_id: str(Path("datasets/raw") / d / "images" / f"{x}.jpg"))
        df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
        dfs[ds_id] = df

    ham_tr = dfs["ham10000"][dfs["ham10000"]["split"] == "train"].reset_index(drop=True)
    ham_te = dfs["ham10000"][dfs["ham10000"]["split"] == "test"].reset_index(drop=True)
    bcn_all = dfs["bcn20000"]
    milk_all = dfs["milk10k"]

    out = {}
    out_dir = Path("ml/artifacts/multiseed")
    out_dir.mkdir(parents=True, exist_ok=True)

    for req_name, (bb, _dim, actual_name) in backbones.items():
        x_tr = _extract_features(bb, ham_tr["path"].tolist())
        x_te = _extract_features(bb, ham_te["path"].tolist())
        x_bcn = _extract_features(bb, bcn_all["path"].tolist())
        x_milk = _extract_features(bb, milk_all["path"].tolist())
        x_cifar = _extract_cifar_features(bb, n=500)

        y_tr = torch.tensor(ham_tr["y"].values, dtype=torch.long)
        y_te = ham_te["y"].values
        y_bcn = bcn_all["y"].values
        y_milk = milk_all["y"].values

        seed_runs = []
        for s in SEEDS:
            head = _train_head_seed(x_tr, y_tr, None, num_classes=2, seed=s, mitigation="ce")
            torch.save({"backbone": actual_name, "seed": s, "state_dict": head.state_dict()}, out_dir / f"ham_bin_{actual_name}_s{s}.pt")
            with torch.no_grad():
                p_te = torch.softmax(head(x_te), dim=1)[:, 1].numpy()
                l_te = head(x_te)
                p_bcn = torch.softmax(head(x_bcn), dim=1)[:, 1].numpy()
                p_milk = torch.softmax(head(x_milk), dim=1)[:, 1].numpy()
                l_cif = head(x_cifar)

                e_id = torch.logsumexp(l_te, dim=1).numpy()
                e_ood = torch.logsumexp(l_cif, dim=1).numpy()
                ood_labels = np.concatenate([np.ones(len(e_id)), np.zeros(len(e_ood))])
                ood_auroc = roc_auc_score(ood_labels, np.concatenate([e_id, e_ood]))

            seed_runs.append({
                "seed": s,
                "ham_test_acc": round(float(accuracy_score(y_te, p_te >= 0.5)), 4),
                "ham_test_auc": round(float(roc_auc_score(y_te, p_te)), 4),
                "bcn_shift_acc": round(float(accuracy_score(y_bcn, p_bcn >= 0.5)), 4),
                "bcn_shift_auc": round(float(roc_auc_score(y_bcn, p_bcn)), 4),
                "milk_shift_acc": round(float(accuracy_score(y_milk, p_milk >= 0.5)), 4),
                "milk_shift_auc": round(float(roc_auc_score(y_milk, p_milk)), 4),
                "cifar100_ood_auroc": round(float(ood_auroc), 4),
                "cifar100_ood_fpr95": _fpr_at_95_tpr(e_id, e_ood),
            })

        def _ms(k: str, runs=seed_runs) -> str:
            vals = [r[k] for r in runs]
            return f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"

        out[actual_name] = {
            "requested": req_name,
            "seeds": seed_runs,
            "summary": {
                "ham_test_acc": _ms("ham_test_acc"),
                "ham_test_auc": _ms("ham_test_auc"),
                "bcn_shift_acc": _ms("bcn_shift_acc"),
                "bcn_shift_auc": _ms("bcn_shift_auc"),
                "milk_shift_acc": _ms("milk_shift_acc"),
                "milk_shift_auc": _ms("milk_shift_auc"),
                "cifar100_ood_auroc": _ms("cifar100_ood_auroc"),
                "cifar100_ood_fpr95": _ms("cifar100_ood_fpr95"),
            },
        }
    return out


def run_scin_fairness_mitigations(backbones: dict[str, tuple[nn.Module, int, str]]) -> dict:
    """Task B: True 3-seed independent training on SCIN Top-5 fairness benchmark with CE, FocalLoss, GroupDRO, TempScaling."""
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
    # Deterministic case_id split (80/20)
    rng = np.random.default_rng(42)
    te_mask = rng.random(len(df)) < 0.20
    df_tr = df[~te_mask].reset_index(drop=True)
    df_te = df[te_mask].reset_index(drop=True)

    out_dir = Path("ml/artifacts/multiseed")
    configs = [
        ("densenet121", "ce"),
        ("dinov2_vits14", "ce"),
        ("dinov2_vits14", "focal"),
        ("dinov2_vits14", "group_dro"),
    ]
    results = {}
    feats_cache = {}
    for bb_name, mit in configs:
        bb, _dim, actual_bb = backbones[bb_name]
        if actual_bb not in feats_cache:
            feats_cache[actual_bb] = (
                _extract_features(bb, df_tr["path"].tolist()),
                _extract_features(bb, df_te["path"].tolist()),
            )
        x_tr, x_te = feats_cache[actual_bb]
        y_tr = torch.tensor(df_tr["y"].values, dtype=torch.long)
        y_te = df_te["y"].values
        g_tr = df_tr["skin_tone"].tolist()
        g_te = df_te["skin_tone"].tolist()

        seed_runs = []
        last_preds = None
        for s in SEEDS:
            head = _train_head_seed(x_tr, y_tr, g_tr, num_classes=5, seed=s, mitigation=mit)
            torch.save({"backbone": actual_bb, "mitigation": mit, "seed": s, "state_dict": head.state_dict()}, out_dir / f"scin5_{actual_bb}_{mit}_s{s}.pt")
            with torch.no_grad():
                logits = head(x_te).numpy()
            probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
            preds = probs.argmax(axis=1)
            last_preds = preds
            temp = fit_temperature(logits[: len(logits) // 2], y_te[: len(y_te) // 2])
            probs_cal = torch.softmax(torch.from_numpy(logits / temp), dim=1).numpy()
            fair = compute_subgroup_fairness(y_te, preds, probs, g_te)
            seed_runs.append({
                "seed": s,
                "accuracy": round(float(accuracy_score(y_te, preds)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
                "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
                "ece_raw": round(expected_calibration_error(probs, y_te), 4),
                "ece_temp_scaled": round(expected_calibration_error(probs_cal, y_te), 4),
                "optimal_T": temp,
                "max_min_recall_gap": fair["max_min_recall_gap"],
                "fairness": fair,
            })

        key = f"{actual_bb}_{mit}"
        results[key] = {
            "n_train": len(df_tr),
            "n_test": len(df_te),
            "seeds": seed_runs,
            "summary": {
                k: f"{np.mean([r[k] for r in seed_runs]):.4f} ± {np.std([r[k] for r in seed_runs]):.4f}"
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "ece_raw", "ece_temp_scaled", "max_min_recall_gap")
            },
            "_last_preds": last_preds.tolist() if last_preds is not None else [],
        }

    # McNemar between densenet121_ce and dinov2_vits14_ce
    if "densenet121_ce" in results and "dinov2_vits14_ce" in results:
        results["mcnemar_densenet_vs_dinov2_seed202"] = mcnemar_test(
            y_te,
            np.array(results["densenet121_ce"]["_last_preds"]),
            np.array(results["dinov2_vits14_ce"]["_last_preds"]),
        )
    for k in list(results.keys()):
        if isinstance(results[k], dict) and "_last_preds" in results[k]:
            del results[k]["_last_preds"]
    return results


def main() -> None:
    backbones = {
        "densenet121": _load_backbone("densenet121"),
        "dinov2_vits14": _load_backbone("dinov2_vits14"),
        "convnext_tiny": _load_backbone("convnext_tiny"),
    }
    report = {
        "binary_shift_and_cifar100_ood": run_binary_shift_and_ood(backbones),
        "scin_top5_multiseed_mitigations": run_scin_fairness_mitigations(backbones),
    }
    Path("ml/artifacts/real_multiseed_and_shift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved ml/artifacts/real_multiseed_and_shift_report.json")


if __name__ == "__main__":
    main()
