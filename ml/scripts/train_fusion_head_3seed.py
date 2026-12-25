"""Phase 1.5: Train 3-seed Group DRO fusion head (seeds 42, 101, 202) on cached 6144-d
google/derm-foundation embeddings and fuse with FAISS kNN vote + DermLIP zero-shot probabilities.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from scripts.run_multiseed_mitigations import fit_temperature, group_dro_loss

SEEDS = [42, 101, 202]


class FusionMLPHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fuse_probabilities(
    head_prob: np.ndarray,
    faiss_prob: np.ndarray | None = None,
    dermlip_prob: np.ndarray | None = None,
    alpha: float = 0.65,
    beta: float = 0.20,
    gamma: float = 0.15,
) -> np.ndarray:
    """Temperature-scaled weighted fusion of head, FAISS kNN vote, and DermLIP zero-shot probs."""
    total_w = alpha
    fused = alpha * head_prob
    if faiss_prob is not None:
        fused = fused + beta * faiss_prob
        total_w += beta
    if dermlip_prob is not None:
        fused = fused + gamma * dermlip_prob
        total_w += gamma
    return fused / max(total_w, 1e-8)


def train_single_seed(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: list[str],
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    g_te: list[str],
    num_classes: int,
    seed: int,
    epochs: int = 25,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = FusionMLPHead(x_tr.shape[1], num_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(torch.tensor(x_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long), torch.arange(len(y_tr)))
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by, bi in loader:
            opt.zero_grad()
            logits = model(bx)
            bg = [g_tr[int(i)] for i in bi.tolist()]
            loss = group_dro_loss(logits, by, bg, step_size=0.05)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(x_val, dtype=torch.float32)).numpy()
        te_logits = model(torch.tensor(x_te, dtype=torch.float32)).numpy()

    temp = fit_temperature(val_logits, y_val)
    probs = torch.softmax(torch.from_numpy(te_logits / temp), dim=1).numpy()
    preds = probs.argmax(axis=1)
    fair = compute_subgroup_fairness(y_te, preds, probs, g_te)

    return {
        "seed": seed,
        "optimal_T": temp,
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        "ece": round(expected_calibration_error(probs, y_te), 4),
        "max_min_recall_gap": fair["max_min_recall_gap"],
        "state_dict": model.state_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", default="ml/artifacts/embeddings")
    parser.add_argument("--splits", default="ml/artifacts/splits_v2.json")
    parser.add_argument("--out-dir", default="ml/artifacts/v2_fusion")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    if not (emb_dir / "id_train_derm_foundation.npy").exists():
        print(f"Missing cached embeddings in {emb_dir}. Run ml/scripts/extract_embeddings_v2.py on Colab T4 first.")
        return

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    id_classes = splits["id_classes"]
    cls_to_idx = {c: i for i, c in enumerate(id_classes)}

    def _load(name: str):
        x = np.load(emb_dir / f"{name}_derm_foundation.npy").astype(np.float32)
        recs = json.loads((emb_dir / f"{name}_meta.json").read_text(encoding="utf-8"))
        y = np.array([cls_to_idx[r["disease"]] for r in recs], dtype=np.int64)
        g = [r.get("fst_group", "UNANNOTATED") for r in recs]
        return x, y, g

    x_tr, y_tr, g_tr = _load("id_train")
    x_val, y_val, _ = _load("id_val")
    x_te, y_te, g_te = _load("id_test")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for s in SEEDS:
        r = train_single_seed(x_tr, y_tr, g_tr, x_val, y_val, x_te, y_te, g_te, len(id_classes), seed=s)
        torch.save({"state_dict": r.pop("state_dict"), "classes": id_classes, "optimal_T": r["optimal_T"]}, out_dir / f"fusion_head_s{s}.pt")
        results.append(r)

    Path(out_dir / "fusion_3seed_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
