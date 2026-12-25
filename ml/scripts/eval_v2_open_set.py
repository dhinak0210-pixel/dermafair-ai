"""Phase 6: Evaluate DermaFair AI v2 open-set, rare-disease FAISS (1-shot / 5-shot),
near-OOD / far-OOD AUROC & FPR95, and OOD Fairness Gap (Delta_OOD).
"""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sklearn.metrics import roc_auc_score

from ml.ood.mars_detector import MaRSDetector
from ml.ood.mondrian_calibrator import MondrianCalibrator
from ml.scripts.train_fusion_head_3seed import SEEDS, train_single_seed
from scripts.check_fairness_gate import compute_ood_fairness_gap


def _fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    # Higher score = more OOD
    thresh = np.percentile(id_scores, 95.0)
    return round(float(np.mean(ood_scores <= thresh)), 4)


def evaluate_rare_faiss(
    id_train_vecs: np.ndarray,
    rare_vecs: np.ndarray,
    rare_labels: list[str],
    id_labels: list[str],
) -> dict:
    """Evaluate 1-shot and 5-shot FAISS retrieval recall on held-out rare classes."""
    if len(rare_vecs) == 0:
        return {"rare_classes": 0, "top1_recall": 0.0, "top5_recall": 0.0}

    def _norm(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

    # Hold out 1 query per rare class (with >=2 images) against 1-shot reference + ID memory
    by_cls: dict[str, list[int]] = {}
    for i, c in enumerate(rare_labels):
        by_cls.setdefault(c, []).append(i)

    ref_vecs, ref_labels, q_vecs, q_labels = [ _norm(id_train_vecs) ], list(id_labels), [], []
    for c, idxs in by_cls.items():
        if len(idxs) >= 2:
            ref_vecs.append(_norm(rare_vecs[idxs[:1]]))
            ref_labels.append(c)
            for qi in idxs[1:]:
                q_vecs.append(rare_vecs[qi])
                q_labels.append(c)

    if not q_vecs:
        return {"rare_classes": len(by_cls), "queries": 0, "top1_recall": 0.0, "top5_recall": 0.0}

    all_ref = np.concatenate(ref_vecs, axis=0)
    index = faiss.IndexFlatIP(all_ref.shape[1])
    index.add(all_ref)

    q_mat = _norm(np.stack(q_vecs, axis=0))
    _sims, nn_idx = index.search(q_mat, 5)
    t1 = sum(1 for row, gt in zip(nn_idx, q_labels) if ref_labels[row[0]] == gt) / len(q_labels)
    t5 = sum(1 for row, gt in zip(nn_idx, q_labels) if any(ref_labels[j] == gt for j in row)) / len(q_labels)
    return {"rare_classes": len(by_cls), "queries": len(q_labels), "top1_recall": round(t1, 4), "top5_recall": round(t5, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", default="ml/artifacts/embeddings")
    parser.add_argument("--splits", default="ml/artifacts/splits_v2.json")
    parser.add_argument("--out", default="ml/artifacts/v2_open_set_report.json")
    parser.add_argument("--emb-suffix", default="auto", help="auto, _derm_foundation.npy, or _dermlip.npy")
    args = parser.parse_args()

    emb_dir = Path(args.emb_dir)
    if args.emb_suffix == "auto":
        suffix = "_derm_foundation.npy" if (emb_dir / "id_train_derm_foundation.npy").exists() else "_dermlip.npy"
    else:
        suffix = args.emb_suffix
    if not (emb_dir / f"id_train{suffix}").exists():
        print(f"Missing cached embeddings in {emb_dir} (*{suffix}). Run ml/scripts/extract_embeddings_v2.py on Colab T4 first.")
        return

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    id_classes = splits["id_classes"]
    cls_to_idx = {c: i for i, c in enumerate(id_classes)}

    def _load(name: str):
        x = np.load(emb_dir / f"{name}{suffix}").astype(np.float32)
        recs = json.loads((emb_dir / f"{name}_meta.json").read_text(encoding="utf-8"))
        return x, recs

    x_tr, r_tr = _load("id_train")
    x_val, r_val = _load("id_val")
    x_te, r_te = _load("id_test")
    x_rare, r_rare = _load("rare_fewshot")
    x_near, _ = _load("near_ood")

    y_tr = np.array([cls_to_idx[r["disease"]] for r in r_tr], dtype=np.int64)
    y_val = np.array([cls_to_idx[r["disease"]] for r in r_val], dtype=np.int64)
    y_te = np.array([cls_to_idx[r["disease"]] for r in r_te], dtype=np.int64)
    g_tr = [r.get("fst_group", "UNANNOTATED") for r in r_tr]
    g_val = [r.get("fst_group", "UNANNOTATED") for r in r_val]
    g_te = [r.get("fst_group", "UNANNOTATED") for r in r_te]

    t0 = time.perf_counter()
    seed_runs = [
        {k: v for k, v in train_single_seed(x_tr, y_tr, g_tr, x_val, y_val, x_te, y_te, g_te, len(id_classes), s).items() if k != "state_dict"}
        for s in SEEDS
    ]

    mars = MaRSDetector(in_dim=x_tr.shape[1])
    mars.fit(x_tr, x_val)
    s_val = mars.score(x_val)
    s_te = mars.score(x_te)
    s_near = mars.score(x_near)

    cal = MondrianCalibrator(quantile=0.95, min_group_n=30).fit(s_val, g_val)
    far_by_group = {}
    for g in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
        mask = np.array(g_te) == g
        if np.any(mask):
            abstain = [cal.predict_ood(float(sc), g)["is_unknown"] for sc in s_te[mask]]
            far_by_group[g] = round(float(np.mean(abstain)), 4)

    delta_ood = compute_ood_fairness_gap(far_by_group.get("FST_I_II", 0.0), far_by_group.get("FST_V_VI", 0.0))
    near_auroc = roc_auc_score(np.concatenate([np.zeros(len(s_te)), np.ones(len(s_near))]), np.concatenate([s_te, s_near]))

    rare_metrics = evaluate_rare_faiss(
        x_tr,
        x_rare,
        [r["disease"] for r in r_rare],
        [r["disease"] for r in r_tr],
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    report = {
        "id_3seed_runs": seed_runs,
        "rare_fewshot_faiss": rare_metrics,
        "near_ood_mars": {"auroc": round(float(near_auroc), 4), "fpr95": _fpr95(s_te, s_near)},
        "ood_fairness": {"far_by_group": far_by_group, "delta_ood": delta_ood},
        "eval_duration_s": elapsed_s,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
