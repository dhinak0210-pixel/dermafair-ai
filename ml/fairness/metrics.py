import math
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + (z**2) / total
    center = (p + (z**2) / (2 * total)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop = np.mean(in_bin)
        if prop > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop
    return round(float(ece), 4)


def compute_subgroup_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    subgroups: list[str],
) -> dict[str, Any]:
    """Compute per-subgroup metrics, Wilson CIs, ECE, and fairness gaps."""
    unique_groups = sorted(set(subgroups))
    group_results: dict[str, Any] = {}
    recalls = []

    for grp in unique_groups:
        mask = np.array([s == grp for s in subgroups])
        n = int(np.sum(mask))
        if n == 0:
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        pr = probs[mask]

        acc = float(accuracy_score(yt, yp))
        prec = float(precision_score(yt, yp, average="macro", zero_division=0))
        rec = float(recall_score(yt, yp, average="macro", zero_division=0))
        f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        ece = expected_calibration_error(pr, yt)
        ci_low, ci_high = wilson_ci(int(np.sum(yt == yp)), n)

        recalls.append(rec)
        group_results[grp] = {
            "sample_count": n,
            "accuracy": round(acc, 4),
            "accuracy_ci_95": [ci_low, ci_high],
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "f1_macro": round(f1, 4),
            "ece": ece,
        }

    tpr_gap = round(max(recalls) - min(recalls), 4) if len(recalls) >= 2 else 0.0
    return {
        "subgroups": group_results,
        "max_min_recall_gap": tpr_gap,
        "note": "Subgroup metrics are computed only on available annotations and are not clinical validation.",
    }
