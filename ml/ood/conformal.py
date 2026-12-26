"""Subgroup-aware (Mondrian) split conformal prediction for DermaFair AI.

Produces finite-sample distribution-free prediction sets C(x) at target
coverage 1 - alpha. When per-FST calibration counts are sufficient
(n >= min_group_size), group-conditional thresholds q_hat[g] are used to
prevent under-coverage on underrepresented skin-tone subgroups.

Reference: Vovk et al. (2005); Angelopoulos & Bates (2021),
"A Gentle Introduction to Conformal Prediction and Distribution-Free UQ".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MondrianConformalCalibrator:
    alpha: float = 0.10
    min_group_size: int = 20
    global_q_hat: float = 0.85
    group_q_hats: dict[str, float] = field(default_factory=dict)
    group_counts: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def _nonconformity_scores(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Simple LAC (Least Ambiguous set-valued Classifier) score: 1 - p(y_true)."""
        p = np.clip(probs, 0.0, 1.0)
        idx = np.arange(len(y_true))
        return 1.0 - p[idx, y_true]

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def fit(self, val_probs: np.ndarray, val_y: np.ndarray, val_groups: list[str]) -> MondrianConformalCalibrator:
        scores = self._nonconformity_scores(val_probs, val_y)
        self.global_q_hat = self._conformal_quantile(scores, self.alpha)
        self.group_q_hats = {}
        self.group_counts = {}
        groups_arr = np.asarray(val_groups)
        for g in sorted(set(val_groups)):
            mask = groups_arr == g
            count = int(mask.sum())
            self.group_counts[g] = count
            if count >= self.min_group_size:
                self.group_q_hats[g] = self._conformal_quantile(scores[mask], self.alpha)
        return self

    def threshold_for(self, group: str | None = None) -> tuple[float, str]:
        if group and group in self.group_q_hats:
            return self.group_q_hats[group], f"mondrian:{group}"
        return self.global_q_hat, "global_fallback"

    def predict_set(
        self,
        probs: np.ndarray,
        classes: list[str],
        group: str | None = None,
    ) -> tuple[list[str], float, str]:
        q_hat, source = self.threshold_for(group)
        min_prob = max(0.0, 1.0 - q_hat)
        indices = [i for i, p in enumerate(probs) if float(p) >= min_prob]
        if not indices:
            # Always include top-1 candidate so prediction set is non-empty.
            indices = [int(np.argmax(probs))]
        indices.sort(key=lambda i: float(probs[i]), reverse=True)
        return [classes[i] for i in indices], round(q_hat, 4), source

    def evaluate_coverage(
        self,
        test_probs: np.ndarray,
        test_y: np.ndarray,
        test_groups: list[str],
        classes: list[str],
    ) -> dict:
        groups_arr = np.asarray(test_groups)
        per_group: dict[str, dict] = {}
        all_covered = []
        all_sizes = []
        for i in range(len(test_y)):
            pset, _, _ = self.predict_set(test_probs[i], classes, test_groups[i])
            covered = classes[int(test_y[i])] in pset
            all_covered.append(covered)
            all_sizes.append(len(pset))

        all_covered_arr = np.asarray(all_covered, dtype=float)
        all_sizes_arr = np.asarray(all_sizes, dtype=float)

        for g in sorted(set(test_groups)):
            mask = groups_arr == g
            per_group[g] = {
                "sample_count": int(mask.sum()),
                "empirical_coverage": round(float(all_covered_arr[mask].mean()), 4),
                "avg_set_size": round(float(all_sizes_arr[mask].mean()), 3),
                "q_hat_used": round(self.threshold_for(g)[0], 4),
                "q_hat_source": self.threshold_for(g)[1],
            }

        cov_vals = [v["empirical_coverage"] for v in per_group.values() if v["sample_count"] >= 10]
        return {
            "target_coverage": round(1.0 - self.alpha, 4),
            "alpha": self.alpha,
            "global_q_hat": round(self.global_q_hat, 4),
            "overall_coverage": round(float(all_covered_arr.mean()), 4),
            "overall_avg_set_size": round(float(all_sizes_arr.mean()), 3),
            "max_min_coverage_gap": round(float(max(cov_vals) - min(cov_vals)), 4) if len(cov_vals) >= 2 else None,
            "subgroups": per_group,
        }
