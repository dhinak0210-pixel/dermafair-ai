"""Mondrian per-FST group-conditional p95 quantile calibration for fair unknown-disease abstention."""

import json
from pathlib import Path

import numpy as np


class MondrianCalibrator:
    """Computes per-FST quantile thresholds on id_val with global fallback when group n < min_group_n."""

    def __init__(self, quantile: float = 0.95, min_group_n: int = 30):
        self.quantile = quantile
        self.min_group_n = min_group_n
        self.global_threshold: float = 0.0
        self.group_thresholds: dict[str, float] = {}
        self.group_counts: dict[str, int] = {}

    def fit(self, scores: np.ndarray, fst_groups: list[str]) -> "MondrianCalibrator":
        scores_arr = np.asarray(scores, dtype=np.float64)
        self.global_threshold = round(float(np.quantile(scores_arr, self.quantile)), 4)
        self.group_thresholds = {}
        self.group_counts = {}

        groups_arr = np.asarray(fst_groups)
        for g in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
            mask = groups_arr == g
            cnt = int(np.sum(mask))
            self.group_counts[g] = cnt
            if cnt >= self.min_group_n:
                self.group_thresholds[g] = round(float(np.quantile(scores_arr[mask], self.quantile)), 4)
            else:
                self.group_thresholds[g] = self.global_threshold
        return self

    def threshold_for(self, fst_group: str | None) -> tuple[float, str]:
        if fst_group in self.group_thresholds and self.group_counts.get(fst_group, 0) >= self.min_group_n:
            return self.group_thresholds[fst_group], fst_group
        return self.global_threshold, "GLOBAL_FALLBACK"

    def predict_ood(self, score: float, fst_group: str | None = None) -> dict:
        thresh, used_group = self.threshold_for(fst_group)
        is_unknown = float(score) > thresh
        return {
            "is_unknown": is_unknown,
            "mars_score": round(float(score), 4),
            "threshold_used": thresh,
            "threshold_group": used_group,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "quantile": self.quantile,
                    "min_group_n": self.min_group_n,
                    "global_threshold": self.global_threshold,
                    "group_thresholds": self.group_thresholds,
                    "group_counts": self.group_counts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "MondrianCalibrator":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cal = cls(quantile=d["quantile"], min_group_n=d["min_group_n"])
        cal.global_threshold = d["global_threshold"]
        cal.group_thresholds = d["group_thresholds"]
        cal.group_counts = d["group_counts"]
        return cal
