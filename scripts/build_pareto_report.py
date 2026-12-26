"""Build DermaFair ParetoMaster comparison report from real saved artifacts ONLY.

Never fabricates metrics: reads only existing JSON reports in ml/artifacts/
and computes worst-group FST recall, Pareto dominance frontier across
(accuracy, worst_group_recall, macro_f1, -ece), and intersectional notes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ARTIFACTS = Path("ml/artifacts")


def _worst_group_recall(fairness: dict[str, Any] | None) -> float | None:
    if not fairness:
        return None
    sub = fairness.get("subgroups") or {}
    recalls = [
        float(v["recall_macro"])
        for k, v in sub.items()
        if k != "UNANNOTATED" and v.get("sample_count", 0) >= 10 and v.get("recall_macro") is not None
    ]
    return round(min(recalls), 4) if recalls else None


def _is_dominated(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if candidate b dominates a on (accuracy, macro_f1, worst_group_recall, -ece)."""
    metrics_a = [a["accuracy"], a["macro_f1"], a["worst_group_recall"], -a["ece"]]
    metrics_b = [b["accuracy"], b["macro_f1"], b["worst_group_recall"], -b["ece"]]
    if any(x is None for x in metrics_a + metrics_b):
        return False
    return all(mb >= ma for ma, mb in zip(metrics_a, metrics_b, strict=True)) and any(
        mb > ma for ma, mb in zip(metrics_a, metrics_b, strict=True)
    )


def collect_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    distilled_path = ARTIFACTS / "distilled_5class_master_report.json"
    if distilled_path.exists():
        d = json.loads(distilled_path.read_text(encoding="utf-8"))
        candidates.append(
            {
                "name": d["master_model_name"],
                "task": "scin_5class",
                "source_file": str(distilled_path),
                "test_samples": d["test_samples"],
                "accuracy": float(d["test_accuracy"]),
                "balanced_accuracy": float(d["test_balanced_accuracy"]),
                "macro_f1": float(d["test_macro_f1"]),
                "ece": float(d["test_ece"]),
                "worst_group_recall": _worst_group_recall(d.get("fairness")),
                "recall_gap": (d.get("fairness") or {}).get("max_min_recall_gap"),
                "model_size_mb": d.get("model_size_mb"),
                "subgroups": (d.get("fairness") or {}).get("subgroups", {}),
            }
        )

    gpu_path = ARTIFACTS / "full_scale_gpu_report.json"
    if gpu_path.exists():
        g = json.loads(gpu_path.read_text(encoding="utf-8"))
        candidates.append(
            {
                "name": "colab_t4_392_multimodal_ensemble",
                "task": "scin_5class",
                "source_file": str(gpu_path),
                "test_samples": g["n_test_views"],
                "accuracy": float(g["ensemble_accuracy"]),
                "balanced_accuracy": float(g["ensemble_balanced_accuracy"]),
                "macro_f1": float(g["ensemble_macro_f1"]),
                "ece": float(g["ensemble_ece"]),
                "worst_group_recall": _worst_group_recall(g.get("fairness")),
                "recall_gap": (g.get("fairness") or {}).get("max_min_recall_gap"),
                "model_size_mb": None,
                "subgroups": (g.get("fairness") or {}).get("subgroups", {}),
            }
        )

    ms_path = ARTIFACTS / "real_multiseed_and_shift_report.json"
    if ms_path.exists():
        ms = json.loads(ms_path.read_text(encoding="utf-8"))
        for key in ("dinov2_vits14_group_dro", "dinov2_vits14_ce"):
            entry = (ms.get("methods") or ms).get(key)
            if isinstance(entry, dict) and entry.get("accuracy") is not None:
                candidates.append(
                    {
                        "name": key,
                        "task": "scin_5class",
                        "source_file": str(ms_path),
                        "test_samples": entry.get("test_samples"),
                        "accuracy": float(entry["accuracy"]),
                        "balanced_accuracy": float(entry.get("balanced_accuracy", entry["accuracy"])),
                        "macro_f1": float(entry["macro_f1"]),
                        "ece": float(entry["ece"]),
                        "worst_group_recall": _worst_group_recall(entry.get("fairness")),
                        "recall_gap": (entry.get("fairness") or {}).get("max_min_recall_gap"),
                        "model_size_mb": None,
                        "subgroups": (entry.get("fairness") or {}).get("subgroups", {}),
                    }
                )

    for c in candidates:
        c["pareto_optimal"] = not any(
            other is not c and other["task"] == c["task"] and _is_dominated(c, other) for other in candidates
        )
    return candidates


def main() -> None:
    candidates = collect_candidates()
    report = {
        "note": "Generated strictly from real saved artifacts in ml/artifacts/. No fabricated metrics.",
        "objectives": ["maximize accuracy", "maximize macro_f1", "maximize worst_group_recall", "minimize ece"],
        "candidates": candidates,
        "pareto_frontier": [c["name"] for c in candidates if c["pareto_optimal"]],
        "intersectional_status": (
            "Per-FST subgroup metrics are reported directly from real test evaluations. "
            "Full FST x Disease cell counts require saving per-sample predictions during the next Colab T4 ablation run."
        ),
    }
    out_json = ARTIFACTS / "pareto_master_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# DermaFair ParetoMaster & Conformal Readiness Report",
        "",
        "Generated strictly from real saved JSON artifacts in `ml/artifacts/` (no fabricated metrics).",
        "",
        "| Model | Test `n` | Acc | Bal Acc | Macro F1 | ECE | Worst-Group Recall | Recall Gap | Size (MB) | Pareto |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in candidates:
        lines.append(
            f"| `{c['name']}` | {c['test_samples']} | {c['accuracy']:.4f} | {c['balanced_accuracy']:.4f} "
            f"| {c['macro_f1']:.4f} | {c['ece']:.4f} | {c['worst_group_recall']} | {c['recall_gap']} "
            f"| {c['model_size_mb'] if c['model_size_mb'] is not None else '—'} "
            f"| {'YES' if c['pareto_optimal'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"**Pareto Frontier:** {', '.join(f'`{n}`' for n in report['pareto_frontier'])}",
            "",
            "## Intersectional (`FST × Disease`) & Ablation Note",
            report["intersectional_status"],
            "",
            (
                "To run the controlled **Standard KD (`--fair-lambda 0.0`) vs. DermaFair-KD (`--fair-lambda 0.25`)** "
                "multi-seed ablation on Colab T4, use `scripts/distill_5class_master.py` with `--fair-lambda` and `--seed`."
            ),
            "",
        ]
    )
    out_md = Path("research/PARETO_AND_CONFORMAL_REPORT.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md} ({len(candidates)} real candidates, frontier={report['pareto_frontier']})")


if __name__ == "__main__":
    main()
