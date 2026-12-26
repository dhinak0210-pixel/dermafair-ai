"""Generate a Markdown health, fairness & drift digest from local artifacts (and optional live URL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_digest(artifacts_dir: Path = Path("ml/artifacts"), model_cfg_path: Path = Path("models/master_model/model_config.json")) -> str:
    lines = ["# DermaFair AI — Weekly Health, Fairness & Drift Digest", ""]

    if model_cfg_path.exists():
        cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
        lines.extend([
            "## Active Master Model",
            f"- **Name:** `{cfg.get('master_model_name')}`",
            f"- **Architecture:** `{cfg.get('selected_architecture')}` ({cfg.get('num_classes')} classes)",
            f"- **Test Accuracy:** `{cfg.get('test_accuracy')}` | **Macro F1:** `{cfg.get('test_macro_f1')}` | **ECE:** `{cfg.get('test_ece')}`",
            f"- **Max-Min Recall Gap:** `{cfg.get('fairness', {}).get('max_min_recall_gap')}`",
            f"- **SHA-256:** `{str(cfg.get('sha256', ''))[:16]}...`",
            "",
        ])
    else:
        lines.extend(["## Active Master Model", "- `model_config.json` not found.", ""])

    lines.append("## Registered Experiment Artifacts")
    for fname in ("track_ac_scin_multimodal_report.json", "track_b_dermoscopy_7class_report.json"):
        p = artifacts_dir / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            lines.append(
                f"- **{d.get('track', fname)}**: Top-1 `{d.get('top1_accuracy')}`, "
                f"Top-2 `{d.get('top2_accuracy')}`, Top-3 `{d.get('top3_accuracy')}`, ECE `{d.get('ece')}`"
            )
    lines.append("")

    # Low-sample fairness warning check
    if model_cfg_path.exists():
        cfg = json.loads(model_cfg_path.read_text(encoding="utf-8"))
        subgroups = cfg.get("fairness", {}).get("subgroups", {})
        low_n = [f"`{k}` (n={v.get('sample_count')})" for k, v in subgroups.items() if v.get("sample_count", 0) < 30]
        if low_n:
            lines.extend([
                "## Fairness Power Warning",
                f"- Underpowered subgroups (`n < 30`): {', '.join(low_n)}. Wide confidence intervals apply.",
                "",
            ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="", help="Optional output Markdown path")
    args = parser.parse_args()
    md = build_digest()
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
