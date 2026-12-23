"""Automated fairness-regression gate for CI/CD."""

import json
import sys
from pathlib import Path


def main() -> None:
    summary_path = Path("ml/artifacts/evaluation_summary.json")
    if not summary_path.exists():
        print("FAIL: ml/artifacts/evaluation_summary.json not found.")
        sys.exit(1)

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not models:
        print("FAIL: No evaluated models in evaluation_summary.json.")
        sys.exit(1)

    master = models[0]
    fairness = master.get("fairness", {})
    subgroups = fairness.get("subgroups", {})
    gap = fairness.get("max_min_recall_gap")
    if gap is None or gap > 0.30:
        print(f"FAIL: max_min_recall_gap={gap} exceeds 0.30 threshold.")
        sys.exit(1)

    for tone in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
        if tone not in subgroups or subgroups[tone].get("sample_count", 0) <= 0:
            print(f"FAIL: Missing or empty required subgroup {tone}.")
            sys.exit(1)

    print(
        f"PASS: Fairness gate satisfied for {master.get('architecture')} "
        f"(max_min_recall_gap={gap}, FST_I_II={subgroups['FST_I_II']['sample_count']}, "
        f"FST_III_IV={subgroups['FST_III_IV']['sample_count']}, FST_V_VI={subgroups['FST_V_VI']['sample_count']})."
    )


if __name__ == "__main__":
    main()
