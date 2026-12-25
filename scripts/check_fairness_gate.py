"""Automated fairness-regression gate for CI/CD."""

import json
import sys
from pathlib import Path


def compute_ood_fairness_gap(far_fst_i_ii: float, far_fst_v_vi: float) -> float:
    """Delta_OOD = |FAR_{FST_I_II} - FAR_{FST_V_VI}|."""
    return round(abs(float(far_fst_i_ii) - float(far_fst_v_vi)), 4)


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
    ece = master.get("ece", 0.0)
    if gap is None or gap > 0.30:
        print(f"FAIL: max_min_recall_gap={gap} exceeds 0.30 threshold.")
        sys.exit(1)
    if ece is not None and ece > 0.25:
        print(f"FAIL: ece={ece} exceeds 0.25 calibration threshold.")
        sys.exit(1)

    for tone in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
        if tone not in subgroups or subgroups[tone].get("sample_count", 0) < 10:
            print(f"FAIL: Missing or underpowered required subgroup {tone} (n < 10).")
            sys.exit(1)

    ood_fairness = master.get("ood_fairness") or data.get("ood_fairness")
    if ood_fairness:
        delta_ood = ood_fairness.get("delta_ood")
        if delta_ood is None and "far_fst_i_ii" in ood_fairness and "far_fst_v_vi" in ood_fairness:
            delta_ood = compute_ood_fairness_gap(ood_fairness["far_fst_i_ii"], ood_fairness["far_fst_v_vi"])
        if delta_ood is not None and delta_ood > 0.15:
            print(f"FAIL: OOD Fairness Gap delta_ood={delta_ood} exceeds 0.15 threshold.")
            sys.exit(1)

    print(
        f"PASS: Fairness gate satisfied for {master.get('architecture')} "
        f"(max_min_recall_gap={gap}, FST_I_II={subgroups['FST_I_II']['sample_count']}, "
        f"FST_III_IV={subgroups['FST_III_IV']['sample_count']}, FST_V_VI={subgroups['FST_V_VI']['sample_count']})."
    )


if __name__ == "__main__":
    main()
