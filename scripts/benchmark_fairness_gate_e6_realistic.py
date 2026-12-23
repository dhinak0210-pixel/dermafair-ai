"""E6 Realistic Gate Benchmark: Evaluate scripts/check_fairness_gate.py on real multiseed checkpoints
+ finite-sample binomial/noisy borderline evaluations across subgroup sizes n in {20, 50, 100, 200, 500}
to measure realistic Precision, Recall, F1, and False-Alarm Rate (FPR) vs. sample size n.
"""

import json
from pathlib import Path

import numpy as np

from scripts.benchmark_fairness_gate_e6 import evaluate_gate


def main() -> None:
    ms_report = json.loads(Path("ml/artifacts/real_multiseed_and_shift_report.json").read_text(encoding="utf-8"))
    real_evals = []
    for cfg_name, cfg_val in ms_report.get("scin_top5_multiseed_mitigations", {}).items():
        if not isinstance(cfg_val, dict) or "seeds" not in cfg_val:
            continue
        for r in cfg_val["seeds"]:
            entry = {"ece": r["ece_raw"], "fairness": r["fairness"]}
            passed, reasons = evaluate_gate(entry, max_gap=0.30, max_ece=0.25, min_subgroup_n=10)
            real_evals.append({"config": f"{cfg_name}_s{r['seed']}", "passed": passed, "reasons": reasons})

    # Finite-sample noisy simulation across n in {20, 50, 100, 200, 500}
    rng = np.random.default_rng(42)
    fpr_by_n = {}
    all_tp = all_fp = all_tn = all_fn = 0

    for n in (20, 50, 100, 200, 500):
        n_fp = n_tn = n_tp = n_fn = 0
        for _ in range(100):
            # 50 borderline clean (true gap ~ 0.24 < 0.30, true ECE ~ 0.19 < 0.25)
            # 50 borderline regressed (true gap ~ 0.36 > 0.30 or true ECE ~ 0.30 > 0.25)
            for is_regressed in (False, True):
                true_r_min = 0.45
                true_r_max = 0.81 if is_regressed else 0.69
                obs_r_min = rng.binomial(n, true_r_min) / n
                obs_r_max = rng.binomial(n, true_r_max) / n
                obs_gap = max(0.0, obs_r_max - obs_r_min)
                obs_ece = float(np.clip(rng.normal(0.28 if is_regressed else 0.20, 0.25 / np.sqrt(n)), 0.0, 1.0))

                entry = {
                    "ece": round(obs_ece, 4),
                    "fairness": {
                        "max_min_recall_gap": round(obs_gap, 4),
                        "subgroups": {
                            "FST_I_II": {"sample_count": n},
                            "FST_III_IV": {"sample_count": n},
                            "FST_V_VI": {"sample_count": n},
                        },
                    },
                }
                passed, _ = evaluate_gate(entry, max_gap=0.30, max_ece=0.25, min_subgroup_n=10)
                pred_fail = not passed
                if pred_fail and is_regressed:
                    n_tp += 1
                elif pred_fail and not is_regressed:
                    n_fp += 1
                elif not pred_fail and not is_regressed:
                    n_tn += 1
                else:
                    n_fn += 1
        all_tp += n_tp
        all_fp += n_fp
        all_tn += n_tn
        all_fn += n_fn
        fpr_by_n[str(n)] = {
            "false_alarm_rate_fpr": round(n_fp / max(n_fp + n_tn, 1), 4),
            "recall_tpr": round(n_tp / max(n_tp + n_fn, 1), 4),
            "precision": round(n_tp / max(n_tp + n_fp, 1), 4),
        }

    prec = all_tp / max(all_tp + all_fp, 1)
    rec = all_tp / max(all_tp + all_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    out = {
        "real_multiseed_checkpoints_evaluated": len(real_evals),
        "real_checkpoint_results": real_evals,
        "borderline_noisy_gate_overall": {
            "total_trials": all_tp + all_fp + all_tn + all_fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "fpr": round(all_fp / max(all_fp + all_tn, 1), 4),
            "fnr": round(all_fn / max(all_fn + all_tp, 1), 4),
        },
        "false_alarm_rate_vs_sample_size_n": fpr_by_n,
    }
    Path("ml/artifacts/e6_realistic_gate_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["borderline_noisy_gate_overall"], indent=2))
    print(json.dumps(out["false_alarm_rate_vs_sample_size_n"], indent=2))


if __name__ == "__main__":
    main()
