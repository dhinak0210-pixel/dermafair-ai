# Fairness Audit

- **Implementation:** `ml/fairness/metrics.py` (`compute_subgroup_fairness`, `wilson_ci`, `expected_calibration_error`).
- **Metrics Computed:** Per-subgroup sample count, accuracy, 95% Wilson CI, macro precision, macro recall, macro F1, ECE, and max-min recall gap.
- **No Skin-Tone Inference:** Subgroup labels are read strictly from dataset metadata (`skin_tone`), never inferred from pixels.
- **Observed Demo Results (`mobilenet_v3_small` on `demo_synthetic_v1`):**
  - `FST_I_II` (n=8): Accuracy `0.0`, ECE `0.3977`
  - `FST_III_IV` (n=10): Accuracy `0.0`, ECE `0.3977`
  - `FST_V_VI` (n=12): Accuracy `1.0`
  - Max-Min Recall Gap: `1.0`
- **Limitations:** Synthetic dataset only; real subgroup disparities must be evaluated on licensed dermatology datasets with verified Fitzpatrick/Monk annotations.
