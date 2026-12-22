# Research Methodology

- **Split Strategy:** Patient-level deterministic split (`70%` train / `15%` val / `15%` test, seed `42`) preventing patient leakage across splits.
- **Evaluation Metrics:** Accuracy, Balanced Accuracy, Macro F1, Weighted F1, ROC-AUC (OvR), Expected Calibration Error (ECE), per-class Precision/Recall/F1, Confusion Matrix, and 95% Wilson CIs per skin-tone subgroup.
- **Model Selection:** Master Model selected strictly on validation Macro F1 (tie-broken by smallest checkpoint size), never on the test set.
- **Explainability & Reliability:** Grad-CAM overlay on each architecture's `target_layer`, normalized entropy uncertainty, and confidence-based abstention.
- **Medical Ethics:** Strictly academic research & education. No skin-tone labels are inferred from image pixels.
