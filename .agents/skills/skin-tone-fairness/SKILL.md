---
name: skin-tone-fairness
description: Fairness auditing and bias mitigation for skin-tone and demographic subgroups in dermatology and vision models.
---

# Skin-Tone Fairness

- Disaggregate all performance metrics (AUROC, F1, TPR, FPR, calibration) across skin-tone scales (e.g., Fitzpatrick I–VI, Monk Skin Tone Scale).
- Avoid using ITA (Individual Typology Angle) without lighting/white-balance calibration caveats.
- Evaluate worst-group performance and performance gaps (e.g., max-min TPR gap, demographic parity, equalized odds).
- Test whether fairness gates or post-processing thresholds mask underlying representation or calibration disparities.
