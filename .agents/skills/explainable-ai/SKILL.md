---
name: explainable-ai
description: Explainable AI (XAI) methods including Grad-CAM, SHAP, Integrated Gradients, and faithfulness/sanity checks.
---

# Explainable AI

- Pair visual attributions (Grad-CAM, Integrated Gradients) with quantitative faithfulness checks (e.g., deletion/insertion curves, randomization sanity checks).
- For tabular/metadata features, use SHAP or permutation importance with confidence intervals.
- Never present saliency maps as causal proof; verify whether attributions focus on lesions/anatomy vs. artifacts (rulers, ink, background).
