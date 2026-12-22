---
name: medical-ai-research
description: Guidelines for medical AI research, clinical dataset curation, evaluation metrics (AUROC, AUPRC, sensitivity/specificity), and regulatory/ethical considerations.
---

# Medical AI Research

- Always validate data splits at the **patient level** (never leak samples from the same patient across train/val/test).
- Report clinically relevant metrics alongside accuracy: AUROC, AUPRC, sensitivity, specificity, and calibration (ECE/Brier score).
- Document dataset demographics, inclusion/exclusion criteria, and potential confounders.
- Flag any class imbalance or label noise (e.g., automated NLP-extracted labels vs. biopsy-confirmed ground truth).
