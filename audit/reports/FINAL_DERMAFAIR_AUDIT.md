# DermaFair AI — Independent Multi-Agent Audit Report

## 1. Executive Summary
- **Audit Date:** December 25, 2026
- **Audit Branch:** `audit/dermafair-research-validation` (branched from `main` at `6680fbb`, not pushed to `main`)
- **Live URLs Audited:**
  - Canonical Frontend: https://dermafair-ai.vercel.app (**LIVE, 200 OK**, 0 console errors)
  - Preview Alias: https://dermafair-ai-dhinak0210-pixels-projects.vercel.app (**BLOCKED by Vercel SSO**)
  - Backend API & Swagger: https://dermafair-ai-api.onrender.com/docs (**LIVE, 200 OK**)
- **Overall Functional Status:** Core v1 + v2 API & 5-tab UI are functional (`22/22` pytest passed, `ruff` & `bandit` clean, `vite build` clean).
- **Scientific Integrity Status:** All reported v1 and Colab T4 `392×392` metrics trace verbatim to JSON artifacts with zero fabricated claims; v2 foundation-model (`google/derm-foundation` + `DermLIP`) open-set experiments are code-complete but not yet executed.
- **Research Readiness Classification:** **Suitable for exploratory technical report / promising workshop-paper direction** (`3.25 / 5.0` heuristic score); requires executing `eval_v2_open_set.py` and external DDI/MST validation before full peer-reviewed submission.

## 2. Defect Summary & Safe Fixes Applied
| Severity | Before Fixes | Fixed on Audit Branch | Remaining |
|---|---:|---:|---:|
| P0 (Critical) | 0 | 0 | 0 |
| P1 (Major) | 2 | 2 | 0 |
| P2 (Important) | 4 | 2 | 2 (`npm audit` dev `vite`, blocked HF gated `derm-foundation` execution) |
| P3 (Minor) | 1 | 1 | 0 |

## 3. Original Model & Dataset Verification
- **Total `.pt` Artifacts Inventoried:** `29` checkpoints in `audit/model-audit/model_inventory.csv` with verified SHA-256 checksums (`models/master_model/model_weights.pt`: `e95e6a4f744df2edb6b820df61c5dadd0d4175a17ddd2bc1707f8f4fa58774e6`).
- **Deployed Master Model:** `dermafair_master_114_v1` (single `densenet121`, `117` SCIN classes, `n=593` held-out test: Top-1 `13.83%`, Top-5 `46.88%`, Balanced Acc `0.0471`, Macro F1 `0.0426`, ECE `0.0632`, `max_min_recall_gap=0.0662`).
- **Datasets Verified:** `5,554` deduped real images across 6 public datasets (`SCIN 2,954`, `ISIC 600`, `HAM10000 500`, `BCN20000 500`, `MILK10k 500`, `PAD-UFES-20 500`). Fixed `25`-patient train/test overlap in `pad_ufes_20_split_manifest.csv` and removed `"[]"` label from `splits_v2.json`.

## 4. Final Verdict (10 Questions)
1. **Is the website functional?** Yes on `https://dermafair-ai.vercel.app` (200 OK, 0 console errors, 0 failed API calls).
2. **Which features actually work?** 5-tab dashboard, Recharts fairness comparison, live `/api/v1/predict` with OOD/quality abstention, OpenCV visual triage, NIH/PubMed medical lookup cache, opt-in EXIF-stripped review queue, and `/metrics`.
3. **Which features are demonstrations / unexecuted?** `hf_space_inference/` deployment and `v2` `google/derm-foundation` + `DermLIP` open-set inference await HF gated access + Colab T4 execution.
4. **Are the models genuinely trained?** Yes (`29` real `.pt` checkpoints verified by SHA-256 and training/eval logs).
5. **Is displayed info about actual models?** Yes; `/overview`, `/master-model`, and `/fairness` match `evaluation_summary.json` and `model_config.json` verbatim.
6. **Are there fake or unsupported metrics?** No.
7. **Is fairness evaluation scientifically valid?** Valid for descriptive 3-bin FST subgroup auditing on SCIN, with `FST_V_VI` (`n=32–52`) explicitly flagged as underpowered.
8. **Does a defensible research gap exist?** Yes: automated fairness-regression CI gating (catching silent `DINOv2` recall-gap regressions `0.4833`) + Group DRO mitigation + fair Mondrian OOD abstention.
9. **Is the project suitable for a research paper today?** Exploratory technical report / workshop paper yes; full journal/conference paper requires executing `eval_v2_open_set.py` and external DDI/MST validation.
10. **What must be completed before submission?** Execute `extract_embeddings_v2.py` + `eval_v2_open_set.py` on Colab T4, test Group DRO × MaRS OOD interaction, and acquire DDI / continuous skin-tone (MST/ITA) validation.
