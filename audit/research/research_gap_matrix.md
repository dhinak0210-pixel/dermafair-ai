# Research Gap Matrix & Readiness Assessment — DermaFair AI

**Audit Cutoff Date:** December 25, 2026

## 1. Literature vs. DermaFair AI Actual Implemented State

| Research Dimension | State of the Art (Literature) | DermaFair AI Actual State (Verified in Repo) | Gap Severity | Concrete Next Action |
|---|---|---|---|---|
| **1. Skin-Tone Fairness Benchmarks** | DDI (Daneshjou 2022), Fitzpatrick17k (Groh 2021), SCIN (Ward 2024), PAD-UFES-20 (Pacheco 2020), HAM10000/BCN20000 | **Executed:** 5,554 deduped images across 6 datasets (SCIN, ISIC, HAM10000, BCN20000, MILK10k, PAD-UFES-20). **Missing:** DDI (institutional access) & Fitzpatrick17k (HTTP 404). | **Medium** | Acquire DDI via Stanford AIMI DUA or clean mirror of Fitzpatrick17k to validate dark-skin (`FST V-VI`) generalization externally. |
| **2. Skin-Tone Taxonomy & Confounders** | 10-point Monk Skin Tone (Schumann 2023), ITA/color contrast (Chiu 2024 DDI-CoCo), granularity critique (Shah 2025) | Uses coarse 3-bin FST (`FST_I_II`, `FST_III_IV`, `FST_V_VI`). `FST_V_VI` is underpowered (`n=32–58` in SCIN splits). No ITA or color-contrast audit. | **High** | Add MST/ITA continuous skin-tone estimation & DDI-CoCo-style lesion-to-skin contrast stratified auditing. |
| **3. Dermatology Foundation Backbones** | PanDerm (*Nat Med* 2025), DermLIP (2025), BiomedCLIP (*NEJM AI* 2025), HAI-DEF Derm Foundation (2024), MedSigLIP (2025) | **v1 Executed:** 10 CNNs + `ConvNeXt` + `DINOv2` (52.56% SCIN Top-5). **v2 Coded Only:** `extract_embeddings_v2.py` (Derm Foundation + DermLIP) not yet executed. | **High** | Accept HF `google/derm-foundation` terms, run Colab T4 extraction + `eval_v2_open_set.py`, and benchmark against `MedSigLIP` / `PanDerm`. |
| **4. Open-Set & Long-Tail OOD Detection** | Roy et al. (*MedIA* 2022) near/far-OOD; MaRS (*MICCAI* 2026) residual Mahalanobis | **v1 Executed:** Logit energy + flat-texture gate; `CIFAR-100` far-OOD AUROC `0.74` (`ConvNeXt`). **v2 Coded Only:** Stage 1 DermLIP gate + Stage 2 MaRS (`ml/ood/mars_detector.py`) + FAISS 1/5-shot not yet executed. | **High** | Execute `eval_v2_open_set.py` to obtain real near-OOD (held-out SCIN classes) and far-OOD (CIFAR-100) MaRS AUROC/FPR95 & FAISS recall. |
| **5. Group Robustness & Fair Calibration** | Group DRO (Sagawa 2020), Fair Conformal / Mondrian Calibration (Lu 2022) | **v1 Executed:** Group DRO on `DINOv2` (`0.4833 -> 0.1707` gap) + Temp Scaling (`ECE -22%`). **v2 Coded Only:** `MondrianCalibrator` + `Delta_OOD <= 0.15` gate unexecuted; Group DRO + OOD interaction untested. | **Medium-High** | Run ablations measuring whether Group DRO alters MaRS/energy OOD separability across `FST_I_II` vs `FST_V_VI`, and validate `MondrianCalibrator` coverage. |
| **6. Concept-Level Explainability** | SkinCon (Daneshjou 2022) 48 clinical concepts; Grad-CAM faithfulness checks | Grad-CAM (`ml/explainability/gradcam.py`) implemented (disabled on 512MB Render prod). No concept bottleneck or pointing-game/sanity checks. | **Medium** | Add Grad-CAM randomization sanity checks & SkinCon-style concept probing on `DINOv2`/`Derm Foundation` embeddings. |
| **7. Reproducibility & Literature Grounding** | Pre-registered splits, multi-seed CIs, populated research DB | Multi-seed CIs (`42/101/202`), McNemar/Fisher tests, MLflow, SHA-256 manifests exist. `audit/research/` populated during this audit. | **Low-Medium** | Populate `research_references` DB table; update `RESEARCH_PAPER_DRAFT.md` once v2 metrics are executed. |

## 2. Research Readiness Assessment (0–5 Heuristic Rubric)

| Criterion | Score (0–5) | Justification |
|---|---:|---|
| **Dataset Curation & Leakage Control** | **4.0 / 5.0** | 5,554 SHA-256-deduplicated real images across 6 public datasets; PAD-UFES-20 patient-level overlap fixed in this audit. |
| **Baseline & Mitigation Rigor (v1)** | **4.5 / 5.0** | True 3-seed independent training, 10-CNN + ViT/ConvNeXt benchmarks, McNemar/Fisher tests, Group DRO, Temperature Scaling, CI fairness gate benchmark. |
| **Foundation Model & OOD Execution (v2)** | **2.0 / 5.0** | v2 architecture (Derm Foundation, DermLIP, MaRS, Mondrian, FAISS) is cleanly coded and unit-tested, but **0% of v2 experimental runs have been executed** (no `v2_open_set_report.json`). |
| **Clinical & Skin-Tone Validity** | **2.5 / 5.0** | Uses real dermatologist-labeled SCIN data, but relies on coarse 3-bin FST without MST/ITA/color-contrast auditing or external DDI validation. |
| **Overall Research Readiness** | **3.25 / 5.0** | **Promising workshop-paper / exploratory technical report today; promising full-paper direction after executing v2 Colab T4 benchmarks (`eval_v2_open_set.py`), testing Group DRO × OOD interaction, and adding DDI/MST validation.** |
