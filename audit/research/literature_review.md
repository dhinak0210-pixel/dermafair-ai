# Literature Review: Skin-Tone Fairness, Dermatology Foundation Models, and Fair OOD Calibration (2018–2026)

**Audit Cutoff Date:** December 25, 2026  
**Corpus:** 24 verifiable peer-reviewed & arXiv works (`audit/research/literature_matrix.csv`)

## 1. Dermatology AI Skin-Tone Fairness & Dataset Diversity
Clinical dermatology AI has historically suffered from geographic and skin-tone sampling bias (Adamson & Smith, *JAMA Dermatology*, 2018; Wen et al., *The Lancet Digital Health*, 2022, finding only 2.1% of 106,950 public skin images report FST). Curated fairness datasets include **Fitzpatrick17k** (Groh et al., *CVPRW*, 2021), **DDI** (Daneshjou et al., *Science Advances*, 2022), **SkinCon** (Daneshjou et al., *NeurIPS*, 2022), **PAD-UFES-20** (Pacheco et al., *Data in Brief*, 2020), and **SCIN** (Ward et al., *JAMA Network Open*, 2024), alongside dermoscopic **HAM10000** (Tschandl et al., 2018) and **BCN20000** (Combalia et al., 2024). Recent work critiques coarse 3-bin FST labels and advocates finer **Monk Skin Tone (MST)** scales (Schumann et al., *NeurIPS*, 2023) and lesion-to-skin color-contrast auditing (Chiu et al., 2024; Shah et al., 2025).

## 2. Dermatology Foundation Models
Self-supervised and vision-language models (**DINOv2**, Oquab et al., *TMLR*, 2024; **BiomedCLIP**, Zhang et al., *NEJM AI*, 2025; **PanDerm**, Yan et al., *Nature Medicine*, 2025; **Derm1M/DermLIP**, Yan et al., 2025; **HAI-DEF Derm Foundation**, Google Health, 2024; **MedGemma/MedSigLIP**, Sellergren et al., 2025) set the current state of the art for dermatology transfer and open-set retrieval.

## 3. OOD Detection, Group Robustness & Fair/Mondrian Calibration
Post-hoc OOD detectors such as **Energy** (Liu et al., *NeurIPS*, 2020), **Mahalanobis distance** (Lee et al., *NeurIPS*, 2018), dermatology long-tail OOD (Roy et al., *MedIA*, 2022), and **MaRS** residual Mahalanobis scoring (Di Salvo et al., *MICCAI*, 2026, `arXiv:2606.22649`) address unseen-class abstention, while **Group DRO** (Sagawa et al., *ICLR*, 2020) and **Fair Conformal / Mondrian predictors** (Lu et al., *AAAI*, 2022) target worst-group robustness and equalized subgroup coverage.
