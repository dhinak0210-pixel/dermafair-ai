# DermaFair AI: Multimodal Skin Disease Classification, Open-Set Uncertainty, and Skin-Tone Fairness Auditing

> **Academic Research & Educational Disclaimer:** DermaFair AI is strictly an academic research and educational platform. It is not clinically validated and must not be used for medical diagnosis, treatment, or clinical decision-making.

## Abstract
We present **DermaFair AI**, an open-source, zero-cost, reproducible research platform for skin disease classification, skin-tone subgroup fairness auditing, explainability (Grad-CAM), and energy-based out-of-distribution (OOD) abstention. Across real public datasets—**ISIC Archive (`n=600`)** and **Google SCIN (`n=762` for 10-model fairness; `n=2,961` across `117` skin conditions for open-set classification)**—we benchmark ten lightweight CNN architectures (`MobileNetV3-Small/Large`, `EfficientNet-B0/B1`, `ResNet-18/34`, `ShuffleNetV2`, `SqueezeNet 1.1`, `DenseNet-121`, and `GhostNet-Lite`) on Tesla T4 GPU and CPU runtimes. Our experiments demonstrate strong binary dermoscopic transfer learning (`83.33%` test accuracy, `0.8391` ROC-AUC with `mobilenet_v3_small`; `81.11%` accuracy, `0.8423` ROC-AUC with `densenet121`), uncover substantial skin-tone performance disparities on SCIN (`max_min_recall_gap = 0.3990` for `mobilenet_v3_large`, with `FST_V_VI` accuracy dropping to `9.09%` at `n=11`), and show open-set scaling to `117` dermatological conditions (`13.83%` top-1 and `46.88%` top-5 held-out accuracy at `n=593`, ~16× above the `0.85%` random baseline, with calibrated p95 OOD energy threshold `-1.9347`).

## 1. Research Questions
- **RQ1:** How do ten lightweight CNN architectures compare under identical patient/case-level splits on real dermoscopic (ISIC) vs. crowdsourced consumer phone (SCIN) images?
- **RQ2:** What skin-tone subgroup accuracy, F1, and calibration (ECE) disparities emerge across Fitzpatrick skin types (`FST_I_II`, `FST_III_IV`, `FST_V_VI`) when evaluated strictly on dermatologist-annotated metadata?
- **RQ3:** How effectively does energy-based OOD scoring + image quality gating (blur/contrast) prevent confident misclassifications on flat/unknown inputs?

## 2. Datasets & Leakage Prevention
- **ISIC Archive (`isic_public_v2`, CC-0/CC-BY-NC):** `600` dermoscopic thumbnails (`420 train / 90 val / 90 test`, lesion-level split, 2 classes: `Benign`, `Malignant`).
- **Google SCIN — 5-Class Balanced FST Benchmark:** `762` consumer phone photos (`533 train / 114 val / 115 test`, `case_id`-level split; `Eczema`, `Folliculitis`, `Insect Bite`, `Tinea`, `Urticaria`; `FST_I_II=369`, `FST_III_IV=335`, `FST_V_VI=58`).
- **Google SCIN — 117-Class Open-Set Benchmark:** `2,961` readable images across `117` dermatologist-labeled skin conditions (`min_samples >= 2`).
- **Additional Verified ISIC Collections (Lesion-Independent Manifests with SHA-256 Deduplication):** `HAM10000` (`500` verified images, `495` lesions, `data/ham10000_split_manifest.csv`), `BCN20000` (`500` verified images, `473` lesions, `data/bcn20000_split_manifest.csv`), `MILK10k` (`500` verified images, `489` lesions, `data/milk10k_split_manifest.csv`), and `PAD-UFES-20` (`500` verified images, `457` lesions, `data/pad_ufes_20_split_manifest.csv`), alongside SHA-256-deduped `SCIN` (`2,954` images, `7` duplicates removed) and `ISIC` (`600` images) — totaling **5,554 verified, deduplicated real images across 6 public datasets**.
- **Remaining External Datasets (`data/dataset_registry.csv`):** `Fitzpatrick17k` (upstream `dermaamin.com` links returned HTTP 404) and `DDI` (requires Stanford AIMI institutional access).

## 3. Experimental Results (Actual Observed Runs)

### 3.1 ISIC Archive 600-Image Transfer Learning (Tesla T4 GPU, `224x224`, 10 epochs)
| Architecture | Test Accuracy | Balanced Acc | Macro F1 | ROC-AUC | ECE | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| `mobilenet_v3_small` | **83.33%** | **80.24%** | **78.97%** | 0.8391 | 0.0928 | 21.05s |
| `densenet121` | 81.11% | 74.46% | 74.81% | **0.8423** | **0.0648** | 42.65s |
| `resnet18` | 78.89% | 75.83% | 74.01% | 0.8066 | 0.1077 | **15.26s** |

### 3.2 Google SCIN 10-Model & Fairness Benchmark (`762` Images, Tesla T4 GPU, `224x224`, 8 epochs)
| Architecture | Val F1 | Test Acc | Test Macro F1 | ROC-AUC | ECE | Max-Min Recall Gap |
|---|---:|---:|---:|---:|---:|---:|
| `mobilenet_v3_large` | **0.3846** | 34.78% | 34.01% | 0.6651 | 0.2415 | 0.3990 |
| `densenet121` | 0.3117 | **37.39%** | **36.63%** | 0.6795 | 0.2343 | 0.2760 |
| `efficientnet_b1` | 0.3699 | 33.91% | 33.11% | **0.6865** | 0.1284 | 0.1007 |
| `efficientnet_b0` | 0.3162 | 33.91% | 32.43% | 0.6734 | 0.1486 | 0.3587 |
| `resnet18` | 0.3131 | 33.04% | 31.94% | 0.6707 | 0.2800 | **0.0180** |
| `resnet34` | 0.3015 | 27.83% | 27.38% | 0.6380 | 0.4000 | 0.0187 |
| `mobilenet_v3_small` | 0.2972 | 30.43% | 26.97% | 0.6272 | 0.1434 | 0.0734 |
| `shufflenet_v2_x1_0` | 0.3506 | 25.22% | 23.52% | 0.6545 | **0.0380** | 0.1620 |
| `squeezenet1_1` | 0.2519 | 22.61% | 18.65% | 0.5702 | 0.0443 | 0.1048 |
| `ghostnet_lite` | 0.2596 | 19.13% | 17.99% | 0.4975 | 0.0900 | 0.1905 |

### 3.3 Google SCIN 117-Class Open-Set Evaluation (`dermafair_master_114_v1`, `densenet121`, `224x224`)
- Evaluated on the reproducible 20% held-out test split (`n=593` images in `data/scin_split_manifest.csv`, `is_synthetic=false`):
  - **Top-1 Accuracy:** `13.83%` (`0.1383`, vs. `0.85%` random baseline across 117 classes)
  - **Top-5 Accuracy:** `46.88%` (`0.4688`)
  - **Balanced Accuracy:** `0.0471` | **Macro F1:** `0.0426` | **ECE:** `0.0632`
  - **Calibrated OOD Energy Threshold (p95):** `-1.9347` (paired with flat-image/contrast quality gating `flat_ratio >= 0.92`)
  - **Subgroup Fairness (3-FST):** `FST_I_II` (`n=277`, acc `0.1372`, CI `[0.1016, 0.1827]`, ECE `0.0653`), `FST_III_IV` (`n=250`, acc `0.1400`, CI `[0.1024, 0.1885]`, ECE `0.0621`), `FST_V_VI` (`n=52`, acc `0.1154`, CI `[0.0540, 0.2297]`, ECE `0.0993`), `UNANNOTATED` (`n=14`, acc `0.2143`, CI `[0.0757, 0.4759]`); `max_min_recall_gap = 0.0662`.

### 3.4 Calibration Mitigation, Multi-Seed Bootstrap, Shift, & Fairness-Gate Benchmark (E2–E6)
- **Temperature Scaling (`ml/artifacts/e2_e3_stats_and_calibration.json`):** Fitting `T = 1.048` on the calibration fold reduced held-out ECE from `0.0581` to `0.0453` (`-22.0%` relative reduction, McNemar `p = 1.0`).
- **3-Seed Bootstrap 95% CIs (`n=591` deduped SCIN test):** Accuracy `[0.1074, 0.1675]`, Macro F1 `[0.0262, 0.0597]`, Balanced Accuracy `[0.0322, 0.0718]`; Fisher exact test `FST_I_II` (`38/277`) vs. `FST_V_VI` (`6/52`) yielded `odds_ratio = 1.219`, `p = 0.8255`.
- **Cross-Dataset Zero-Shot Shift & FST Risk–Coverage (`ml/artifacts/e4_e5_shift_and_ood_report.json`):** Across `100` samples each from `HAM10000`, `BCN20000`, and `MILK10k`, SCIN-trained `densenet121` showed mean confidence `0.2681`, `0.2631`, and `0.2337` (abstain rates `0.01`, `0.03`, `0.03` at SCIN p95 energy). On SCIN, `FST_I_II`, `FST_III_IV`, and `FST_V_VI` exhibited OOD abstain rates of `3.97%`, `6.05%`, and `5.77%` while selective coverage (`1.0 -> 0.4`) reduced risk monotonically (`0.8628 -> 0.8091`, `0.8629 -> 0.8081`, and `0.8846 -> 0.7500`).
- **Fairness-Regression CI Gate Benchmark (`ml/artifacts/e6_fairness_gate_benchmark.json` & `ml/artifacts/e6_realistic_gate_benchmark.json`):** Across `12` real multi-seed SCIN checkpoints, `scripts/check_fairness_gate.py` caught `6/6` silent fairness regressions (`dinov2_vits14_ce` / `dinov2_vits14_focal`, `max_min_recall_gap = 0.4691–0.4963`) while passing `densenet121_ce` and `dinov2_vits14_group_dro`. Under `1,000` borderline finite-sample noisy trials, it achieved `Precision = 0.8359`, `Recall = 0.9680`, `F1 = 0.8971`, with False-Alarm Rate (FPR) scaling from `0.38` (`n=20`) and `0.30` (`n=50`) down to `0.16` (`n=100`), `0.10` (`n=200`), and `0.01` (`n=500`).

### 3.5 True 3-Seed Independent Training, Stronger Backbones (`ConvNeXt-Tiny`, `DINOv2-ViT-S/14`), Harmonized Shift & `CIFAR-100` OOD (`ml/artifacts/real_multiseed_and_shift_report.json`)
- **Harmonized `Benign` vs. `Malignant` Zero-Shot Shift (`HAM10000` train → `BCN20000` & `MILK10k`, 3 seeds `42/101/202`) & `CIFAR-100` (`n=500`) Non-Skin OOD:**
  - `dinov2_vits14`: HAM10000 `0.8507 ± 0.0098` Acc (`0.8904 ± 0.0031` AUC) → BCN20000 `0.6297 ± 0.0095` Acc (`0.7440 ± 0.0065` AUC) → MILK10k `0.5207 ± 0.0296` Acc (`0.7190 ± 0.0150` AUC); `CIFAR-100` OOD AUROC `0.7101 ± 0.0454` (`FPR95 = 0.8893 ± 0.0136`).
  - `convnext_tiny`: HAM10000 `0.7951 ± 0.0130` Acc (`0.8870 ± 0.0069` AUC) → BCN20000 `0.6520 ± 0.0058` Acc (`0.7279 ± 0.0013` AUC) → MILK10k `0.5044 ± 0.0038` Acc (`0.6692 ± 0.0142` AUC); `CIFAR-100` OOD AUROC `0.7409 ± 0.0695` (`FPR95 = 0.7553 ± 0.1774`).
  - `densenet121`: HAM10000 `0.7639 ± 0.0130` Acc (`0.8225 ± 0.0060` AUC) → BCN20000 `0.6143 ± 0.0082` Acc (`0.7274 ± 0.0033` AUC) → MILK10k `0.4773 ± 0.0035` Acc (`0.6672 ± 0.0095` AUC); `CIFAR-100` OOD AUROC `0.6134 ± 0.0695` (`FPR95 = 0.9180 ± 0.0626`).
- **SCIN Top-5 Multi-Seed Fairness & Mitigations (`n_train=912, n_test=248`, 3 seeds):**
  - `densenet121 + CE`: Acc `0.3602 ± 0.0050`, Macro F1 `0.2294 ± 0.0064`, Raw ECE `0.2082 ± 0.0113` → Temp-Scaled `0.0401 ± 0.0070`, `max_min_recall_gap = 0.2268 ± 0.0347`.
  - `dinov2_vits14 + CE`: Acc `0.4489 ± 0.0076` (McNemar vs. DenseNet `p = 0.0146`), Macro F1 `0.3147 ± 0.0080`, Raw ECE `0.0955 ± 0.0079`, **silent fairness regression `max_min_recall_gap = 0.4833 ± 0.0111`**.
  - `dinov2_vits14 + FocalLoss`: Acc `0.4382 ± 0.0133`, Macro F1 `0.3199 ± 0.0131`, Raw ECE `0.0417 ± 0.0137`, `max_min_recall_gap = 0.4813 ± 0.0054`.
  - `dinov2_vits14 + GroupDRO`: Acc `0.4153 ± 0.0119`, Macro F1 `0.2995 ± 0.0112`, Temp-Scaled ECE `0.0453 ± 0.0078`, **slashed `max_min_recall_gap` by `64.7%` to `0.1707 ± 0.0261`**.

### 3.6 Multimodal Metadata Fusion, 4-View TTA, EMA, Mixup & 3-Model Soft-Voting Ensemble (`ml/artifacts/multimodal_tta_ensemble_report.json`)
- Evaluated across 3 independent seeds (`42, 101, 202`) on SCIN Top-5 (`n_train=912, n_test=248`, `meta_dim=41` excluding skin-tone/race columns):
  - `dinov2_vits14` Image-Only + TTA + EMA + Mixup: Acc `0.4395 ± 0.0114`, Bal Acc `0.2997 ± 0.0084`, Macro F1 `0.2938 ± 0.0101`, ECE `0.0630 ± 0.0105`, `max_min_recall_gap = 0.2307 ± 0.1033`.
  - `dinov2_vits14` **Multimodal** + TTA + EMA: Acc **`0.4717 ± 0.0114`** (`+3.22%`), Bal Acc **`0.3402 ± 0.0144`**, Macro F1 **`0.3364 ± 0.0172`**.
  - **3-Model Image Ensemble** (`dinov2_vits14 + convnext_tiny + densenet121`) + TTA + EMA: Acc `0.4637 ± 0.0033`, `max_min_recall_gap = 0.1502 ± 0.0090`.
  - **3-Model Multimodal Ensemble** + TTA + EMA: Acc **`0.4906 ± 0.0083`** (`McNemar p = 0.0223` vs. single image-only), Bal Acc **`0.3496 ± 0.0089`**, Macro F1 **`0.3537 ± 0.0089`**, ECE `0.1026 ± 0.0073`, **`max_min_recall_gap = 0.1486 ± 0.0546`**.
- **Full-Scale GPU Pipeline (`scripts/train_full_scale_gpu.py`, executed on Google Colab Tesla T4 at `392x392`, `12` epochs, `--unfreeze-blocks 4`, all-3-view SCIN `n_train=1,948` / `n_test=527`):**
  - Individual Multimodal + EMA + 4-View TTA Accuracies: **`dinov2_vitb14 = 52.56%`** (`0.5256`), `densenet121 = 44.59%`, `convnext_small = 43.26%`.
  - **3-Model Multimodal Soft-Voting Ensemble + Temp Scaling (`T=1.1667`):** Accuracy **`50.09%`** (`0.5009`), Balanced Accuracy **`36.78%`**, Macro F1 **`37.23%`**, ECE **`0.0607`**.
  - **3-FST Subgroup Fairness:** `FST_I_II` (`n=267`, acc `48.69%`, ECE `0.0648`), `FST_III_IV` (`n=213`, acc `48.36%`, ECE `0.0650`), `FST_V_VI` (`n=32`, acc `75.00%`, ECE `0.2034`), `UNANNOTATED` (`n=15`, acc `46.67%`); **`max_min_recall_gap = 0.1438`**.

### 3.7 DermaFair AI v2 Architecture (v1 vs. v2 Open-Set & Fair Continual Learning)
| Capability | DermaFair AI v1 | DermaFair AI v2 (Implemented) |
|---|---|---|
| **Backbone & Open-Set** | Fixed `117`-class `densenet121` | `google/derm-foundation` (`6144-d`) + `DermLIP`/`BiomedCLIP` + `FAISS IndexFlatIP` (`ml/scripts/extract_embeddings_v2.py`, `build_faiss_index.py`) |
| **OOD Detection** | Raw logit energy + flat-texture gate | Stage 1 DermLIP skin/non-skin gate (`ml/ood/skin_gate.py`) + Stage 2 MaRS residual Mahalanobis autoencoder (`ml/ood/mars_detector.py`) + Mondrian per-FST p95 (`ml/ood/mondrian_calibrator.py`) |
| **Fairness CI Gate** | `max_min_recall_gap <= 0.30` & `ECE <= 0.25` | Extended with OOD Fairness Gap $\Delta_{\text{OOD}} = |\text{FAR}_{\text{FST\_I\_II}} - \text{FAR}_{\text{FST\_V\_VI}}| \le 0.15$ (`scripts/check_fairness_gate.py`) |
| **Triage & Medical Info** | None | Non-staging visual triage (`ml/triage/severity.py`) + 24h SQLite-cached NIH PubMed / MedlinePlus / Wikipedia lookup (`backend/services/medical_info.py`) |
| **Continual Learning** | Static checkpoints | Opt-in EXIF-stripped queue (`backend/services/review_queue.py`) + human-verified `<1s` FAISS append (`scripts/verify_and_index.py`) |

*(Executed v2 Open-Set Benchmarks: (1) Local `dinov2_vits14` in `ml/artifacts/v2_open_set_report.json` achieved Far-OOD `CIFAR-100`/`noise`/`flat` `AUROC = 1.0000`, `FPR95 = 0.0000`, with $\Delta_{\text{OOD}} = 0.2769$; (2) Colab T4 `BiomedCLIP` in `ml/artifacts/v2_biomedclip_colab_report.json` across `2,555` FAISS vectors / `48` ID classes / `134` rare classes slashed $\Delta_{\text{OOD}}$ by `98.9%` to **`0.0030`** [`FST_I_II = 0.0684`, `FST_III_IV = 0.0519`, `FST_V_VI = 0.0714`], lifted 1-shot rare FAISS recall to **`16.67%` Top-1 / `23.89%` Top-5**, and achieved `ECE = 0.0464–0.0559` across 3 seeds, while Near-OOD MaRS remained `0.4636` AUROC.)*

## 4. Limitations & Future Work
- `FST_V_VI` remains underrepresented in SCIN (`52/593` in the 117-class test split; `11/115` in the 5-class benchmark), yielding wider Wilson confidence intervals and higher ECE (`0.0993`).
- Long-tail 117-class classification (`13.83%` top-1, `46.88%` top-5, `0.0426` macro F1) requires larger multi-source datasets (full `HAM10000` + `BCN20000` + `PAD-UFES-20` + `DDI`) and long-tail loss weighting.
- Production Render free tier (`512 MB` RAM, `0.1 vCPU`) disables Grad-CAM backward passes (`DISABLE_GRADCAM=true`) to prevent OOM and uses ephemeral local SQLite unless an external managed Postgres `DATABASE_URL` is configured.
