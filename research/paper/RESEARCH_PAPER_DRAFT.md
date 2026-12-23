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
- **Fairness-Regression CI Gate Benchmark (`ml/artifacts/e6_fairness_gate_benchmark.json`):** Evaluated `scripts/check_fairness_gate.py` against `40` candidate checkpoints (`12` clean, `10` silent fairness regressions, `10` silent ECE regressions, `8` underpowered `FST_V_VI` regressions), achieving **`TP=28, TN=12, FP=0, FN=0` (`Precision=1.0`, `Recall=1.0`, `F1=1.0`)**.

## 4. Limitations & Future Work
- `FST_V_VI` remains underrepresented in SCIN (`52/593` in the 117-class test split; `11/115` in the 5-class benchmark), yielding wider Wilson confidence intervals and higher ECE (`0.0993`).
- Long-tail 117-class classification (`13.83%` top-1, `46.88%` top-5, `0.0426` macro F1) requires larger multi-source datasets (full `HAM10000` + `BCN20000` + `PAD-UFES-20` + `DDI`) and long-tail loss weighting.
- Production Render free tier (`512 MB` RAM, `0.1 vCPU`) disables Grad-CAM backward passes (`DISABLE_GRADCAM=true`) to prevent OOM and uses ephemeral local SQLite unless an external managed Postgres `DATABASE_URL` is configured.
