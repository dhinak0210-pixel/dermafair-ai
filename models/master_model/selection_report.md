# Master Model Selection Report

All 10 architectures were trained (`--baseline-epochs 1`) and fine-tuned (`--finetune-epochs 1`) sequentially on CPU (`PyTorch 2.14.1+cpu`, AMD Ryzen 5 5625U, `demo_synthetic_v1`, seed=42).

| Architecture | Val Macro F1 | Test Macro F1 | Test Acc | ECE | Size (MB) | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **`densenet121` (Selected)** | **1.0000** | **1.0000** | **1.0000** | **0.0187** | **27.14** | **27.28** |
| `resnet18` | 1.0000 | 1.0000 | 1.0000 | 0.0004 | 42.72 | 11.03 |
| `resnet34` | 1.0000 | 1.0000 | 1.0000 | 0.0002 | 81.34 | 17.93 |
| `ghostnet_lite` | 0.3939 | 0.5714 | 0.7333 | 0.1311 | 0.57 | 1.26 |
| `squeezenet1_1` | 0.2727 | 0.1404 | 0.2667 | 0.0667 | 2.78 | 3.05 |
| `efficientnet_b1` | 0.1250 | 0.1905 | 0.4000 | 0.1079 | 25.28 | 15.28 |
| `mobilenet_v3_small` | 0.0476 | 0.1667 | 0.3333 | 0.0127 | 5.93 | 4.37 |
| `mobilenet_v3_large` | 0.0476 | 0.1667 | 0.3333 | 0.0597 | 16.25 | 8.19 |
| `efficientnet_b0` | 0.0476 | 0.1667 | 0.3333 | 0.2319 | 15.59 | 10.97 |
| `shufflenet_v2_x1_0` | 0.0476 | 0.1667 | 0.3333 | 0.5680 | 4.96 | 6.64 |
| `soft_voting_ensemble_top3` | — | 1.0000 | 1.0000 | 0.0064 | — | — |
| `distilled_mobilenet_v3_small` | — | 0.1667 | 0.3333 | 0.0141 | 5.94 | 4.99 |

**Caveat:** High scores on `demo_synthetic_v1` reflect simple synthetic geometry and do **not** reflect real clinical performance. Use `notebooks/colab_training.ipynb` or `notebooks/kaggle_training.ipynb` with HAM10000/ISIC/PAD-UFES-20/BCN20000/Fitzpatrick17k for real research training.
