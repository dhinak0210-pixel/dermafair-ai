# DermaFair Master Model Card (`dermafair_master_v1`)

- **Model Name:** `dermafair_master_v1`
- **Backbone Architecture:** `resnet18` (10-model knowledge-distilled student from `mobilenet_v3_small`, `mobilenet_v3_large`, `efficientnet_b0`, `efficientnet_b1`, `resnet18`, `resnet34`, `shufflenet_v2_x1_0`, `squeezenet1_1`, `densenet121`, `ghostnet_lite`)
- **Dataset:** `demo_synthetic_v1` (**synthetic smoke-test fixture — NOT clinical data**)
- **Test Metrics (held-out synthetic patient-level split, n=30):**
  - Accuracy: `1.0000`
  - Balanced Accuracy: `1.0000`
  - Macro F1: `1.0000`
  - ECE: `0.1682`
  - Model Size: `42.72 MB` (FP32) / `42.71 MB` (INT8 dynamic quantized)
  - CPU Latency (128×128): `11.83 ms` (FP32) / `12.00 ms` (INT8)
- **Intended Use:** Academic research & educational software pipeline verification only. **NOT clinically validated or intended for medical diagnosis.**
