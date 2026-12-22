# DermaFair Master Model Card (`dermafair_master_v1`)

- **Selected Architecture:** `densenet121` (fine-tuned)
- **Dataset:** `demo_synthetic_v1` (**synthetic smoke-test fixture — NOT clinical data**)
- **Selection Criterion:** Highest validation Macro F1 (`1.0000`), tie-broken by smallest checkpoint size (`27.14 MB` vs `42.72 MB` for `resnet18` and `81.34 MB` for `resnet34`)
- **Test Metrics (held-out synthetic patient-level split, n=30):**
  - Accuracy: `1.0000`
  - Balanced Accuracy: `1.0000`
  - Macro F1: `1.0000`
  - ECE: `0.0187`
  - CPU Latency (128×128): `27.28 ms` (FP32) / `28.60 ms` (INT8 dynamic quantized)
- **Intended Use:** Academic research & educational software pipeline verification only. **NOT clinically validated or intended for medical diagnosis.**
