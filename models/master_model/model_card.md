# DermaFair Master Model Card (`dermafair_master_isic_v1`)

- **Model Name:** `dermafair_master_isic_v1`
- **Backbone Architecture:** `densenet121` (ImageNet-pretrained transfer learning, `224x224`)
- **Dataset:** `isic_public_v2 (real CC-0/CC-BY-NC)` (`62 train / 13 val / 15 test`, lesion-level split, `is_synthetic: false`)
- **Classes:** `Benign`, `Malignant`
- **Held-Out Test Metrics (`n = 15`):**
  - Accuracy: `0.8667` (`95% CI: [0.6212, 0.9626]`)
  - Balanced Accuracy: `0.8500`
  - Macro F1: `0.8500`
  - ROC-AUC: `0.9200`
  - ECE: `0.1010`
  - Model Size: `27.11 MB`
- **Intended Use:** Academic research & educational demonstration only. **NOT clinically validated or intended for medical diagnosis.**
