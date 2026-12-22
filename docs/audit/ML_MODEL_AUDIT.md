# AI/ML Model Audit

- **Architectures Implemented:** `MobileNetV3SkinClassifier`, `ResNet18SkinClassifier`, `MultimodalSkinClassifier` (`ml/models/architectures.py`).
- **Trained Checkpoints:** `ml/artifacts/mobilenet_v3_small.pt`, `ml/artifacts/resnet18.pt`.
- **Actual Measured Test Results (`demo_synthetic_v1`, `test_samples=30`, CPU, seed=42):**
  - `mobilenet_v3_small`: Accuracy `0.4000`, Balanced Acc `0.3333`, Macro F1 `0.1905`, ROC-AUC (OvR) `0.8430`, ECE `0.0023`.
  - `resnet18`: Accuracy `0.7333`, Balanced Acc `0.7778`, Macro F1 `0.7222`, ECE `0.2698`.
- **Experiment Tracking:** Logged to `sqlite:///mlflow.db` (2 `FINISHED` runs).
- **Limitations:** Trained on synthetic demonstration data (`is_synthetic: true`) due to CPU-only constraints and no external dataset downloaded yet.
