# Explainability & Model Optimization Report

## Explainability (`ml/explainability/gradcam.py`)
- **Method:** Grad-CAM on each model's `target_layer`.
- **Output:** Base64-encoded PNG overlay returned by `POST /api/v1/predict` alongside confidence, normalized entropy uncertainty, energy-based OOD score, image quality checks, and abstention status.
- **Limitation:** Saliency overlays are visual research aids, not causal proof of clinical reasoning.

## Optimization (`scripts/export_master_model.py`)
- **Master Model:** `dermafair_master_v1` (`resnet18` backbone distilled from all 10 fine-tuned models, `models/master_model/model_weights.pt`)
- **FP32:** `42.72 MB`, `11.83 ms` CPU latency (128×128)
- **INT8 Dynamic Quantization:** `42.71 MB`, `12.00 ms` CPU latency
- **ONNX Export:** `0.10 MB` graph (`models/master_model/model_weights.onnx`)
