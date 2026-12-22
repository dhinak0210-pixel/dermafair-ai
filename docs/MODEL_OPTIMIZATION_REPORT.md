# Explainability & Model Optimization Report

## Explainability (`ml/explainability/gradcam.py`)
- **Method:** Grad-CAM on each model's `target_layer` (works across all 10 architectures).
- **Output:** Base64-encoded PNG overlay returned by `POST /api/v1/predict` alongside confidence, normalized entropy uncertainty, and abstention status.
- **Limitation:** Saliency overlays are visual research aids, not causal proof of clinical reasoning.

## Optimization (`scripts/export_master_model.py`)
- **Master Model:** `densenet121` (`models/master_model/model_weights.pt`)
- **FP32:** `27.14 MB`, `28.68 ms` CPU latency (128×128)
- **INT8 Dynamic Quantization:** `27.14 MB`, `28.60 ms` CPU latency (Linear layers quantized; CNN conv layers unchanged in eager dynamic quantization).
- **ONNX Export:** Skipped locally (`onnx` package not installed).
