# Unwanted Content Audit (Agent 2)

**Branch:** `audit/dermafair-research-validation`  
**Scope:** Full repository excluding `node_modules/`, `.git/`, `audit/`, `.venv/`, `.pytest_cache/`, `__pycache__/`, `dist/`, binary archives/images, and `.pt`/`.pth`/`.onnx` weights.  
**Pattern:** `lorem ipsum|todo|fixme|placeholder|dummy|mock|coming soon|sample data|fake|hardcoded` (case-insensitive)

## Summary
- **Total raw text matches:** 10 (across 4 files)
- **Actionable / Real defects:** 1 (`hf_space_inference/app.py` placeholder hook)
- **Benign / Expected matches:** 9 (PyTorch dummy input tensors for ONNX/JIT tracing & historical audit report documentation)

## Classification of Matches

| File | Line | Keyword | Classification | Details |
| :--- | :--- | :--- | :--- | :--- |
| `scripts/export_master_model.py` | 27, 31, 41, 50 | `dummy` | **Benign (PyTorch tracing)** | `dummy = torch.randn(1, 3, ...)` used for TorchScript/ONNX model export tracing. |
| `scripts/train_all_models.py` | 136, 138, 141 | `dummy` | **Benign (PyTorch warmup/export)** | `dummy = torch.randn(1, 3, img_size, img_size, device=device)` used for shape/warmup pass. |
| `audit_reports/FINAL_VERIFICATION.md` | 21, 24 | `Hardcoded` | **Benign (Historical doc)** | Documents previously resolved hardcoded resolution and frontend copy issues. |
| `hf_space_inference/app.py` | 68 | `Placeholder` | **Real Defect / Stub** | `# Placeholder hook when full HF Space artifacts are mounted in the Space image` — returns hardcoded `mars_score: 0.0`, `threshold_used: 0.0`, `predictions: []`, `rare_matches: []` when artifacts exist instead of running actual v2 inference. |

## Verification Notes
- `frontend/src` and `backend/app` had **0 matches** for `lorem ipsum`, `todo`, `fixme`, `placeholder`, `dummy`, `mock`, `coming soon`, `sample data`, `fake`, or `hardcoded`.
