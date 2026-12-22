# Reproducibility Guide & Final Project Audit

## Reproducibility Commands
```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python scripts/check_hardware.py
.venv/bin/python -m scripts.train_all_models --baseline-epochs 1 --finetune-epochs 1 --batch-size 16 --img-size 128
.venv/bin/python -m scripts.export_master_model
.venv/bin/python -m pytest backend/tests -v
cd frontend && npm install && npm run build
```

## Final Project Status
- **Local Software & Pipeline:** Complete and tested (`pytest` + `tsc && vite build` passing).
- **Multi-Dataset Verification:** 5 public datasets verified for licensing (`PENDING_EXTERNAL_DOWNLOAD`); 1 synthetic fixture executed locally (`demo_synthetic_v1`).
- **10-Model Benchmark:** 10 baselines + 10 fine-tuned + top-3 soft-voting ensemble + knowledge-distilled student completed and logged to MLflow.
- **Master Model:** `densenet121` selected and exported to `models/master_model/`.
- **Remote Free GPU Training:** Ready via `notebooks/colab_training.ipynb` and `notebooks/kaggle_training.ipynb`.
- **Not Yet Completed (External/Optional):** Downloading real public datasets, ONNX export, JWT auth/RBAC, Alembic migrations, and full `docker compose up` runtime test.
- **Clinical Readiness:** **NOT clinically validated or intended for medical diagnosis.**
