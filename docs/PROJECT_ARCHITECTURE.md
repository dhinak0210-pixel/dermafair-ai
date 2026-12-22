# DermaFair AI — Project Architecture

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts (`frontend/src/App.tsx`)
  - Tabs: Overview (Master Model + Evaluated Models + Dataset Registry), Image Analysis (all-format upload, quality checks, uncertainty/abstention, Grad-CAM), Fairness (per-model skin-tone & disease-level recall), Analytics (per-disease Precision/Recall/F1 + Confusion Matrix).
- **Backend:** FastAPI + SQLAlchemy (`backend/app/main.py`, `backend/api/routes.py`, `backend/database/models.py`)
  - Endpoints: `/health`, `/metrics`, `/api/v1/overview`, `/api/v1/predict`, `/api/v1/fairness`, `/api/v1/master-model`, `/api/v1/datasets`, `/api/v1/research`.
- **ML Pipeline:** PyTorch (`ml/models/architectures.py`, `scripts/train_all_models.py`, `scripts/export_master_model.py`)
  - 10 lightweight CNNs (`mobilenet_v3_small/large`, `efficientnet_b0/b1`, `resnet18/34`, `shufflenet_v2_x1_0`, `squeezenet1_1`, `densenet121`, `ghostnet_lite`), top-3 soft-voting ensemble, knowledge distillation, and dynamic INT8 quantization.
- **MLOps & DevOps:** MLflow (`sqlite:///mlflow.db`), Docker Compose (`postgres`, `backend`, `frontend`), GitHub Actions CI (`.github/workflows/ci.yml`), Prometheus (`monitoring/prometheus.yml`).
