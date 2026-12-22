# Feature Completion Matrix

| Feature | Status | Evidence | Issue | Next action |
|---|---|---|---|---|
| Home & Overview Dashboard | PASS | Browser audit + `GET /api/v1/overview` (200 OK) | None | — |
| Medical Disclaimer Banner | PASS | Visible across all tabs in browser & API responses | None | — |
| Image Upload & Validation (API) | PASS | `POST /api/v1/predict` (5/5 pytest passed; rejects `.txt`) | Browser MCP `upload_file` blocked by workspace root restriction | Test upload manually or relax MCP root |
| Grad-CAM Explainability | PASS | `gradcam_base64` returned by `/api/v1/predict` | None | Add Grad-CAM++ & sanity checks |
| Fairness Dashboard & Metrics | PASS | `GET /api/v1/fairness` + Recharts rendered in browser | Computed on synthetic demo data only | Run on real HAM10000/Fitzpatrick17k |
| Model Training Pipeline (CPU) | PASS | `ml.pipelines.run_demo_pipeline` trained 2 models, saved `.pt` | Uses synthetic dataset only | Add HAM10000/ISIC loader |
| Multimodal Fusion Model | PARTIAL | `MultimodalSkinClassifier` defined in `architectures.py` | Not wired into `run_demo_pipeline.py` or `predictor.py` | Wire metadata preprocessing & fusion |
| Database Schema (SQLAlchemy) | PARTIAL | 11 tables created in `dermafair.db`; `prediction_logs` writes work | No Alembic migrations (`alembic/` missing) | Initialize Alembic migrations |
| Authentication & RBAC | NOT IMPLEMENTED | `users` table exists; no auth endpoints or middleware | Endpoints are unauthenticated | Add JWT auth & rate limiting |
| Research & Admin Modules | NOT IMPLEMENTED | `GET /api/v1/research` returns `[]`; no Admin UI tab | Empty `research/` directory & no seed data | Populate references & Admin UI |
| Docker Compose & CI/CD | PARTIAL | `docker compose config -q` valid; `.github/workflows/ci.yml` exists | Full `docker compose up` not executed in audit | Run `docker compose up --build -d` |
