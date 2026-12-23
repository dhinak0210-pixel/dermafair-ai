# DermaFair AI — Multimodal Skin Disease Classification & Fairness Intelligence Platform

> **Medical Research Disclaimer:** DermaFair AI is an academic research and educational platform. Its predictions are experimental, may be inaccurate, and are not intended for diagnosis, treatment, or medical decision-making. Consult a qualified healthcare professional for medical concerns.

## Quick Start (Local, CPU-Only)

1. **Create virtual environment & install dependencies**
   ```bash
   python3 -m venv --system-site-packages .venv
   .venv/bin/pip install -r backend/requirements.txt
   ```
2. **Run CPU-friendly demo training & fairness evaluation**
   ```bash
   .venv/bin/python -m ml.pipelines.run_demo_pipeline
   ```
3. **Start FastAPI Backend**
   ```bash
   .venv/bin/uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```
4. **Start React Frontend**
   ```bash
   cd frontend && npm install && npm run dev
   ```
5. **Run Tests & Linting**
   ```bash
   .venv/bin/pytest backend/tests -v
   .venv/bin/ruff check backend ml
   cd frontend && npm run build
   ```
6. **Docker Compose**
   ```bash
   docker compose up --build -d
   ```

## Remaining Gaps (Enterprise Level 5 & Clinical-Grade)

See [audit_reports/FINAL_VERIFICATION.md](audit_reports/FINAL_VERIFICATION.md#5-missing-for-enterprise-production-grade-level-5--clinical-grade) for the complete breakdown of what remains for:
1. **Enterprise Production-Grade (Level 5):** Managed PostgreSQL + automated backups/PITR, higher-RAM autoscaling compute without cold starts (enabling live Grad-CAM), external error tracking & alerting (Sentry/PagerDuty/Slack), Redis-backed distributed rate limiting & admin MFA/session revocation, Playwright CI + staging/canary rollouts + load testing, and external S3/HF/MLflow model registry with live drift monitoring.
2. **Clinical / Medical-Device Grade:** Multi-GB multi-hospital biopsy-confirmed datasets, statistically powered `FST_V_VI` fairness cohorts, clinically validated sensitivity/calibration, prospective multi-center trials + FMEA + clinician override workflows, and formal regulatory/privacy compliance (FDA SaMD / EU MDR / CDSCO, ISO 13485, ISO 14971, IEC 62304, HIPAA/GDPR/DPDP).
