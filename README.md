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
