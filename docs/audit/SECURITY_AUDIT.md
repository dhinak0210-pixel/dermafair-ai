# Security Audit

- **Secret Scan:** No hardcoded API keys or private keys found in `backend/`, `ml/`, `frontend/`, `infrastructure/`, `.github/`.
- **`.gitignore`:** Created to exclude `.env`, `*.db`, `.venv/`, `node_modules/`, and `datasets/raw/`.
- **Upload Validation:** Extension allowlist (`jpg`, `jpeg`, `png`), max file size check (`10 MB`), and PIL `verify()` corruption check are enforced in `ml/preprocessing/quality.py` and `backend/api/routes.py`.
- **Gaps / Risks:**
  - No authentication/RBAC on `/api/v1/*` endpoints yet.
  - No rate limiting middleware configured.
  - `SECRET_KEY` defaults to a development placeholder if `.env` is not set.
