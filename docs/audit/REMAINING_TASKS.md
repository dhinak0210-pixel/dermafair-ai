# Remaining Tasks

1. **Dataset Engineering (High):** Add download/ingestion script and provenance docs for public datasets (HAM10000 / ISIC Archive).
2. **Multimodal AI (High):** Wire `MultimodalSkinClassifier` into `run_demo_pipeline.py`, `predictor.py`, and the frontend metadata form.
3. **Database Migrations (Medium):** Initialize Alembic (`alembic init`) and generate initial migration for `backend/database/models.py`.
4. **Security & Auth (Medium):** Implement JWT authentication, RBAC on admin endpoints, and rate limiting.
5. **Research & Docs (Medium):** Populate `research/` literature review (with verified DOIs), methodology, and `docs/` architecture/API docs.
6. **DevOps & E2E (Low):** Run `docker compose up --build -d` to verify multi-container startup and test browser file upload without MCP root restrictions.
