# Research Readiness Report

- **Reproducibility:** Fixed random seed (`42`), patient-level train/val/test split, MLflow tracking (`sqlite:///mlflow.db`), and JSON evaluation artifacts (`ml/artifacts/evaluation_summary.json`).
- **Gaps:**
  - `research/` subdirectories (`literature_review`, `research_questions`, `methodology`, `experiments`, `paper`) are currently empty.
  - `research_references` table in `dermafair.db` has 0 rows.
  - Real public datasets (HAM10000 / ISIC Archive) have not yet been downloaded or evaluated.
- **Clinical Status:** **Not clinically validated.** Academic research and educational demonstration only.
