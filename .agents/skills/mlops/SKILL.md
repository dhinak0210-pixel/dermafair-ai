---
name: mlops
description: MLOps practices for experiment tracking, dataset versioning, reproducible pipelines, and model registries.
---

# MLOps

- Log every training run with config, git commit hash, dataset version, and evaluation metrics.
- Pin dependencies (`requirements.txt` / `pyproject.toml` / lockfile) and containerize training/inference environments.
- Automate evaluation gates in CI before promoting models, including subgroup fairness checks.
