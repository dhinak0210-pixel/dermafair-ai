# Data Quality Report

## Active Local Dataset (`demo_synthetic_v1`)
- **Total samples:** 180 synthetic RGB PNG images (128×128)
- **Corrupted / unreadable images:** 0
- **Patient-level split leakage:** 0 overlapping `patient_id`s across `train` / `val` / `test`
- **Skin-tone subgroups:** Balanced synthetic metadata (`FST_I_II`, `FST_III_IV`, `FST_V_VI`)
- **Limitation:** Strictly a **synthetic smoke-test fixture** (`is_synthetic: true`). Real clinical generalization and fairness claims require downloading HAM10000, PAD-UFES-20, Fitzpatrick17k, BCN20000, and ISIC Archive subsets via `notebooks/colab_training.ipynb` or `notebooks/kaggle_training.ipynb`.
