# DermaFair ParetoMaster & Conformal Readiness Report

Generated strictly from real saved JSON artifacts in `ml/artifacts/` (no fabricated metrics).

| Model | Test `n` | Acc | Bal Acc | Macro F1 | ECE | Worst-Group Recall | Recall Gap | Size (MB) | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dermafair_master_5class_distilled_v2` | 374 | 0.5428 | 0.4154 | 0.4336 | 0.0712 | 0.3958 | 0.0325 | 27.13 | YES |
| `colab_t4_392_multimodal_ensemble` | 527 | 0.5009 | 0.3678 | 0.3723 | 0.0607 | 0.3377 | 0.1438 | — | YES |

**Pareto Frontier:** `dermafair_master_5class_distilled_v2`, `colab_t4_392_multimodal_ensemble`

## Intersectional (`FST × Disease`) & Ablation Note
Per-FST subgroup metrics are reported directly from real test evaluations. Full FST x Disease cell counts require saving per-sample predictions during the next Colab T4 ablation run.

To run the controlled **Standard KD (`--fair-lambda 0.0`) vs. DermaFair-KD (`--fair-lambda 0.25`)** multi-seed ablation on Colab T4, use `scripts/distill_5class_master.py` with `--fair-lambda` and `--seed`.
