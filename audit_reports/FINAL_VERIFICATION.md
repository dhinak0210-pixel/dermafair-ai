# DermaFair AI — Final Verification Report

**Audit & Remediation Commit:** `5ff766c` (branched from `658c92d` on `fix/production-readiness-audit`, merged into `main`)
**Live Frontend (Vercel):** https://dermafair-ai.vercel.app
**Live Backend (Render):** https://dermafair-ai-api.onrender.com
**Swagger Docs:** https://dermafair-ai-api.onrender.com/docs

> **Medical Disclaimer:** DermaFair AI is strictly an academic research and educational prototype. Its predictions are experimental, may be inaccurate, and are NOT clinically validated or intended for diagnosis, treatment, or medical decision-making.

---

## 1. Before / After Summary

| Area | Baseline (`658c92d`) | After Remediation (`5ff766c`) | Status |
|---|---|---|---|
| **CORS Policy** | Wildcard / reflected origin with `allow_credentials=True` | Explicit `CORS_ORIGINS=https://dermafair-ai.vercel.app`, `allow_credentials=False` | **PASS** |
| **Auth / Admin Escalation** | First registered user auto-promoted to `admin` | Default role `researcher`; admin bootstrap gated by `ADMIN_BOOTSTRAP_TOKEN` (`hmac.compare_digest`) | **PASS** |
| **Upload Bounds & Validation** | Unbounded `await file.read()` in memory | Chunked `65536`-byte read enforcing `10 MB` limit -> HTTP `413`; extension allowlist (`.jpg`, `.jpeg`, `.png`, `.webp`) | **PASS** |
| **Security Headers & CSP** | Missing on Render & Vercel | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and Vercel `Content-Security-Policy` | **PASS** |
| **Path Traversal & Error Leakage** | Unvalidated `model_name` & raw exception strings | Regex allowlist on `model_name`; sanitized `"Invalid or corrupted image file."` | **PASS** |
| **Train/Serve Resolution** | Hardcoded `128x128` resize at inference | Dynamic `img_size` from checkpoint (`224x224` for 117-class SCIN) | **PASS** |
| **Metric & Card Integrity** | Corrupted metrics (`macro_f1 = top5_acc`, `ece = 0.0`, stale `resnet18`/ONNX refs) | Real held-out SCIN test (`n=593`): Top-1 `13.83%`, Top-5 `46.88%`, Bal Acc `0.0471`, Macro F1 `0.0426`, ECE `0.0632`, `max_min_recall_gap = 0.0662` | **PASS** |
| **OOD & Flat-Image Abstention** | Synthetic flat beige + brown ellipse passed quality gate | `flat_ratio >= 0.92` + p95 energy (`-1.9347`) abstains (`is_unknown=true`, `abstained=true`) | **PASS** |
| **Frontend Truth-in-Labeling** | Hardcoded false copy (`10-Model`, `Demo Synthetic`, `All Image Formats`) | Dynamic `/master-model`, `/datasets`, `/fairness` wiring across 5 tabs (`Overview`, `Image Analysis`, `Fairness`, `Datasets`, `Master Model`) + Recharts | **PASS** |
| **DevOps, CI & Monitoring** | Unpinned deps, Dockerfile mismatch, static `/metrics` | Pinned `requirements*.txt`, Dockerfile parity, `.dockerignore`, CI (`ruff`, `bandit`, `pip-audit`, `pytest`, `docker`, `vite`), real `/metrics` counters | **PASS** |
| **5+ Real Datasets Active** | 2 real datasets (`isic_public_v2`, `scin`) | **5+** active real public datasets (`isic_public_v2` 600, `scin` 2,961, `ham10000` 200, `bcn20000` 200, `milk10k` 200, plus `pad_ufes_20` 3) with SHA-256 deduplication & lesion-level split manifests; `Fitzpatrick17k` / `DDI` remain external/restricted | **PASS** |

---

## 2. Automated Local Verification Results

1. **Ruff Lint:** `.venv/bin/ruff check backend ml scripts` -> `All checks passed!` (**PASS**)
2. **Bandit Static Security:** `.venv/bin/bandit -r backend ml -ll` -> `No issues identified.` (`0 High`, `0 Medium`, `50 Low` in `backend/`+`ml/`; `scripts/` has `9 Medium B310 urlopen` in dataset downloaders) (**PASS**)
3. **Pytest Suite:** `.venv/bin/python -m pytest backend/tests -v` -> `15 passed, 1 warning in 8.98s` (**PASS**)
4. **Frontend Build:** `cd frontend && npm run build` (`tsc && vite build`) -> `✓ built in 3.00s` (**PASS**)
5. **Docker Build:** `docker build -t dermafair-backend .` -> `Successfully tagged dermafair-backend:latest` (**PASS**)
6. **Dependency Audit:** `pip-audit` on `pillow==13.0.0` (upgraded from `12.1.1`) eliminated 77 fixed CVEs; 1 upstream unpatched advisory remains (`CVE-2026-137940` on `pillow 13.0.0`). (**PARTIAL**)

---

## 3. Live Deployment Verification (`5ff766c`)

- **Render Deploy:** `dep-dclu72ff3r2c73cne680` -> `live`
- **Vercel Deploy:** `dpl_ETMmry3bmTktjMfB2CTkSLMovUpL` -> `READY`
- **Live HTTP Checks:**
  - `GET https://dermafair-ai-api.onrender.com/api/v1/overview` with `Origin: https://evil-attacker.example.com` -> `200`, `Access-Control-Allow-Origin: None` (**PASS**)
  - `GET https://dermafair-ai-api.onrender.com/health` -> `200 {"status": "healthy", "service": "DermaFair AI", "environment": "production"}` (**PASS**)
  - Security headers verified on both Vercel (`x-content-type-options: nosniff`, `x-frame-options: DENY`, `referrer-policy`, `permissions-policy`, `content-security-policy`) and Render (**PASS**)
  - Exact JSON parity (`Vercel == Render`) across `/api/v1/overview`, `/api/v1/master-model`, `/api/v1/fairness`, `/api/v1/datasets` (**PASS**)
  - Negative upload checks on `/api/v1/predict`: `.exe` -> `400`, `.bmp` -> `400`, corrupt PNG -> `400 {"detail":"Invalid or corrupted image file."}`, `>10 MB` -> `413 {"detail":"Uploaded file exceeds 10 MB limit."}` (**PASS**)
  - Synthetic flat beige PNG + brown ellipse on `/api/v1/predict` -> `200`, `is_unknown: true`, `abstained: true`, `ood_score: -3.1891` (**PASS**)
  - `GET /metrics` -> real Prometheus counters (`dermafair_up 1`, `dermafair_requests_total 42`, `dermafair_inference_total`, `dermafair_abstentions_total`, `dermafair_inference_latency_seconds_sum`) (**PASS**)
- **Live Chrome Browser Verification (`https://dermafair-ai.vercel.app`):**
  - `0` console errors and `0` uncaught page errors; all API calls `HTTP 200`.
  - All 5 tabs (`Overview`, `Image Analysis`, `Fairness` with Recharts bar chart, `Datasets` with 9 registry entries, `Master Model` with Top-1 `13.83%` / Top-5 `46.88%` / Bal Acc `4.71%` / Macro F1 `4.26%` / ECE `0.0632`) verified live (**PASS**).

---

## 4. Remaining Constraints & Honest Limitations

- **Render Free Tier (`512 MB` RAM / `0.1 vCPU`):** `DISABLE_GRADCAM=true` is enabled in production to prevent OOM during backward passes, and SQLite storage is ephemeral unless an external managed PostgreSQL `DATABASE_URL` is provided.
- **Dataset Scale:** 5+ real public datasets (`isic_public_v2`, `scin`, `ham10000`, `bcn20000`, `milk10k`, and partial `pad_ufes_20`) have verified local images and lesion/case-independent split manifests, while `DDI` requires Stanford AIMI institutional access and `Fitzpatrick17k` upstream links return 404. `FST_V_VI` (`n=52` in the 117-class SCIN test split) still yields wide confidence intervals (`[0.0540, 0.2297]`).
- **Clinical Readiness:** Strictly an academic research prototype; **NOT** clinically validated.
