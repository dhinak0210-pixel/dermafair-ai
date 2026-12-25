# Security & Dependency Audit (Agents 10 & 11)

**Branch:** `audit/dermafair-research-validation`  
**Date:** 2026-12-25

## 1. Python SAST — Bandit (`backend/`, `ml/`)
- **Command:** `.venv/bin/bandit -r backend ml -ll`
- **Result:** **0 Medium/High issues** (exit code `0`).
- **Metrics:**
  - Total lines of code scanned: `2,776` (0 files skipped)
  - High severity: `0`
  - Medium severity: `0`
  - Low severity (excluded by `-ll`): `79`
  - `#nosec` skipped: `0` (potential issues skipped due to `#nosec BXXX` disabled: `3`)

## 2. Python Dependency Audit — `pip-audit` (`backend/requirements-render.txt`)
- **Command:** `.venv/bin/pip-audit -r backend/requirements-render.txt`
- **Result:** **Timed out / Unable to complete** (`timeout 15` exited with `124`; earlier background run also produced no output while querying vulnerability feeds).
- **Target packages (`backend/requirements-render.txt`, 11 pinned):**
  `fastapi==0.168.4`, `uvicorn[standard]==0.58.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `sqlalchemy==2.1.10`, `python-multipart==0.0.37`, `scikit-learn==1.10.0`, `numpy==2.5.4`, `pandas==3.1.2`, `pillow==13.0.0`, `opencv-python-headless==5.1.0.95`.

## 3. Frontend Dependency Audit — `npm audit` (`frontend/`)
- **Command:** `cd frontend && npm audit --json`
- **Total dependencies:** `218` (`46` prod, `173` dev, `50` optional)
- **Vulnerabilities:** **2 total** (`1` critical, `1` moderate, `0` high, `0` low)
  1. **`vite` (`<=6.4.5`, direct devDependency) — Critical**
     - Includes `GHSA-p4f5-76q4-ffq7` (Critical, CWE-116): Network-exposed development server permits remote code execution (`>=4.0.0 <6.4.6`).
     - Also includes `GHSA-587h-7wmj-h5pm` (High), `GHSA-4w7w-66w2-5vf9`, `GHSA-v6wh-96g9-6wx3`, `GHSA-698v-4r3x-3vcv`, `GHSA-r825-w8mm-5pxw`, `GHSA-rq7h-c2jc-7f22`, `GHSA-fx2h-pf6j-xcff` (Moderate), and `GHSA-9jrq-w75r-8gcw` (Low).
  2. **`esbuild` (`<=0.24.2`, transitive via `vite`) — Moderate**
     - `GHSA-67mh-4wv8-2f99` (CVSS 5.3, CWE-346): esbuild enables any website to send any requests to the development server and read the response.
- **Remediation note:** `npm audit` reports `fixAvailable` via `vite@8.4.6` (`isSemVerMajor: true`). Both vulnerabilities affect dev/build tooling (`vite` dev server / `esbuild`) rather than runtime production bundle dependencies, though upgrading `vite` is recommended.
