# Performance Report

**Test Environment:** AMD Ryzen 5 5625U (12 CPUs), 12 GiB RAM (6.0 GiB available), CPU-only (no GPU), local FastAPI `TestClient` + SQLite.

| Endpoint / Operation | Measured Latency | Status |
|---|---|---|
| `GET /health` | `17.26 ms` | 200 OK |
| `GET /api/v1/overview` | `3.85 ms` | 200 OK |
| `GET /api/v1/fairness` | `3.03 ms` | 200 OK |
| `POST /api/v1/predict` (128x128 PNG + Grad-CAM) | `196.86 ms` | 200 OK |
| Frontend Production Build (`tsc && vite build`) | `2.92 s` | Success |
| Demo Training Pipeline (2 models, 4 epochs, CPU) | `~22 s` | Success |

> **Caveat:** These are single-request local measurements on CPU with synthetic 128x128 images and do not represent production-scale concurrency.
