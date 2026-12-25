# Live Website & Browser QA Audit — DermaFair AI

- **Canonical Production Frontend:** https://dermafair-ai.vercel.app (200 OK, 0 console errors, 0 failed network requests)
- **Vercel Preview Alias:** https://dermafair-ai-dhinak0210-pixels-projects.vercel.app (Blocked by Vercel SSO login redirect for unauthenticated public users)
- **Backend Swagger Docs:** https://dermafair-ai-api.onrender.com/docs (200 OK, 0 console errors, OAS 3.1)

## Responsive Viewport Matrix (Baseline before Fix)
| Viewport | Overview | Image Analysis | Fairness | Datasets | Master Model |
|---|---|---|---|---|---|
| `360x800` | PASS | PASS | FAIL (`scrollWidth: 627`, `<select>` overflow) | PASS | PASS |
| `390x844` | PASS | PASS | FAIL (`scrollWidth: 627`, `<select>` overflow) | PASS | PASS |
| `768x1024` | PASS | PASS | PASS | PASS | PASS |
| `1024x768` | PASS | PASS | PASS | PASS | PASS |
| `1366x768` | PASS | PASS | PASS | PASS | PASS |
| `1920x1080` | PASS | PASS | PASS | PASS | PASS |

## Defects Identified & Fixed on `audit/dermafair-research-validation`
1. **Fairness tab `<select>` mobile overflow (`360x800`, `390x844`)**: Fixed by adding `flex-wrap`, `w-full sm:w-auto max-w-full min-w-0` in `frontend/src/App.tsx`.
2. **Missing form `id`/`name` & file input label**: Added `id`/`name` to `consent-research-review` and `fairness-model-select`, and updated file input label in `frontend/src/App.tsx`.
3. **Missing `<meta name="description">`**: Added to `frontend/index.html`.
