# Fix Log — DermaFair AI Audit (`audit/dermafair-research-validation`)

1. **DEF-01 (`data/pad_ufes_20_split_manifest.csv`, `scripts/scale_datasets_e1.py`)**: Changed `GroupShuffleSplit` grouping from `lesion_id` to `patient_id` and asserted zero `patient_id` + `lesion_id` overlap (`train=399`, `test=101`, `patient_overlap=0`).
2. **DEF-02 (`frontend/src/App.tsx`)**: Added `flex-wrap` and `w-full sm:w-auto max-w-full min-w-0` to the Fairness model `<select>` to eliminate `626px` horizontal overflow on `360×800` and `390×844` mobile viewports.
3. **DEF-03 (`ml/scripts/build_splits_v2.py`, `ml/artifacts/splits_v2.json`)**: Filtered out invalid `"[]"` / `"none"` / `"nan"` labels and rebuilt `splits_v2.json` (`65` rare classes, `0` cross-split duplicates).
4. **DEF-04 (`hf_space_inference/app.py`)**: Replaced placeholder `0.0`/`[]` return block with explicit `HTTP 501` until `google/derm-foundation` encoder is attached in the Space.
5. **DEF-05 (`frontend/src/App.tsx`, `frontend/index.html`)**: Added `id`/`name` attributes to form controls, improved file input label, and added `<meta name="description">`.
