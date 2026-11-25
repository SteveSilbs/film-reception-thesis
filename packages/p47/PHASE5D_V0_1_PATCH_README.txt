PHASE 5D v0.1 PATCH
===================

Purpose
-------
Run the frozen task-specific Model V2 specifications once on the already-exposed
2019-2023 historical benchmark, paired against the immutable canonical Phase 2C
Model V1 predictions.

Scientific guardrails
---------------------
- V2 selection is already closed in Phase 5C.
- 2019-2023 is labeled a previously exposed post-primary historical benchmark.
- Phase 5D performs zero Model V1 refits; Phase 2C predictions are the canonical V1 reference.
- Phase 5D performs exactly three frozen V2 pooled fits, plus M4 expert fits only if a frozen
  M4 winner and the predeclared support rules require them.
- No candidate reselection, hyperparameter tuning, feature-family selection, threshold tuning,
  or calibration is permitted after benchmark viewing.
- Reception & Divisiveness Atlas remains reserved for Phase 5E-R.
- A new independent V2 test claim requires genuinely new prospective data.

Files added
-----------
- src/dmc_thesis/phase5d.py
- scripts/build_phase5d_historical_benchmark_v01.py
- scripts/verify_phase5d_v01_outputs.py
- tests/test_phase5d.py
- docs/phase5d_historical_benchmark_v0_1.md
- PHASE5D_V0_1_PATCH_README.txt

File modified
-------------
- config/project.yaml (adds phase5d.historical_benchmark_v01)

Run from repository root
------------------------
python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase5a_v01_outputs.py
python scripts/verify_phase5b_v01_outputs.py
python scripts/verify_phase5c_v01_outputs.py
python scripts/build_phase5d_historical_benchmark_v01.py
python scripts/verify_phase5d_v01_outputs.py

Primary handoff
---------------
reports/phase5d/phase5d_reports_complete.txt

Do not change the frozen V2 model after seeing Phase 5D results, regardless of whether
V2 improves, ties, or degrades on the historical benchmark.
