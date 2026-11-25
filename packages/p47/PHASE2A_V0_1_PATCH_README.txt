PHASE 2A v0.1 — BASELINE MODEL TRAINING & INNER TEMPORAL VALIDATION

Install by copying this patch over the existing repository and replacing same-named files.
Do not delete .venv, data, reports, or any local secrets.

Run in order:
  python -m pytest -q
  python scripts/build_phase2a_inner_validation_v01.py
  python scripts/verify_phase2a_v01_outputs.py

Phase 2A uses only the frozen 1970-2014 training era and the four Phase 1C expanding temporal folds.
It DOES NOT compute 2015-2018 validation performance.
It DOES NOT compute 2019-2023 final-test performance.
It selects hyperparameters within each frozen model family but DOES NOT select a final model family.

No new API token or external download is required.
