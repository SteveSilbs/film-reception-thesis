PHASE 2B v0.1 — FROZEN-FAMILY VALIDATION CHECKPOINT (2015–2018)

Copy this patch over the repository root and replace matching files.

Run, in order:

  python -m pytest -q
  python scripts/build_phase2b_validation_checkpoint_v01.py
  python scripts/verify_phase2b_v01_outputs.py

Phase 2B evaluates exactly the nine configurations frozen by Phase 2A. Each is fit on all 1970–2014 training rows and evaluated once on the 2015–2018 validation period. It selects one model family per task using only the task's frozen primary metric.

Phase 2B does NOT perform hyperparameter search, feature selection, class-weight changes, threshold tuning, probability calibration, or secondary-predictor modeling. It does NOT evaluate or generate predictions for the 2019–2023 final test period.

After successful build and hash verification, commit the generated reports together with this code checkpoint.
