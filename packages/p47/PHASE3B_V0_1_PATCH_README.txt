PHASE 3B v0.1 PATCH — Interpretive Figures, Tables & Post-Primary Sensitivity

Install by copying this patch over the repository root and replacing matching files.

Run in this order:

  python scripts/verify_phase3a_v01_outputs.py
  python -m pytest -q
  python scripts/build_phase3b_interpretive_sensitivity_v01.py
  python scripts/verify_phase3b_v01_outputs.py

Expected test count in the Windows/pyarrow environment is approximately 188 passed.

Phase 3B is post-primary only. The Phase 2C T=10 result remains authoritative.

Executed model-based work is explicitly limited to 10 post-primary fits:
  - 4 fixed-hyperparameter T=5/T=15 target-definition sensitivity fits;
  - 6 exact frozen-specification refits for permutation importance.

No hyperparameter search, model-family selection, feature selection, class-weight change,
probability calibration fitting, or classification-threshold tuning occurs.

Critic-review support is used only to filter/evaluate frozen predictions; it is never a predictor.
The source has no symmetric audience-rating count, and the reports state that limitation.

The build produces reports/phase3b, reports/figures/phase3b, a design-compliance record,
and a SHA-256 output manifest.
