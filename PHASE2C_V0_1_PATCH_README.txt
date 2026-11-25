PHASE 2C v0.1 — ONE-TIME FINAL EVALUATION ON 2019–2023

Apply this patch over the repository after Phase 2B v0.1 has been built, verified, committed, and pushed.

Run in this order from the repository root with the virtual environment activated:

1. python scripts/verify_phase2b_v01_outputs.py
2. python -m pytest -q
3. python scripts/build_phase2c_final_evaluation_v01.py
4. python scripts/verify_phase2c_v01_outputs.py

Phase 2C verifies the complete Phase 2B output manifest before opening the final test.
It refits only the three Phase-2B-frozen specifications on 1970–2018 and evaluates 2019–2023.
It performs no new model selection, hyperparameter search, threshold tuning, calibration, feature selection, secondary-predictor expansion, or scope reclassification.

After a successful Phase 2C run, the 2019–2023 primary final test is considered consumed. Exact deterministic rebuilds for verification are allowed, but the observed test results may not be used to redefine the primary model specifications. Later changes must be labeled sensitivity/robustness/exploratory analyses.
