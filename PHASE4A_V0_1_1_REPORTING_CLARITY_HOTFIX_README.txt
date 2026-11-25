PHASE 4A v0.1.1 — REPORTING-CLARITY HOTFIX

Purpose
-------
This is a reporting-only correction to the already-completed Phase 4A v0.1 package. It performs no estimator fits, probability transformations, threshold searches, feature selection, or new hypothesis-driven analyses. Phase 2C remains the authoritative final test.

Exactly four reporting corrections
----------------------------------
1. RQ1 now asks whether target-free film and release metadata distinguish the three reception classes. It no longer labels the entire predictor set “pre-release.”
2. The canonical locked final-performance table and machine-readable results registry now include already-existing Phase 2C secondary metrics from Phase 3A: primary balanced accuracy / accuracy / multiclass log loss; polarization macro-F1 / accuracy / ROC AUC / average precision / log loss / Brier score; regression RMSE / R-squared.
3. Polarization decision statuses are unambiguous: the 0.50 final-test result is official_phase2c_locked_default; the 0.31 transported result is post_primary_validation_selected_transport.
4. The Phase 4A methods/audit status is reporting_freeze_closed.

Files changed
-------------
README.md
config/project.yaml
docs/phase4a_definitive_analysis_package_v0_1.md
scripts/build_phase4a_definitive_analysis_package_v01.py
src/dmc_thesis/phase4a.py
tests/test_phase4a.py

Run
---
python scripts/verify_phase3c_v01_outputs.py
python -m pytest -q
python scripts/build_phase4a_definitive_analysis_package_v01.py
python scripts/verify_phase4a_v01_outputs.py

Expected scientific effect
--------------------------
NONE. The hotfix changes reporting clarity and consolidation only. Rebuilt Phase 4A output hashes will change because the canonical tables/registries are clearer and more complete.
