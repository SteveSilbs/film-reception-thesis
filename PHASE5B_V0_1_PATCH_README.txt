Phase 5B v0.1 — Development-only Statistical and Structural Diagnostics
=======================================================================

Purpose
-------
Implements Phase 5B under the frozen Phase 5A Model V2 design. Phase 5B uses
only the 1970-2018 development population for outcome-aware diagnostics and
performs no M1-M4 Model V2 candidate selection.

Files added
-----------
- src/dmc_thesis/phase5b.py
- scripts/build_phase5b_v2_diagnostics_v01.py
- scripts/verify_phase5b_v01_outputs.py
- tests/test_phase5b.py
- docs/phase5b_v2_development_diagnostics_v0_1.md
- PHASE5B_V0_1_PATCH_README.txt

File modified
-------------
- config/project.yaml (adds phase5b.development_diagnostics_v01 only)

Important local-data requirement
--------------------------------
The Git/ZIP archive does not contain the canonical processed Parquet files.
Run the builder only in the existing thesis checkout where these validated
artifacts are already present:

- data/processed/phase1b_feature_candidates_v01.parquet
- data/processed/phase1c_outcomes_v01.parquet

The builder verifies those files against the frozen Phase 1B/1C output
manifests before analysis.

Frozen analysis boundary
------------------------
- Outcome-aware analysis rows: 1970-2018 only (expected 11,299).
- 2019-2023 analytical rows materialized: 0.
- M1/M2/M3/M4 candidate fits: 0.
- Model V2 candidate selection: NO.
- Diagnostic cross-fit estimator fits: exactly 15, using only the frozen
  Phase 2B V1 HGB specifications (3 tasks x 5 temporal folds).
- Reception & Divisiveness Atlas: NOT executed; remains Phase 5E-R only.

Recommended execution
---------------------
From the repository root in the validated .venv:

python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase5a_v01_outputs.py
python scripts/build_phase5b_v2_diagnostics_v01.py
python scripts/verify_phase5b_v01_outputs.py

Phase 5B is intentionally computationally heavier than Phase 5A because it
runs fold-local association diagnostics, 15 HGB diagnostic fits, interaction
regressions, 1,000-replicate bootstrap analyses, subgroup tests, mixed-effects
eligibility calculations, and five figures.

If Windows raises PermissionError on a rerun, close any Phase 5B CSV/figure
open in Excel, a preview pane, or another program, then rerun the builder.

Expected completion marker
--------------------------
reports/phase5b/phase5b_reports_complete.txt

Submit the PowerShell output plus phase5b_reports_complete.txt (or the full
reports/phase5b folder) for review before beginning Phase 5C.
