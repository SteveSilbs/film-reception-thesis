PHASE 5K v0.1 — OSCAR ACTING EVENT-STUDY ENRICHMENT / DESIGN FREEZE

Purpose
-------
Prepare an outcome-blind first-acting-Oscar event-study registry before any RT reception comparison is calculated.

New files
---------
PHASE5K_V0_1_PATCH_README.txt
src/dmc_thesis/phase5k.py
scripts/fetch_phase5k_academy_acting_records_v01.py
scripts/build_phase5k_oscar_event_design_freeze_v01.py
scripts/verify_phase5k_v01_outputs.py
tests/test_phase5k.py
docs/phase5k_oscar_acting_event_design_freeze_v0_1.md

Modified
--------
config/project.yaml

Local execution
---------------
1. python -m pytest -q
2. python scripts/fetch_phase5k_academy_acting_records_v01.py
3. python scripts/build_phase5k_oscar_event_design_freeze_v01.py
4. python scripts/verify_phase5k_v01_outputs.py

The fetcher snapshots the official Academy Awards Database. Raw Academy HTML is kept in data/raw/academy/phase5k_v01 and should not be edited manually. The source manifest hashes every page.

If the build reports design_freeze_ready_for_v02 = NO, inspect reports/phase5k/phase5k_v01_identity_manual_review_queue.csv. Do not use Rotten Tomatoes critic/audience scores to adjudicate identities.

Hard guardrails
---------------
- No Phase 1C reception outcomes are loaded in v0.1.
- No pre/post RT reception comparison is performed.
- No estimator model is fit.
- Models V1/V2 remain frozen.
- Phase 5 model development remains closed.
- No causal effect of winning an Oscar is claimed.
