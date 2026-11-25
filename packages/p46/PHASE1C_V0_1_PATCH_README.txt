Phase 1C v0.1 — Modeling Design & Temporal-Split Preflight

This patch closes Phase 1B v0.1 and freezes the experimental design before fitting models.

Run:
  python -m pytest -q
  python scripts/build_phase1c_design_preflight_v01.py
  python scripts/verify_phase1c_v01_outputs.py

No external downloads or API credentials are required.

The builder verifies the Phase 1B feature artifacts and canonical Phase 0 outcome artifact against their existing SHA-256 manifests before proceeding.

Frozen preferred temporal split:
  train      1970-2014
  validation 2015-2018
  test       2019-2023

The preferred split is accepted only if it passes the predeclared sample/class-support criteria. The script does not silently select an alternative. No models are fitted in Phase 1C.
