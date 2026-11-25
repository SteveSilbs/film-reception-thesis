Phase 0B v0.8.1 hotfix
=======================

Purpose
-------
Fixes the v0.8 integration error:
  ValueError: v0.8 scope audit missing columns: ['audience_score', 'critic_score']

Cause
-----
The v0.7 provisional-scope Parquet intentionally carries scope/identity evidence and
not the Phase 0 target columns. The v0.8 selection-diagnostics layer incorrectly
assumed critic_score and audience_score were already present.

Fix
---
Before v0.8 diagnostics run, the script now loads:
  data/processed/phase0_rt_candidate_cohort.parquet
and attaches critic_score and audience_score by film_id using a strict one-to-one join.

Safeguards
----------
- v0.7 scope flags are copied unchanged.
- film_id must be unique and non-null in both inputs.
- every v0.7 film_id must exist in canonical Phase 0.
- the join may not change row count.
- target columns may not be missing after the join.
- if target columns already exist, they must agree exactly with canonical Phase 0.
- targets remain post-scope diagnostics only and cannot define inclusion.
- both input Parquet hashes are written into the v0.8 audit summary.

After copying the hotfix files into the repository, run:
  python -m pytest -q
  python scripts/build_phase0b_scope_audit_v08.py
  python scripts/verify_phase0b_v08_outputs.py
