Phase 3A v0.1.1 guard hotfix

Problem fixed
-------------
Phase 3A v0.1 checked a non-existent Phase 2C compliance key:
  primary_model_specifications_locked_after_final_test

The actual Phase 2C v0.1 compliance artifact correctly writes:
  primary_model_specifications_remain_locked_after_test

The old check therefore stopped every valid Phase 3A build before any diagnostics were created.

Scope
-----
- Fixes only the Phase 2C -> Phase 3A lock-schema validation.
- Adds regression tests against the exact Phase 2C v0.1 schema.
- Does NOT modify Phase 2C reports, hashes, predictions, metrics, or models.
- Does NOT require any Phase 2C rebuild.
- Phase 3A output filenames remain v01 because no successful Phase 3A v0.1 outputs existed before this hotfix.

Run
---
python -m pytest -q
python scripts/verify_phase2c_v01_outputs.py
python scripts/build_phase3a_interpretive_diagnostics_v01.py
python scripts/verify_phase3a_v01_outputs.py
