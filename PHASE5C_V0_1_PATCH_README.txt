Phase 5C v0.1 patch
====================

Purpose
-------
Implements the frozen temporal Model V2 candidate competition authorized after Phase 5B.

Files added
-----------
- src/dmc_thesis/phase5c.py
- scripts/build_phase5c_candidate_model_competition_v01.py
- scripts/verify_phase5c_v01_outputs.py
- tests/test_phase5c.py
- docs/phase5c_candidate_model_competition_v0_1.md
- PHASE5C_V0_1_PATCH_README.txt

File modified
-------------
- config/project.yaml

Execution
---------
From the repository root with the existing .venv active:

python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase5a_v01_outputs.py
python scripts/verify_phase5b_v01_outputs.py
python scripts/build_phase5c_candidate_model_competition_v01.py
python scripts/verify_phase5c_v01_outputs.py

Important
---------
The canonical Phase 1B/1C processed Parquet handoffs and locally generated Phase 5B outputs must already be present. They are intentionally not included in this patch archive.

Phase 5C does not read 2019-2023 for candidate selection and does not execute the Reception & Divisiveness Atlas.
