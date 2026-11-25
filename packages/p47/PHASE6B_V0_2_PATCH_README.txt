PHASE 6B v0.2 — BLINDED STRUCTURED CLOSE-READING PACKET

Purpose
-------
Materialize only the 120 review IDs frozen in Phase 6B v0.1 into a private blinded coding packet. This is the first Phase 6B stage permitted to read reviewText. It does not unblind film/reception outcomes and does not perform qualitative result analysis.

Expected release delta
----------------------
- PHASE6B_V0_2_PATCH_README.txt
- config/project.yaml
- docs/phase6b_blinded_close_reading_packet_v0_2.md
- scripts/build_phase6b_blinded_close_reading_packet_v02.py
- scripts/verify_phase6b_v02_packet_outputs.py
- src/dmc_thesis/phase6b_v02.py
- tests/test_phase6b_v02.py

Private local outputs
---------------------
The build writes four Git-ignored files beneath data/interim/phase6b_v02/:
- phase6b_v02_primary_blinded_coding_packet.csv
- phase6b_v02_reliability_recode_packet.csv
- phase6b_v02_SEALED_blind_key_DO_NOT_OPEN.csv
- phase6b_v02_SEALED_recode_key_DO_NOT_OPEN.csv

Do not open either SEALED key before primary coding and reliability recoding have both been locked.

Guardrails
----------
- exactly 120 frozen review IDs;
- exactly 24 frozen reliability-recode IDs;
- no film/title/pair/outcome fields in coding packets;
- no critic/publication identity in coding packets;
- review prose never enters version-controlled reports;
- no quote selection during packet creation/coding;
- zero estimator fits;
- no Model V1/V2 changes;
- no reopening of Phase 5;
- no causal or pre-release predictive claim.

Recommended local sequence
--------------------------
python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase6b_v01_design_outputs.py
python scripts/build_phase6b_blinded_close_reading_packet_v02.py
python scripts/verify_phase6b_v02_packet_outputs.py

After PASS, open only:
data/interim/phase6b_v02/phase6b_v02_primary_blinded_coding_packet.csv

Do NOT open either SEALED key.
