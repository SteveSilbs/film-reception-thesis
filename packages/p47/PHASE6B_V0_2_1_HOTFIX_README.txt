PHASE 6B v0.2.1 — FROZEN REVIEW-TEXT AVAILABILITY HOTFIX

Purpose
-------
Correct the Phase 6B v0.2 runtime assumption that all 120 review IDs frozen without reading reviewText must necessarily contain codable prose. A frozen ID with missing/empty source prose is now retained as unavailable rather than causing the build to abort. No post-freeze replacement review is selected.

Methodological rule
-------------------
- the original 120 review IDs remain the frozen quote universe;
- codable frozen IDs become blinded coding units;
- unavailable frozen IDs are recorded explicitly with a mechanical reason;
- no unavailable frozen ID may be replaced by another review;
- conflicting nonempty text for a repeated frozen review ID remains fatal;
- the verifier requires codable + unavailable = 120;
- the reliability subset similarly uses only codable members of its frozen 24 IDs;
- no V1/V2, Phase 6A/6A-R, pair sample, codebook, or hypothesis changes occur.

Expected local result for the reported edge case
------------------------------------------------
Review ID 111148 should be recorded as unavailable if the pinned raw archive contains no nonempty reviewText for that ID. The primary packet should contain 119 codable rows and zero replacement reviews. The frozen design remains 120 selected IDs.

Recommended sequence
--------------------
python -m pytest -q
python scripts/verify_phase6b_v01_design_outputs.py
python scripts/build_phase6b_blinded_close_reading_packet_v02.py
python scripts/verify_phase6b_v02_packet_outputs.py

After PASS, code only the rows actually present in:
data/interim/phase6b_v02/phase6b_v02_primary_blinded_coding_packet.csv

Do not open either SEALED key.
