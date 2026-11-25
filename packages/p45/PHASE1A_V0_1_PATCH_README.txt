PHASE 1A v0.1 — PROVISIONAL METADATA ENRICHMENT BASELINE
==========================================================

Purpose
-------
Build the first target-free, one-row-per-film predictor metadata backbone from the
current Phase 0B v0.8.2 provisional in-scope corpus (13,180 films), plus a normalized
IMDb person-credit table for directors, writers, and principal cast/participants.

This release makes NO final thesis-population claim and is rebuildable after later
Phase 0B identity/scope corrections.

Install
-------
Copy the contents of this patch into the repository root and choose Replace when
Windows asks about existing files. Do not delete .venv, .env, data, or reports.

Run
---
1. Tests:
   python -m pytest -q

2. Build Phase 1A baseline:
   python scripts/build_phase1a_metadata_baseline_v01.py

3. Verify outputs:
   python scripts/verify_phase1a_v01_outputs.py

No new API token or download is required. This release reuses the IMDb snapshots
already downloaded for Phase 0B and asserts their SHA-256 hashes.

Leakage policy
--------------
The metadata backbone contains ZERO critic-score, audience-score, score-gap, or
reception-label fields. It also excludes box office, streaming-release date, critic
review-count/support fields, and awards from the baseline predictor table.

Main outputs
------------
data/processed/phase1a_metadata_backbone_v01.parquet
data/processed/phase1a_metadata_backbone_v01.csv.gz
data/processed/phase1a_imdb_person_links_v01.parquet
data/processed/phase1a_imdb_person_links_v01.csv.gz
reports/phase1a/phase1a_v01_summary.json
reports/phase1a/phase1a_v01_field_registry.csv
reports/phase1a/phase1a_v01_quarantined_fields.csv
reports/phase1a/phase1a_v01_missingness.csv
reports/phase1a/phase1a_v01_cross_source_conflict_summary.csv
reports/phase1a/phase1a_v01_cross_source_conflict_queue.csv
reports/phase1a/phase1a_v01_person_role_counts.csv
reports/phase1a/phase1a_v01_output_hashes.json

See docs/phase1a_metadata_baseline_v0_1.md for methodology.
