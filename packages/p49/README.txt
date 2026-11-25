DMC U.S.-THEATRICAL MASTER FLAT DATASET BUILDER v0.1

Purpose
-------
Create a single one-row-per-film master dataset for the frozen 13,180-film
U.S.-theatrical corpus spanning 1970-01-01 through 2023-04-12.

Important scope note
--------------------
This is the project's operational U.S.-theatrical marketplace population.
It is NOT a filter for films produced in the United States.

Install
-------
Extract this ZIP into the root of dmc-film-reception-thesis so the script lands at:
  scripts/build_flat_us_theatrical_master_v01.py

Run
---
  python scripts/verify_environment.py
  python scripts/verify_phase5er_v01_outputs.py
  python scripts/build_flat_us_theatrical_master_v01.py

Primary output
--------------
  data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.csv.gz

Typed analytic mirror
---------------------
  data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet

Audit summary
-------------
  reports/master_dataset/dmc_us_theatrical_master_1970_2023-04-12_v01_summary.json

The builder starts from the Phase 1A one-row-per-film metadata backbone, then adds
all uniquely named Phase 0 fields, Phase 1B predictor candidates, Phase 1C outcomes
and split labels, detailed IMDb person links as compact JSON, and genuine TMDb
production companies as flattened list/JSON columns. It asserts exactly 13,180
unique film_id rows and the frozen 1970-01-01..2023-04-12 release-date window.
