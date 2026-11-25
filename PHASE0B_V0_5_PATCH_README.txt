Phase 0B v0.5 — Cast-Assisted Disambiguation & Manual-Review Triage
===================================================================

Apply this patch over the existing Phase 0B v0.4 repository.
Do not delete .venv, data/, or reports/.

Important methodological note
-----------------------------
The pinned Rotten Tomatoes movie source has no cast field. Therefore IMDb
principal cast cannot be used as automatic cross-source match evidence. v0.5
uses IMDb title.principals cast names to make human review faster and more
informative. Additional automatic matches, if any, come only from strict
writer-based residual recovery plus title/year/runtime identity evidence.

Run in order
------------
1. .venv\Scripts\Activate.ps1
2. python -m pytest -q
3. python scripts/download_phase0b_imdb_principals.py
4. python scripts/build_phase0b_imdb_cast_triage_candidates.py
5. python scripts/resolve_phase0b_imdb_cast_triage.py

Key output
----------
reports/phase0b/phase0b_imdb_manual_review_triage_v05.csv

This is the prioritized one-row-per-film manual review worksheet. Blank fields
manual_decision, manual_imdb_id, and manual_notes are intentionally provided for
human adjudication.
