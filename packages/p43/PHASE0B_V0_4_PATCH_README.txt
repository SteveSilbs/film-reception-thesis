Phase 0B v0.4 — Crew-Assisted IMDb Disambiguation & Residual Recovery

Copy the contents of this patch into the root of your existing
`dmc-film-reception-thesis` repository and replace files when Windows asks.
Do not delete `.venv`, `data`, or existing reports.

Then run, in order:

  .venv\Scripts\Activate.ps1
  python -m pytest -q
  python scripts/download_phase0b_imdb_crew_names.py
  python scripts/build_phase0b_imdb_crew_residual_candidates.py
  python scripts/resolve_phase0b_imdb_crew_residual.py

v0.4 freezes all IMDb IDs accepted through v0.3 and uses director/writer evidence only
for identity resolution. Target/outcome columns are prohibited from linkage.
