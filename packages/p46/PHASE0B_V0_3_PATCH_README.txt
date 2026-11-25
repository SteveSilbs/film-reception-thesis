PHASE 0B v0.3 — IMDb second-pass identity resolution

1. Extract this ZIP.
2. Copy all extracted files/folders into your existing repository root:
   C:\Users\steph\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis
3. Choose "Replace the files in the destination" when Windows asks.
4. Do NOT delete .venv, data, or reports.
5. In PowerShell, activate the environment if needed:
   .venv\Scripts\Activate.ps1
6. Run tests:
   python -m pytest -q
7. Download and hash the IMDb AKA snapshot:
   python scripts/download_phase0b_imdb_akas.py
8. Build second-pass candidates (this scans the large IMDb files and can take time):
   python scripts/build_phase0b_imdb_second_pass_candidates.py
9. Resolve the second pass:
   python scripts/resolve_phase0b_imdb_second_pass.py
10. Send the final PowerShell output back to ChatGPT before manual review.

Scientific safeguards:
- v0.2 accepted IMDb IDs are frozen.
- target scores are prohibited.
- ±2-year candidates are never auto-accepted.
- article-stripped-only matches are never auto-accepted.
- IMDb AKA region=US is identity evidence only, not U.S.-theatrical evidence.
