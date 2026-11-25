Phase 0B v0.8.2 — Audit Corrections, Genre Repair & Identity Override

This patch is applied on top of v0.8.1.

It:
1. repairs the v0.8 genre diagnostic by attaching canonical Phase 0 genres_raw by film_id;
2. adds an explicit, auditable identity-correction ledger instead of rewriting frozen v0.7 IDs;
3. corrects RT reset_2017 from historical tt5342650 to effective tt5419742;
4. refreshes IMDb/TMDB evidence only for corrected IDs;
5. reapplies the unchanged v0.7 feature/U.S.-theatrical rule only to corrected rows;
6. guarantees that non-overridden v0.7 scope decisions do not change;
7. regenerates selection diagnostics and deterministic hashes under v0.8.2 filenames.

Run:
  python -m pytest -q
  python scripts/fetch_phase0b_v082_override_tmdb_evidence.py
  python scripts/build_phase0b_scope_audit_v082.py
  python scripts/verify_phase0b_v082_outputs.py

Do not edit or replace historical v0.7 identity columns manually.
Do not place the TMDB API token in Git; continue using the existing Git-ignored .env file.
