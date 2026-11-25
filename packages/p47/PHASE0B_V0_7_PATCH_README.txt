Phase 0B v0.7 — Provisional U.S.-Theatrical Feature Scope

Purpose:
Continue using the current corpus without waiting for all v0.6 manual identity reviews.
The stage preserves all 16,492 Phase 0 films, uses currently accepted identities, incorporates any completed valid v0.6 manual accepts, and keeps pending/unresolved titles available for later correction.

Run in order:
1. python -m pytest -q
2. python scripts/build_phase0b_provisional_scope_bridge_v07.py
3. Create a TMDB API Read Access Token and put this line in repository .env:
   TMDB_API_READ_TOKEN=YOUR_TOKEN_HERE
4. Optional small API test:
   python scripts/fetch_phase0b_tmdb_us_release_evidence_v07.py --limit 25
5. Continue/resume full capture:
   python scripts/fetch_phase0b_tmdb_us_release_evidence_v07.py
6. python scripts/build_phase0b_provisional_us_scope_v07.py

Important:
- .env is already Git-ignored. Never commit/share the TMDB token.
- The TMDB capture is resumable; cached IMDb IDs are skipped on later runs.
- TMDB release type 2 = limited theatrical; type 3 = theatrical.
- Absence of type 2/3 evidence is a review state, NOT a final exclusion.
- v0.7 scope is provisional. Later v0.6 manual decisions can be merged by rerunning v0.7.
- Target scores are not used to determine identity or scope.
