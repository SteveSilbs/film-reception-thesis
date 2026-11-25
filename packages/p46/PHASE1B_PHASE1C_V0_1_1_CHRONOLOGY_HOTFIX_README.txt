Phase 1B / Phase 1C v0.1.1 chronology hotfix

Reason
------
The original Phase 1B v0.1 treated TMDB's first documented U.S. type-2/type-3 theatrical date as the modeling chronology. The Phase 1C preflight exposed three records outside the frozen 1970-2023 split window: Battle Royale (TMDB 2025 rerelease), Pom Poko (TMDB 2024 rerelease), and This Man Must Die (TMDB 1969).

Correction
----------
The canonical analysis chronology is now Rotten Tomatoes releaseDateTheaters carried through Phase 1A. This is the same date field used to construct the Phase 0 study cohort and is bounded by the April 12, 2023 source snapshot. TMDB U.S. theatrical dates remain scope evidence and release-pattern evidence, but no longer determine release-year/month/day predictors, person age at release, corpus-relative prior-credit ordering, or temporal train/validation/test assignment.

The Phase 1C builder also enforces an explicit 1970-01-01 through 2023-04-12 modeling-date invariant.

Required rebuild order
----------------------
1. python -m pytest -q
2. python scripts/build_phase1b_features_v01.py
3. python scripts/verify_phase1b_v01_outputs.py
4. python scripts/build_phase1c_design_preflight_v01.py
5. python scripts/verify_phase1c_v01_outputs.py

Do not use the pre-hotfix Phase 1B v0.1 outputs for model fitting.
