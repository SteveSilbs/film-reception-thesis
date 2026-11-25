PHASE 1B v0.1 — FEATURE ENGINEERING & PREDICTOR ELIGIBILITY REVIEW

Purpose:
- Close Phase 1A v0.1 as the verified metadata handoff.
- Build target-free predictor candidates for the 13,180-film provisional corpus.
- Produce a conservative core predictor matrix.
- Create a formal predictor eligibility registry.
- Add temporally safe corpus-relative career-history features.
- Keep target/post-release fields quarantined.

Run:
  python -m pytest -q
  python scripts/build_phase1b_features_v01.py
  python scripts/verify_phase1b_v01_outputs.py

Important:
- No new API key/download is required.
- The build verifies the existing Phase 1A v0.1 output-hash manifest before use.
- Critic/audience targets are not read or used.
- Distributor/language rare-level grouping is NOT learned globally; it is deferred to later training folds.
- Career experience means prior films in this provisional thesis corpus, not complete industry filmographies.
- Phase 0B scope is not reclassified.

See docs/phase1b_feature_engineering_v0_1.md.
