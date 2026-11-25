PHASE 5G v0.1 — TIER 2 TEMPORAL SCORE & GENRE-EVOLUTION SIGNAL HUNT

Purpose
-------
Adds a descriptive longitudinal analysis over the frozen 13,180-film U.S.-theatrical universe:
- critic/audience mean and median RT score trends by year and decade;
- trailing five-year direct film-weighted reception trends;
- audience-minus-critic gap trends;
- mutually exclusive RT primary-genre composition by decade;
- 1970s-to-2010s genre market-share change;
- Western/Musical/Crime focus tables and figures, with Crime explicitly NOT treated as a Gangster-specific category.

Files in this patch
-------------------
PHASE5G_V0_1_PATCH_README.txt
config/project.yaml
docs/phase5g_tier2_temporal_score_genre_signal_hunt_v0_1.md
scripts/build_phase5g_tier2_temporal_genre_signal_hunt_v01.py
scripts/verify_phase5g_v01_outputs.py
src/dmc_thesis/phase5g.py
tests/test_phase5g.py

Methodological boundaries
-------------------------
- Reuses the frozen 13,180-film Phase 1A/1C population.
- Verifies Phase 1A, Phase 1C, and Phase 5F output hashes before execution.
- Uses exactly one RT primary genre per film for composition shares.
- Marks 2023 and the 2020s as partial through the April 12, 2023 snapshot.
- Uses 1970s through 2010s for complete-decade change comparisons.
- Does not relabel Crime as Gangster.
- Performs zero estimator fits and zero model selection.
- Does not modify Model V1/V2 or reopen Phase 5 development.
- Makes no causal claims.

Local run
---------
python -m pytest -q
python scripts/verify_phase5f_v01_outputs.py
python scripts/build_phase5g_tier2_temporal_genre_signal_hunt_v01.py
python scripts/verify_phase5g_v01_outputs.py
