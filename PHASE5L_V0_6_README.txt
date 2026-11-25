PHASE 5L v0.6 — FINAL CREATOR-AGE EVIDENCE SYNTHESIS
=====================================================

Purpose
-------
Close the creator-age branch without adding another exploratory model.

This phase:
- verifies the frozen v0.3, v0.4, and v0.5 output hashes;
- combines their multiplicity-adjusted results into one evidence matrix;
- explicitly separates chronological-age evidence from career-age evidence;
- creates a thesis results registry and two summary figures;
- fits ZERO new models;
- runs ZERO new hypothesis tests.

Core interpretive distinction
-----------------------------
The Phase 5L evidence does not justify a blanket statement that biological youth
causes better creative performance.

The strongest general pattern is:
1. personal-best films occur earlier than each creator's own observed opportunity
   distribution predicts;
2. average chronological-age effects are modest and role-specific;
3. early-career advantages appear in several role/outcome combinations;
4. therefore "earlier professional trajectory" is generally more defensible than
   "biological youth" as the broad interpretation.

For actors, Rotten Tomatoes film reception is not a direct measure of acting
performance quality.

Run
---
    python scripts/build_phase5l_creator_age_closeout_v06.py
    python -m pytest tests/test_phase5l_v06.py -q
    python scripts/verify_phase5l_v06_outputs.py

Key outputs
-----------
    reports/phase5l/phase5l_v06_evidence_matrix.csv
    reports/phase5l/phase5l_v06_role_conclusions.csv
    reports/phase5l/phase5l_v06_thesis_results_registry.csv
    reports/phase5l/phase5l_v06_summary.json
    reports/figures/phase5l/phase5l_v06_personal_best_age_shift.png
    reports/figures/phase5l/phase5l_v06_chronological_vs_career_stage.png

No Phase 5K files are modified.
