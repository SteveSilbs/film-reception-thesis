PHASE 5L v0.2 — DESCRIPTIVE CREATOR AGE / RECEPTION ANALYSIS
===========================================================

Purpose
-------
Expose reception outcomes only after the Phase 5L v0.1 creator-age design/support
freeze. This phase describes age/reception patterns for actors, directors, and
writers. It does NOT run the primary within-person fixed-effect models and does
NOT make causal aging claims.

Prerequisite
------------
Phase 5L v0.1 must have been built and verified. The v0.2 builder verifies the
v0.1 output hash manifest before joining reception outcomes.

Primary descriptive outcomes
----------------------------
- Rotten Tomatoes critic score
- Rotten Tomatoes audience score

Secondary descriptive outcomes
-------------------------------
- audience_score - critic_score
- absolute score gap
- release-year standardized critic score
- release-year standardized audience score

Why release-year standardization?
---------------------------------
Raw reception levels can vary across historical periods. For a descriptive,
era-adjusted view, each unique film's score is standardized relative to other
films from the same release year. Standardization occurs BEFORE expanding back
to person-film-role rows so heavily credited films do not distort the annual
reference distribution.

Why creator-balanced profiles?
------------------------------
A raw person-film mean gives more weight to prolific creators. The main v0.2
profile therefore:
1. averages films within each creator x role x age band;
2. then averages those creator-level means equally across creators.

Only creators satisfying the v0.1 frozen primary support rule enter that
creator-balanced profile. The v0.1 support thresholds and age bands are not
modified after outcome exposure.

Important interpretive guardrails
---------------------------------
- Film reception is not a direct measure of an actor's performance quality.
- This phase is descriptive.
- Formal null-hypothesis tests: 0.
- Within-person fixed-effect models: 0.
- Causal claims: 0.
- The age-period-cohort identification problem remains active.
- Phase 5L v0.3 should freeze and run the within-person age-stage models only
  after reviewing v0.2 support, missingness, and curve shapes.

Install
-------
Copy the bundle contents into the repository root, preserving paths.

Run
---
    python scripts/build_phase5l_creator_age_reception_v02.py
    python -m pytest tests/test_phase5l_v02.py -q
    python scripts/verify_phase5l_v02_outputs.py

Review
------
    reports/phase5l/phase5l_v02_outcome_join_audit.json
    reports/phase5l/phase5l_v02_outcome_coverage_by_role_age.csv
    reports/phase5l/phase5l_v02_outcome_coverage_by_role_decade.csv
    reports/phase5l/phase5l_v02_creator_balanced_age_band_profile.csv
    reports/phase5l/phase5l_v02_summary.json
    reports/figures/phase5l/

No Phase 5K files are modified.
