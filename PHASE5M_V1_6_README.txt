PHASE 5M v1.6 — COMPLETE-WINDOW DEBUT-COHORT REPLICATION
=========================================================

Purpose
-------
Phase 5M v1.5 froze a cleaner career-window replication before reopening
reception outcomes.

The central concern is administrative career-window truncation:

- The DMC reception universe begins in 1970, so creators whose true role-
  specific careers began earlier may enter the panel only after their genuine
  novice stage.

- Very recent debuts may not have enough follow-up time before the 2023 source
  boundary to progress into established professional experience.

v1.6 executes the predeclared complete-window replication.

Primary mature-window sample
----------------------------
Exactly the Phase 5M v1.5 flag:

    reconstructed role-specific debut 1970-2008
    Phase 5L primary support
    >=8 unique DMC films
    >=2 novice-stage DMC films
    >=2 established-stage DMC films

The 2008 ceiling gives 15 calendar years between debut and the 2023
administrative source boundary.

This reduces obvious right-edge truncation; it does not imply that every
creator contributes a complete 15-year observed career.

Primary model
-------------
For each role x raw reception source:

    Reception
        ~ Novice
        + Veteran
        + chronological 5-year AgeBand indicators
        + Creator FE
        + ReleaseYear FE

Reference:
    Established

Outcomes:
    critic_score
    audience_score

SEs:
    two-way clustered by creator and film

Focal coefficient:
    Novice - Established

Multiplicity:
    Benjamini-Hochberg across the six role x outcome novice coefficients.

Primary interpretation
----------------------
A positive focal coefficient means that, within the mature-window creator
sample and conditional on broad chronological-age band, novice-stage films have
higher film reception than established-stage films from the same creator.

This remains observational.

Release-year-standardized sensitivity
-------------------------------------
Repeat the exact mature-window model using:

    critic_score_year_z
    audience_score_year_z

The six novice coefficients form a separate BH family.

Broader post-1970 debut sensitivity
-----------------------------------
Repeat the raw-score model using the frozen broader sample:

    reconstructed role-specific debut >=1970
    >=5 unique DMC films
    >=1 novice film
    >=1 established film

This relaxes the mature-follow-up requirement while still excluding creators
whose reconstructed careers began before the DMC reception era.

Again:
    BH across six novice coefficients.

Debut-cohort descriptive replication
-------------------------------------
Within the mature-window sample, use only the strata that Phase 5M v1.5
declared sufficiently supported:

    1970-1979
    1980-1989
    1990-1999
    2000-2008

For each supported role/cohort and raw reception source, fit the same FE model
and report the novice coefficient with its creator/film clustered interval.

These cohort estimates are DESCRIPTIVE.

There is no cohort-specific multiplicity family and no formal significance
claim is authorized from individual cohort p-values.

Why this matters
----------------
If positive novice-stage reception persists in the mature post-1970-debut
sample, the pattern becomes harder to attribute to:

    missing pre-1970 reception histories,
    creators joining the panel after their actual novice period,
    or very recent cohorts without enough time to become established.

If the result disappears, career-window composition becomes a plausible
explanation for part of the earlier Phase 5M signal.

Interpretation boundary
-----------------------
This branch does NOT eliminate:

    selective project choice,
    genre/franchise/collaborator changes,
    unmeasured cohort differences,
    all right truncation,
    all survivorship mechanisms,
    causal confounding.

Phase 5M v1.0-v1.4 separately addressed measured one-step selective
continuation.

For actors:
    IMDb title.principals remains a principal-credit source,
    and Rotten Tomatoes film reception does not measure individual acting quality.

Run
---
    python scripts/build_phase5m_complete_window_replication_v16.py
    python -m pytest tests/test_phase5m_v16.py -q
    python scripts/verify_phase5m_v16_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v16_mature_window_primary_coefficients.csv
    reports/phase5m/phase5m_v16_mature_window_year_z_coefficients.csv
    reports/phase5m/phase5m_v16_left_truncation_clean_coefficients.csv
    reports/phase5m/phase5m_v16_debut_cohort_descriptive_coefficients.csv
    reports/phase5m/phase5m_v16_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v16_mature_window_primary_forest.png
    reports/figures/phase5m/phase5m_v16_mature_window_year_z_forest.png
    reports/figures/phase5m/phase5m_v16_left_truncation_clean_forest.png
    reports/figures/phase5m/phase5m_v16_debut_cohort_descriptive_forest.png
