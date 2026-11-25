PHASE 5M v0.3 — PRIOR-MOVIE EXPERIENCE CLOCK + CROSS-CLOCK DESIGN FREEZE
========================================================================

Why this phase exists
---------------------
Phase 5M v0.2 examined creators who did not begin their qualifying movie-role
career until age >=35. All six primary early-vs-middle point estimates were
positive, but none survived the predeclared six-test BH correction.

That result is suggestive, not decisive.

Elapsed career years still advance one-for-one with chronological age within a
creator. The next stronger professional clock is therefore accumulated ROLE-
SPECIFIC MOVIE EXPERIENCE: how many qualifying films had the creator already
completed before the current DMC release year.

This v0.3 reconstruction is OUTCOME BLIND.

Experience definition
---------------------
For each DMC person x film x role row:

    prior qualifying movie credits =
        number of unique IMDb titleType=="movie" credits in the same role
        whose IMDb startYear is STRICTLY EARLIER than the DMC release year

Same-calendar-year credits are counted separately and never arbitrarily ordered.

Role sources:
- actor: IMDb title.principals actor/actress categories
- director: IMDb title.crew directors
- writer: IMDb title.crew writers

Actor limitation:
title.principals is a principal-credit table, not a complete acting filmography.
Actor experience therefore means accumulated PRINCIPAL movie acting credits.

Frozen experience stages
------------------------
Novice:
    0-4 prior qualifying movies

Established:
    5-14 prior qualifying movies

Veteran:
    15+ prior qualifying movies

The focal future contrast is NOVICE versus ESTABLISHED.

Why this helps distinguish career trajectory from biological age
----------------------------------------------------------------
Two creators can be the same chronological age but have radically different
numbers of prior films because they entered at different ages and worked at
different rates. Prior-film experience is therefore not mechanically equal to
chronological age.

Frozen Phase 5M v0.4 primary model
----------------------------------
For each role x critic/audience outcome:

    reception ~ experience stage
              + creator FE
              + release-year FE
              + five-year chronological-age-band FE

with two-way clustered standard errors by creator and film.

Focal contrast:
    novice (0-4 prior movies) vs established (5-14)

The chronological-age-band FE is a nuisance adjustment; no age-band coefficient
will be given a causal biological-aging interpretation.

Secondary joint model
---------------------
Estimate experience stage and reconstructed true-career-year stage together:

    reception ~ experience stage
              + true-career stage
              + creator FE
              + release-year FE
              + age-band FE

If experience stage remains informative after controlling true career years,
that favors a cumulative-work / professional-position mechanism over simple
elapsed-time aging.

Late-starter sensitivity
------------------------
Repeat the novice-vs-established comparison among reconstructed debut age >=35
creators if the v0.3 outcome-blind support threshold is met.

Strong local same-age-band sensitivity
--------------------------------------
A particularly demanding sensitivity will use only creator x five-year
chronological-age-band cells that contain BOTH novice and established films.

That design compares a creator at nearly the same biological age while their
accumulated movie experience crosses the frozen threshold. It is authorized
only if v0.3 finds at least 50 such creator-age-band cells for the role.

Run
---
    python scripts/build_phase5m_experience_clock_freeze_v03.py
    python -m pytest tests/test_phase5m_v03.py -q
    python scripts/verify_phase5m_v03_outputs.py

The IMDb scan will again traverse title.basics, title.principals, and title.crew.

Key outputs
-----------
    reports/phase5m/phase5m_v03_prior_credit_experience_bridge.csv.gz
    reports/phase5m/phase5m_v03_experience_stage_support.csv
    reports/phase5m/phase5m_v03_cross_clock_support.csv
    reports/phase5m/phase5m_v03_creator_age_band_local_support.csv
    reports/phase5m/phase5m_v03_summary.json

No reception outcome is read in this phase.
No Phase 5L or earlier Phase 5M analytical result is modified.
