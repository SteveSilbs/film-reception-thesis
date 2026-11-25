PHASE 5M v1.5 — COMPLETE-WINDOW DEBUT-COHORT REPLICATION DESIGN FREEZE
======================================================================

Why this phase follows v1.4
---------------------------
Phase 5M v1.0 established robust reception-dependent continuation.

Phase 5M v1.2's first FE-LPM IPCW implementation was diagnostically limited
because many fitted continuation probabilities fell outside [0,1].

Phase 5M v1.4 repaired that issue with sparse ridge-logistic propensities.
The bounded C=1 weights had:
    zero positivity/convergence warning cells,
    no denominator probabilities below .05,
    near-complete effective sample size,
    and only very small changes to the novice-vs-established trajectory.

Across C=.1, C=1, and C=10, trajectory estimates were also highly stable.

The measured ONE-STEP continuation mechanism therefore does not appear to
materially explain the novice/established reception contrast on the frozen
lagged target.

The next major structural robustness question is left/right career-window
coverage.

The DMC reception universe begins in 1970. Creators whose true role-specific
careers began before 1970 can enter the reception panel after their actual
novice period. Conversely, very recent debuts may not have enough calendar time
to progress into an established professional stage.

v1.5 freezes a cohort-complete replication before loading reception.

Derived true debut
------------------
The Phase 5M v0.3 bridge already contains reconstructed true-career age:

    true_career_age_years = release_year - reconstructed role-specific debut

Therefore v1.5 derives:

    reconstructed debut year =
        release_year - true_career_age_years

and requires that value to be an integer and exactly constant within every
person-role.

This is an internal consistency recovery of the already-frozen true-debut
clock, not a new identity match.

Primary mature-window sample
----------------------------
Require:
    reconstructed role-specific debut between 1970 and 2008 inclusive;
    Phase 5L primary support;
    >=8 unique DMC films;
    >=2 novice-stage DMC films;
    >=2 established-stage DMC films.

Why 2008?
---------
The source upper boundary is 2023.

A 2008 debut has 15 calendar years of potential follow-up through 2023.

This is not a claim that every creator has a 15-year observed career.
It is an administrative-window restriction intended to reduce the obvious
right-edge problem for creators who have not yet had time to progress.

Broader left-truncation-clean sensitivity
-----------------------------------------
Also freeze a less restrictive sample:

    reconstructed debut >=1970
    >=5 unique DMC films
    >=1 novice film
    >=1 established film

This primarily addresses left truncation while imposing less follow-up support.

Future v1.6 primary model
-------------------------
For each role x raw critic/audience reception outcome, on the mature-window
sample:

    Reception
        ~ Novice
        + Veteran
        + chronological 5-year AgeBand controls
        + Creator FE
        + ReleaseYear FE

Reference:
    Established

SEs:
    two-way clustered by creator and film.

Focal coefficient:
    Novice - Established

Primary multiplicity:
    BH across six role x outcome novice coefficients.

This deliberately mirrors the accumulated-experience trajectory estimand used
earlier, but on a more career-window-complete sample.

Release-year-z sensitivity
--------------------------
Repeat the exact mature-window model using:
    critic_score_year_z
    audience_score_year_z

with a separate six-test BH family.

Broader post-1970 sensitivity
-----------------------------
Repeat the raw-score model on the broader left-truncation-clean sample.

Again:
    separate six-test BH family.

Debut-cohort descriptive replication
-------------------------------------
Within the mature-window primary sample, predefine:

    1970-1979
    1980-1989
    1990-1999
    2000-2008

For a role/cohort stratum with:
    >=30 creators
    >=50 novice rows
    >=50 established rows

v1.6 may report the same cluster-robust novice coefficient descriptively.

No new formal cohort-specific multiplicity family is introduced.
These strata are diagnostic for heterogeneity and temporal replication.

What this addresses
-------------------
If the novice advantage persists among post-1970 true debuts with adequate
follow-up, it becomes harder to attribute the result to:

    missing pre-1970 reception histories,
    creators entering the DMC panel after their true novice stage,
    or very recent cohorts that have not had time to become established.

What this does NOT address
--------------------------
This does not eliminate:
    right truncation completely,
    selective continuation,
    project-selection differences,
    genre/franchise/collaborator changes,
    unmeasured cohort effects,
    causal confounding.

It is a replication under a cleaner observation window.

Actor boundary
--------------
IMDb title.principals remains a principal-credit source rather than an
exhaustive acting filmography.

Rotten Tomatoes film scores remain film reception, not individual acting
performance.

Run
---
    python scripts/build_phase5m_complete_window_freeze_v15.py
    python -m pytest tests/test_phase5m_v15.py -q
    python scripts/verify_phase5m_v15_outputs.py
