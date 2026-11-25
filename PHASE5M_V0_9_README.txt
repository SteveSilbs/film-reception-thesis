PHASE 5M v0.9 — SELECTIVE-CONTINUATION / SURVIVORSHIP DESIGN FREEZE
===================================================================

Why this phase follows v0.8
---------------------------
Phase 5M v0.7 found a small but multiplicity-robust out-of-fold advantage for
the accumulated-experience clock among actors. Phase 5M v0.8 localized that
advantage primarily to NOVICE actor observations.

The next major threat to interpretation is selective career continuation:

    creators with weaker-received films may be less likely to produce another
    qualifying movie, causing later-career samples to contain selectively
    stronger survivors.

If so, observed middle/late-career reception can be biased upward relative to
the creators who began the career, potentially attenuating apparent decline or
otherwise distorting creator-life-cycle comparisons.

Phase 5M v0.9 constructs and freezes this test BEFORE reception is joined to the
continuation outcome.

IMPORTANT terminology
---------------------
This is RECEPTION-BLIND, not completely outcome-blind.

v0.9 observes the continuation outcome by definition, but it does NOT load
critic/audience reception and fits ZERO reception-continuation models.

Continuation source
-------------------
Use the Phase 5M v0.3 full frozen IMDb role-specific qualifying MOVIE credit-year
history.

For each DMC index film, identify the first qualifying same-role movie-credit
calendar year STRICTLY AFTER the index film's release year.

Same-year credits are not ordered. A second credit in the same calendar year is
therefore NOT treated as future continuation.

Actor limitation:
IMDb title.principals is a principal-credit table. Actor continuation therefore
means another principal movie acting credit, not exhaustive acting employment.

Primary continuation outcome
----------------------------
    continue_within_5y = 1

if the creator has at least one qualifying same-role IMDb movie credit in
calendar years 1 through 5 after the index film.

Because the frozen source is capped at 2023, the 5-year primary sample includes
only index films released through 2018.

Films from 2019 onward are right-censored for the 5-year outcome and are NOT
coded as non-continuation.

Three-year sensitivity
----------------------
    continue_within_3y

using index films through 2020.

Future Phase 5M v1.0 primary model
----------------------------------
For each role x reception source:

    ContinueWithin5Years
        ~ current-film release-year-standardized reception
        + experience-stage indicators
        + creator FE
        + release-year FE

Estimator:
    linear probability model

Covariance:
    two-way clustered by creator and film

Focal estimand:
    percentage-point change in 5-year continuation probability associated with
    a 1-SD higher current-film reception score within creator.

Six focal coefficients:
    actor critic
    actor audience
    director critic
    director audience
    writer critic
    writer audience

Multiplicity:
    Benjamini-Hochberg across all six.

Why creator FE?
---------------
The central selection question is within creator:

    after one of this creator's better-received films, are they more likely to
    appear in another qualifying movie within five years than after one of
    their own weaker-received films?

Creator FE remove stable differences in reputation, talent, productivity, etc.

Release-year FE absorb period-specific differences in continuation opportunity.

Frozen sensitivities
--------------------
1. Three-year continuation horizon.

2. Five-year model + five-year chronological age-band indicators.

3. Five-year model + reconstructed true-career-stage indicators.

4. Reception x professional-experience-stage interactions:
       reception
       reception x novice
       reception x veteran
       experience stage
       creator FE
       release-year FE

The interaction analysis asks whether reception-dependent continuation is
strongest in novice, established, or veteran professional stages.

Interpretation
--------------
A positive reception coefficient means:

    better-received films are associated with greater subsequent qualifying
    movie continuation probability within creator.

This is evidence for SELECTIVE CONTINUATION.

It does NOT mean:
- reception causally causes future work;
- a creator retired when no next qualifying movie appears;
- the creator left the entertainment industry;
- no other forms of work occurred;
- actor-associated film reception measures acting quality.

Why this matters for Phase 5L/5M
--------------------------------
If stronger reception materially predicts continuation, then later-career
samples are selected on prior/current reception.

That would imply that ordinary observed late-career trajectories may be
partially "protected" by survivorship: lower-reception creators disappear from
the qualifying-film risk set.

Under the frozen protocol, a subsequent IPCW sensitivity is authorized ONLY if
at least one primary reception-continuation coefficient survives FDR. IPCW
itself must receive a separate design freeze before execution.

Run
---
    python scripts/build_phase5m_continuation_freeze_v09.py
    python -m pytest tests/test_phase5m_v09.py -q
    python scripts/verify_phase5m_v09_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v09_continuation_bridge.csv.gz
    reports/phase5m/phase5m_v09_continuation_support_audit.csv
    reports/phase5m/phase5m_v09_continuation_event_rates_by_stage.csv
    reports/phase5m/phase5m_v09_right_censoring_audit.csv
    reports/phase5m/phase5m_v09_summary.json
