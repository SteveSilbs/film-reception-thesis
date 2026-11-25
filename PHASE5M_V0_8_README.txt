PHASE 5M v0.8 — OUT-OF-FOLD CLOCK-ADVANTAGE DECOMPOSITION
==========================================================

Why this follows v0.7
---------------------
Phase 5M v0.7 formally compared three equal-complexity clocks under frozen
film-grouped cross-validation.

Its result is role-specific:
- accumulated experience significantly beats both age and true career years
  for actor critic and actor audience reception;
- director results favor true career years over accumulated experience;
- writer accumulated experience is numerically best but not significantly
  superior after the frozen multiplicity correction;
- true career years do not significantly beat chronological age in any of the
  six secondary comparisons.

The formal superiority conclusion is therefore already fixed by v0.7.

Phase 5M v0.8 does NOT refit those models and does NOT run a new overall clock
competition. It asks where the existing out-of-fold loss differences occur.

Inputs
------
The exact Phase 5M v0.7 out-of-fold predictions and absolute-error columns.

Predictor metadata from the hashed Phase 5M v0.3 bridge:
    experience stage
    chronological age band
    true career stage

No new reception model is fitted.

Primary diagnostic decomposition
--------------------------------
For each role x critic/audience x experience stage:

    Experience ΔMAE vs Age =
        abs_error_experience - abs_error_age

    Experience ΔMAE vs Career =
        abs_error_experience - abs_error_true_career

Stages:
    novice
    established
    veteran

Negative values favor accumulated experience.

Inference:
    two-way clustered by creator + film

Multiplicity:
    18 tests for experience-vs-age are BH corrected together;
    18 tests for experience-vs-career are BH corrected together.

These are subgroup DIAGNOSTICS. They may localize the v0.7 result but may not
upgrade an overall nonsignificant v0.7 cell into a claim of overall clock
superiority.

Secondary descriptive decompositions
------------------------------------
No formal subgroup-significance claim is made from:
    chronological age-band MAEs
    true-career-stage MAEs
    rowwise lowest-error winner shares

Practical significance
----------------------
For each role/outcome, report each clock's held-out MAE improvement relative to
the creator-only baseline:

    100 * (MAE_baseline - MAE_clock) / MAE_baseline

Also report the accumulated-experience incremental gain relative to the amount
of improvement already supplied by age or career-years.

This distinguishes:
    statistically reliable clock ordering
from
    substantive predictive magnitude.

Interpretive boundary
---------------------
The formal overall Phase 5M v0.7 result remains authoritative.

v0.8 can say:
    the actor experience-clock advantage is concentrated mainly in stage X;
    director experience underperformance is concentrated mainly in stage Y.

v0.8 cannot say:
    experience is globally superior for writers because one subgroup is
    significant;
    a subgroup pattern reverses the v0.7 overall conclusion;
    any clock is causal.

Run
---
    python scripts/build_phase5m_oof_decomposition_v08.py
    python -m pytest tests/test_phase5m_v08.py -q
    python scripts/verify_phase5m_v08_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v08_experience_stage_clock_loss_tests.csv
    reports/phase5m/phase5m_v08_practical_significance.csv
    reports/phase5m/phase5m_v08_age_band_clock_metrics.csv
    reports/phase5m/phase5m_v08_true_career_stage_clock_metrics.csv
    reports/phase5m/phase5m_v08_summary.json
