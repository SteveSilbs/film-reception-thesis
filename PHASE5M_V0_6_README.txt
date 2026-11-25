PHASE 5M v0.6 — CROSS-VALIDATED CLOCK-COMPARISON DESIGN FREEZE
===============================================================

Why this phase follows v0.5
---------------------------
Phase 5M v0.5 strongly rejects a simple "novice work is merely more volatile"
explanation:

- novice upper-quartile reception is overrepresented;
- novice lower-quartile reception is underrepresented;
- upper-minus-lower asymmetry is positive and multiplicity-robust for all six
  role x outcome combinations;
- the pattern survives release-year standardization;
- novice dispersion is not generally higher.

The next unresolved question is therefore comparative:

    Which clock organizes reception better?
        1. chronological age
        2. reconstructed elapsed career years
        3. accumulated prior-film experience

Phase 5M v0.6 freezes that comparison BEFORE fitting the new clock models.

No reception outcome is loaded and no reception model is fitted in v0.6.

Frozen comparison population
----------------------------
Use Phase 5M v0.3's predictor bridge.

Require:
    Phase 5L primary support eligibility
    all three clock values present
    >=8 unique DMC films per creator-role
    films distributed across >=3 of the five frozen CV folds

Roles:
    actor
    director
    writer

Future outcomes
---------------
Primary comparison uses the already-defined Phase 5L release-year standardized:
    critic_score_year_z
    audience_score_year_z

This reduces broad calendar-year level and variance differences without adding
release-year FE to the future clock models.

Why no release-year FE in the future v0.7 clock model?
------------------------------------------------------
With creator FE + release-year FE:

    chronological age = release year - birth year
    true career age    = release year - debut year

so unrestricted LINEAR age and career-age terms are exactly collinear with the
fixed effects. That would leave the experience model with more identifiable
degrees of freedom and make a direct model-performance contest structurally
unfair.

Instead, v0.7 will use release-year-standardized outcomes and:
    creator FE + exactly one four-parameter clock basis

All clocks therefore receive identical flexibility.

Film-grouped cross-validation
-----------------------------
Five deterministic folds.

The fold is a SHA-256 hash of:
    fixed salt | film_key

The SAME film is always assigned to the SAME fold across all creators and roles.

This is critical. Actor and writer person-film data repeat a film's same Rotten
Tomatoes outcome across multiple creators. Ordinary row-wise CV could therefore
put one actor from a film in training and another actor from the same film in
test, leaking the exact outcome.

Global film grouping prevents that.

Creators require >=3 distinct folds. Thus whenever one of their films is in the
test fold, the creator still has training films from other folds. The future
creator intercept can therefore be estimated using TRAINING outcomes only.

Equal-complexity clock basis
----------------------------
For each role and each clock, v0.6 freezes a predictor-only continuous
piecewise-linear basis:

    x
    max(x - knot25, 0)
    max(x - knot50, 0)
    max(x - knot75, 0)

Four parameters for EVERY clock.

Before basis construction:
    predictor is clipped to role-specific 1st / 99th percentiles
    predictor is centered at its median
    predictor is scaled by its IQR

Knots and clipping values are calculated from predictor distributions only.
No reception outcome is used to choose them.

Frozen Phase 5M v0.7 models
---------------------------
For each role x critic/audience outcome, fit four competing out-of-fold models:

    BASELINE:
        creator intercept only

    AGE CLOCK:
        creator intercept + f(chronological age)

    CAREER-YEAR CLOCK:
        creator intercept + f(reconstructed true career years)

    EXPERIENCE CLOCK:
        creator intercept + f(prior qualifying movie count)

Creator intercepts are estimated from each training fold only.

Primary metric:
    held-out MAE

Secondary:
    held-out RMSE
    held-out R^2

Formal superiority family
-------------------------
Primary family = 12 planned tests:

    accumulated experience vs chronological age
        3 roles x 2 outcomes = 6

    accumulated experience vs true career year
        3 roles x 2 outcomes = 6

For every held-out person-film row:
    loss difference = experience absolute error - comparator absolute error

Negative values favor accumulated experience.

Inference:
    intercept-only test of loss differences
    two-way cluster-robust covariance by creator + film

Multiplicity:
    Benjamini-Hochberg across all 12 primary superiority tests.

Secondary family:
    true career year vs chronological age
    6 role x outcome tests
    BH corrected separately.

Interpretation
--------------
If accumulated experience produces lower held-out MAE than both age and elapsed
career years, that supports the statement:

    accumulated professional experience organizes reception variation better
    under the frozen model representation.

It does NOT establish:
    experience causes reception to fall;
    biological aging has no effect;
    the winning clock is a causal mechanism;
    film reception measures creator quality;
    actor-associated film reception measures acting performance.

This is a model-comparison claim, not a causal-identification claim.

Run
---
    python scripts/build_phase5m_clock_comparison_freeze_v06.py
    python -m pytest tests/test_phase5m_v06.py -q
    python scripts/verify_phase5m_v06_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v06_clock_comparison_cv_bridge.csv.gz
    reports/phase5m/phase5m_v06_clock_comparison_creator_support.csv
    reports/phase5m/phase5m_v06_clock_comparison_role_support.csv
    reports/phase5m/phase5m_v06_clock_basis_spec.json
    reports/phase5m/phase5m_v06_cv_fold_audit.csv
    reports/phase5m/phase5m_v06_summary.json
