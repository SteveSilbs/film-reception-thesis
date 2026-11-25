PHASE 5M v0.7 — FORMAL CROSS-VALIDATED CLOCK COMPARISON
========================================================

Purpose
-------
Phase 5M v0.6 froze a formal, apples-to-apples predictive comparison among:

    1. chronological age
    2. reconstructed true career years
    3. accumulated prior-film experience

before fitting any new clock-comparison reception model.

Phase 5M v0.7 executes that frozen comparison.

Evaluation population
---------------------
Exactly the outcome-blind Phase 5M v0.6 CV bridge.

Creators were pre-required to have:
    >=8 unique DMC films
    films distributed across >=3 of 5 deterministic CV folds

The five folds are grouped by film_key, so the same film's identical Rotten
Tomatoes reception outcome can never appear in both training and test for one
fold merely through different creator rows.

Outcomes
--------
    critic_score_year_z
    audience_score_year_z

These are the pre-existing Phase 5L release-year-standardized outcomes.

Models
------
Each role x outcome x fold estimates:

BASELINE
    creator intercept only

AGE CLOCK
    creator intercept + four-parameter frozen chronological-age basis

TRUE-CAREER CLOCK
    creator intercept + four-parameter frozen reconstructed-career-year basis

EXPERIENCE CLOCK
    creator intercept + four-parameter frozen prior-credit-count basis

All basis clipping, scaling, and knots come directly from the predictor-only
Phase 5M v0.6 freeze.

No clock gets more basis parameters than another.

Creator fixed effects and prediction
------------------------------------
Within the TRAINING portion of each fold:

1. demean outcome and four clock basis columns by creator;
2. estimate the four clock coefficients by OLS;
3. calculate each creator intercept from the training residual mean:

       alpha_i = mean_train(y_i - B_i beta)

4. predict that creator's held-out films using:
       alpha_i(training only) + B_test beta(training only)

No held-out reception outcome enters creator-intercept estimation.

Primary metric
--------------
    held-out MAE

Secondary:
    held-out RMSE
    held-out R^2

Formal superiority tests
------------------------
For each held-out person-film row:

    absolute-error difference =
        abs_error(first clock) - abs_error(second clock)

Negative values favor the first clock.

PRIMARY FAMILY — 12 tests
    accumulated experience vs chronological age
    accumulated experience vs true career year

for:
    3 roles x 2 outcomes

Inference:
    two-way clustered by creator + film

Multiplicity:
    Benjamini-Hochberg across all 12 primary tests.

A comparison is labeled "experience superior" only when:
    mean MAE difference < 0
AND
    BH-adjusted p < .05

SECONDARY FAMILY — 6 tests
    true career year vs chronological age

with separate BH correction.

What this can establish
-----------------------
If accumulated experience has significantly lower held-out MAE than both
chronological age and elapsed career years, the supported statement is:

    accumulated professional experience organizes reception variation better
    under the frozen equal-complexity out-of-sample clock representation.

What this cannot establish
--------------------------
It does NOT prove:
- prior film count causally affects reception;
- biological aging has no effect;
- career progression causes deterioration;
- the better-predicting clock is the causal mechanism;
- Rotten Tomatoes film reception equals intrinsic creator quality;
- actor-associated film reception measures individual acting performance.

Run
---
    python scripts/build_phase5m_clock_comparison_v07.py
    python -m pytest tests/test_phase5m_v07.py -q
    python scripts/verify_phase5m_v07_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v07_aggregate_metrics.csv
    reports/phase5m/phase5m_v07_primary_clock_superiority_tests.csv
    reports/phase5m/phase5m_v07_secondary_clock_tests.csv
    reports/phase5m/phase5m_v07_out_of_fold_predictions.csv.gz
    reports/phase5m/phase5m_v07_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v07_clock_mae_comparison.png
    reports/figures/phase5m/phase5m_v07_experience_superiority_forest.png
