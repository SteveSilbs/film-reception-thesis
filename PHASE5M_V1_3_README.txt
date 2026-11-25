PHASE 5M v1.3 — BOUNDED-PROPENSITY IPCW DESIGN FREEZE
======================================================

Why this branch is necessary
----------------------------
Phase 5M v1.2 executed exactly as frozen and verified successfully.

However, its own predeclared diagnostic rule fired in every role/source cell:
the fixed-effect LINEAR probability continuation model produced enough
out-of-range denominator predictions that 22%-53% of rows required clipping to
the [0.01, 0.99] interval.

At the same time, the resulting stabilized weights were extremely close to 1:

    Actor:   p01 ~0.994-0.995, p99 ~1.006
    Director p01 ~0.952-0.968, p99 ~1.039-1.054
    Writer:  p01 ~0.945-0.957, p99 ~1.053-1.062

and weighted-minus-unweighted novice coefficients barely changed.

That does NOT invalidate the fact established in Phase 5M v1.0 that reception
predicts future continuation.

It means the v1.2 FE-LPM was a poor probability model for weighting, especially
for the high-prevalence actor continuation endpoint.

Therefore the correct interpretation of v1.2 is:

    validly executed but diagnostically limited / weakly informative as an
    inverse-probability correction.

The near-zero coefficient changes should NOT be promoted to evidence that
survivorship selection is substantively irrelevant.

Timing disclosure
-----------------
v1.3 is designed AFTER observing v1.2.

It is a post-result MODEL-FORM robustness branch.

It is authorized by the PREDECLARED v1.2 denominator-clipping diagnostic,
not by whether the v1.2 weighted coefficients moved in a desired direction.

No bounded propensity model is fitted in v1.3.

Bounded model frozen for v1.4
-----------------------------
Use sparse L2-penalized logistic regression:

    sklearn.linear_model.LogisticRegression

with:
    solver = saga
    max_iter = 10,000
    tolerance = 1e-8
    fit_intercept = True

Sparse one-hot nuisance effects:
    creator
    prior release year

DENOMINATOR
    prior ContinueWithin5Y
        ~ prior-year mean same-source ReceptionZ
        + prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + creator one-hot effects
        + year one-hot effects

NUMERATOR
    same, excluding ReceptionZ

No inferential claim is made from propensity coefficients.

Why ridge logistic?
-------------------
Logistic prediction is bounded in (0,1), so it cannot create the out-of-range
probabilities that forced the v1.2 FE-LPM clipping.

Creator/year fixed effects can be quasi-separated because continuation is very
common. L2 regularization keeps those nuisance coefficients finite.

Primary penalty:
    C = 1.0

Frozen penalty sensitivities:
    C = 0.1
    C = 10.0

The same C is used for numerator and denominator in a run.

These penalty values are NOT tuned against the reception trajectory result.

Weights
-------
For observed continuers:

    stabilized weight = P_numerator / P_denominator

Only numerical clipping is allowed:
    1e-6 to 1 - 1e-6

Primary truncation:
    1st / 99th percentiles

Sensitivity truncation:
    5th / 95th percentiles

Weights remain one-step lagged and non-cumulative.

Positivity interpretation
-------------------------
A denominator continuation probability near ONE is not itself a positivity
problem when weighting observed continuers.

The dangerous region is probability near ZERO, because inverse weights explode.

Therefore v1.4 diagnostics focus on:
    denominator P < .05
    weight p99 > 10
    effective sample size <50%

rather than flagging high continuation probabilities simply for being high.

Trajectory model
----------------
Use EXACTLY the same v1.2 target rows and estimand:

    current ReceptionZ
        ~ Novice
        + Veteran
        + current AgeBand
        + Creator FE
        + ReleaseYear FE

with two-way creator/film clustered covariance.

Required comparisons:
    v1.2 unweighted same-target estimate
    v1.2 FE-LPM IPCW estimate
    v1.4 logistic IPCW C=1
    v1.4 logistic IPCW C=.1
    v1.4 logistic IPCW C=10

The C=1 primary novice estimates form a six-test BH family.

C=.1 and C=10 are model-form sensitivities.

Interpretation boundary
-----------------------
Even successful bounded weights do not turn this into causal identification.

This remains:
    a one-step lagged survivorship sensitivity.

It is not:
    a full marginal structural model,
    proof that selection has been completely removed,
    proof that experience causes reception changes.

For actors, Rotten Tomatoes scores remain FILM reception, not individual acting
quality, and continuation remains another IMDb principal movie acting credit.

Run
---
    python scripts/build_phase5m_bounded_ipcw_freeze_v13.py
    python -m pytest tests/test_phase5m_v13.py -q
    python scripts/verify_phase5m_v13_outputs.py
