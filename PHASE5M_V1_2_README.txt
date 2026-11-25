PHASE 5M v1.2 — ONE-STEP LAGGED IPCW SURVIVORSHIP SENSITIVITY
===============================================================

Purpose
-------
Phase 5M v1.0 established that better-received films are associated with a
higher probability of subsequent qualifying same-role movie continuation.

Phase 5M v1.1 then froze a temporally coherent survivorship sensitivity before
any selection weight was estimated.

v1.2 executes that freeze.

It is deliberately a ONE-STEP LAGGED continuation-weighting sensitivity, not a
full marginal structural survival model.

Selection model
---------------
One row per:
    creator x role x prior DMC calendar year

The prior year must be <=2018 so its five-year continuation outcome is fully
observed.

For each role and critic/audience source, fit:

DENOMINATOR
    Prior ContinueWithin5Y
        ~ prior-year mean ReceptionZ
        + prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + Creator FE
        + PriorReleaseYear FE

NUMERATOR
    Prior ContinueWithin5Y
        ~ prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + Creator FE
        + PriorReleaseYear FE

Estimator:
    fixed-effect linear probability model

No significance claim is made from the propensity-model coefficients.

Why prior-year mean reception?
------------------------------
If a creator-role has several DMC films in the same year, all share the same
future continuation event. The year is therefore one selection-risk event.

The creator-role-year's reception input is the mean of the already-defined
release-year-standardized film reception values in that year.

Weight
------
For prior risk years that actually continue:

    stabilized weight =
        clipped numerator probability
        /
        clipped denominator probability

Predicted probabilities are clipped to:
    0.01 through 0.99

Primary weight truncation:
    within role/source 1st to 99th percentile

Sensitivity:
    within role/source 5th to 95th percentile

The same lagged weight is assigned to all later current DMC films in the same
creator-role-year.

Target reception sample
-----------------------
The current film must satisfy the v1.1 lag structure and belong to a creator
who has both novice and established current target films.

Current outcome:
    critic_score_year_z when using critic-derived weights
    audience_score_year_z when using audience-derived weights

Trajectory model
----------------
On the EXACT SAME target rows, estimate:

    Current ReceptionZ
        ~ Novice
        + Veteran
        + current AgeBand controls
        + Creator FE
        + ReleaseYear FE

three ways:

1. unweighted same-target OLS
2. primary 1/99 truncated lagged-IPCW WLS
3. 5/95 truncated lagged-IPCW WLS sensitivity

Covariance:
    two-way clustered by creator and current film.

The focal coefficient is:
    Novice - Established

Multiplicity
------------
Unweighted same-target novice coefficients:
    BH across six role/source tests.

Primary 1/99 IPCW novice coefficients:
    BH across six role/source tests.

The 5/95 estimate is a sensitivity and retains its raw cluster-robust CI/p-value;
no new corrected significance family is introduced post-freeze.

Required interpretation
-----------------------
Four distinct quantities must not be conflated:

A. Phase 5M v0.4.1 original full-sample result
B. v1.2 unweighted coefficient on the narrower lagged target
C. v1.2 primary 1/99 weighted coefficient on that exact target
D. v1.2 5/95 weighted sensitivity on that exact target

A vs B can differ because of SAMPLE RESTRICTION.

B vs C isolates the effect of the frozen primary weighting procedure on the
same rows.

The B-to-C coefficient change is DESCRIPTIVE. v1.1 did not freeze a paired
bootstrap or formal test for that difference, so v1.2 must not invent one.

Expected survivorship direction
-------------------------------
If positive reception-dependent continuation makes later professional stages
selectively strong, established-stage reception may be biased upward.

Under that mechanism, correcting measured continuation selection would tend to
make:

    Novice - Established

more positive.

But this is only a directional diagnostic. The empirical result may be smaller,
zero, or opposite.

Positivity / weight diagnostics
-------------------------------
Report for all six role/source cells:
- raw denominator/numerator prediction range;
- prediction clipping share;
- raw weight min, p01, median, p99, max;
- primary truncated weight range;
- primary effective sample size and ESS fraction;
- 5/95 sensitivity ESS.

Mandatory warning if:
    denominator clipping >10%
OR
    primary ESS <50% of nominal rows
OR
    raw weight p99 >10.

Interpretation boundary
-----------------------
This is not a causal correction.

The method addresses only measured reception-dependent continuation captured by
the frozen model. Unmeasured common causes of continuation and future reception
can remain.

It is not a full marginal structural model because overlapping five-year risk
windows are not multiplied cumulatively.

For actors:
- continuation means another IMDb PRINCIPAL movie acting credit;
- Rotten Tomatoes film reception is not individual acting quality.

Run
---
    python scripts/build_phase5m_ipcw_sensitivity_v12.py
    python -m pytest tests/test_phase5m_v12.py -q
    python scripts/verify_phase5m_v12_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v12_weight_diagnostics.csv
    reports/phase5m/phase5m_v12_novice_coefficient_comparison.csv
    reports/phase5m/phase5m_v12_weighted_trajectory_coefficients.csv
    reports/phase5m/phase5m_v12_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v12_novice_unweighted_vs_ipcw.png
    reports/figures/phase5m/phase5m_v12_weight_stability.png
