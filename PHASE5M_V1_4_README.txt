PHASE 5M v1.4 — BOUNDED-LOGISTIC ONE-STEP IPCW SENSITIVITY
============================================================

Why this phase exists
---------------------
Phase 5M v1.2 executed the frozen FE-LPM IPCW design successfully, but its own
predeclared diagnostic warning fired in all six role/source cells because
22%-53% of denominator continuation predictions required clipping to [0.01,0.99].

Phase 5M v1.3 froze a bounded-probability model-form sensitivity AFTER observing
that diagnostic but BEFORE fitting any alternative propensity model.

v1.4 executes that freeze.

This is explicitly:
    a post-v1.2 robustness branch

not:
    an original preregistered IPCW specification.

The branch was triggered by propensity-model diagnostics, not by whether the
v1.2 weighted coefficient moved in a preferred direction.

Propensity model
----------------
Use the exact v1.1/v1.2 creator-role-year selection-risk sample.

For each:
    actor / critic
    actor / audience
    director / critic
    director / audience
    writer / critic
    writer / audience

and each penalty:
    C = 0.1
    C = 1.0 PRIMARY
    C = 10.0

fit sparse L2 logistic regression.

DENOMINATOR
    Prior ContinueWithin5Y
        ~ prior creator-role-year mean same-source ReceptionZ
        + prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + creator one-hot effects
        + prior-release-year one-hot effects

NUMERATOR
    same but omitting ReceptionZ.

Implementation:
    sklearn LogisticRegression
    solver = saga
    L2 penalty
    max_iter = 10,000
    tol = 1e-8
    deterministic random_state

All categorical nuisance factors use a full symmetric one-hot representation.
With ridge regularization, coefficients remain finite even in near-separated
high-continuation creator strata.

The coefficients are prediction nuisances.
No coefficient-level propensity inference is authorized.

Why bounded logistic?
---------------------
Unlike an LPM, logistic fitted values are intrinsically in (0,1).

Only a tiny numerical safety clip is retained:
    1e-6 through 1 - 1e-6.

Therefore v1.4 avoids the substantive [0.01,0.99] clipping that affected the
v1.2 FE-LPM.

Weights
-------
For prior risk years that actually continue:

    stabilized weight =
        P_num(continue)
        /
        P_den(continue)

Primary:
    C = 1
    1st / 99th percentile truncation

Sensitivity:
    C = 1 with 5th / 95th percentile truncation
    C = .1 with 1/99 truncation
    C = 10 with 1/99 truncation

Weights remain ONE-STEP and NON-CUMULATIVE.

Positivity / stability diagnostics
----------------------------------
For every role/source/C cell report:
    denominator probability min/p01/p50/p99/max
    numerator probability min/p01/p50/p99/max
    denominator probability < .05 share
    denominator probability > .95 share
    raw weight min/p01/p50/p99/max
    primary truncated-weight ESS and ESS fraction
    convergence status

Mandatory warning if:
    denominator P < .05 for >10% of risk rows
OR
    raw weight p99 >10
OR
    primary ESS <50% of target rows
OR
    numerator/denominator logistic fitting produces a convergence warning.

High P(continue) near 1 is NOT automatically a positivity failure for observed
continuers.

Exact target / trajectory comparison
------------------------------------
Use the exact same person-film-role target rows as Phase 5M v1.2.

The first v1.4 step is to refit the unweighted trajectory and REQUIRE its novice
coefficient to reproduce the frozen v1.2 unweighted coefficient to <1e-10.

Then estimate:

    Current ReceptionZ
        ~ Novice
        + Veteran
        + current AgeBand
        + Creator FE
        + ReleaseYear FE

using:
    unweighted exact target
    logistic C=1, 1/99 IPCW
    logistic C=1, 5/95 IPCW
    logistic C=.1, 1/99 IPCW
    logistic C=10, 1/99 IPCW

All weighted reception models use two-way creator/film clustered covariance.

Primary inference
-----------------
The six C=1 / 1-99 weighted novice-vs-established coefficients form a BH family.

Penalty sensitivity coefficients retain their cluster-robust intervals but do
not receive a new post-freeze superiority family.

Coefficient changes
-------------------
The following differences are DESCRIPTIVE:

    logistic-IPCW minus unweighted
    logistic-IPCW minus v1.2 FE-LPM IPCW
    C=.1 versus C=1 versus C=10

No test for these differences was frozen in v1.3.

Interpretive possibilities
--------------------------
If bounded logistic weights remain close to one with good positivity diagnostics
and the trajectory coefficients again barely move, that is materially stronger
evidence that measured one-step reception-dependent continuation has little
effect on the novice/established reception contrast.

If logistic weights are materially more variable and the novice coefficient
moves, then the v1.2 near-zero correction was largely a consequence of the
unbounded FE-LPM propensity specification.

If results vary materially across C=.1, 1, and 10, propensity regularization is
an important source of uncertainty and the weighting correction should remain
qualified.

Interpretation boundary
-----------------------
This still does NOT identify a causal life-cycle effect.

It is:
    a one-step lagged survivorship sensitivity.

It is not:
    a full marginal structural model,
    a proof that all survivorship bias is removed,
    a causal estimate of experience or aging.

For actors, film reception is not acting quality and continuation means another
IMDb principal movie acting credit, not exhaustive employment.

Run
---
    python scripts/build_phase5m_bounded_ipcw_sensitivity_v14.py
    python -m pytest tests/test_phase5m_v14.py -q
    python scripts/verify_phase5m_v14_outputs.py
