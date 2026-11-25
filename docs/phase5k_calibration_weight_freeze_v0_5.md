# Phase 5K v0.5 — Outcome-Blind Bounded Calibration-Weight Freeze

## Purpose

Phase 5K v0.4 demonstrated measurable pre-event imbalance between first-time
Oscar winners and their frozen same-year/category nonwinning nominee controls
on all five audited career-history covariates. Phase 5K v0.5 constructs a
secondary adjustment-weight design **before any adjusted reception result is
calculated**.

The source checkpoint is the immutable `phase5k-v0.4` tag.

This phase is weights-only. It does not open the Phase 1C reception outcomes,
recompute Oscar reception contrasts, fit an outcome model, perform a formal
null-hypothesis test, or alter the primary matched roster.

## Pre-freeze design-development diagnostic

An initial outcome-blind prototype attempted unconstrained exact exponential
tilting. That prototype was rejected before v0.5 was frozen and before any
reception outcome was accessed.

The diagnostic showed that exact moment matching was too aggressive for the
small within-event control sets:

- 25 events contain one eligible control;
- 25 contain two controls;
- 11 contain three controls;
- 1 contains four controls;
- among the 37 multi-control events, 35 prototype solutions assigned at least
  0.95 of the event weight to a single control and the remaining 2 assigned
  between 0.80 and 0.95;
- the exact-tilting solver did not converge and generated effectively zero
  weights for some otherwise eligible controls.

Those findings motivated the bounded approximate design below. The thresholds
were fixed while the analysis remained outcome-blind.

## Frozen roster

The roster remains exactly:

- 62 winner events;
- 112 control-event rows;
- the same winner/control identities as Phase 5K v0.4;
- no added or removed matched units.

## Calibration covariates

The weights use exactly the five v0.4 variables:

1. PRE-window acting-film count;
2. canonical prior acting-film count;
3. canonical prior active-year count;
4. canonical career tenure;
5. prior acting-Oscar nominations within the 1974+ Phase 5K identity horizon.

No reception variable is available to the optimizer.

## Bounded event-normalized approximate entropy balancing

The equal-event base weight for a control in an event containing \(m_e\)
eligible controls is \(b_{ej}=1/m_e\).

v0.5 chooses weights that minimize relative entropy from these base weights:

\[
\sum_{e,j}
\left[
w_{ej}\log\left(\frac{w_{ej}}{b_{ej}}\right)-w_{ej}+b_{ej}
\right].
\]

For every event, \(\sum_{j\in e}w_{ej}=1\), preserving equal cross-event weight.

Singleton events are structurally fixed at weight 1. For events with more than
one eligible control:

\[
w_{ej}\ge0.20\,b_{ej}
\]

and

\[
w_{ej}\le0.80.
\]

For each frozen v0.4 covariate, the calibrated control mean must lie within
0.10 of the winner mean in the frozen v0.4 pooled-SD units.

A linear-program feasibility check is performed before entropy minimization.
If the bounded 0.10-balance region is infeasible, the adjustment is not
authorized and the criteria are not relaxed.

## Predeclared authorization gates

A later adjusted reception sensitivity is authorized only if all hold:

1. bounded balance region is feasible;
2. entropy optimization succeeds;
3. every actual post-weight absolute SMD is at most 0.10;
4. calibrated control ESS remains at least 60% of base ESS;
5. every multi-control weight is at most 0.80;
6. every multi-control weight remains at least 20% of its equal-event base.

\[
ESS=\frac{(\sum_iw_i)^2}{\sum_iw_i^2}.
\]

These are design diagnostics, not hypothesis tests.

Successful calibration would not establish randomization or eliminate
unmeasured confounding. The frozen Phase 5K v0.2 matched results remain the
principal Oscar analysis.
