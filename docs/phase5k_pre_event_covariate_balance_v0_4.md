# Phase 5K v0.4 — Outcome-Blind Pre-Event Covariate-Balance Audit

## Purpose

This phase diagnoses the already-frozen Phase 5K matched roster after the Jensen & Kim literature/methods integration. It does **not** rematch nominees, read reception outcomes, fit a propensity model, or alter the Phase 5K estimand.

The source checkpoint is `phase5k-v0.3.2`.

## Frozen sample

The audit is restricted to the exact primary matched roster already used by Phase 5K:

- 62 first-win winner events;
- 112 eligible same-year/category nonwinning control-event rows;
- one winner per event;
- at least one frozen eligible control per event.

No unit can enter or leave this roster in v0.4.

## Equal-event control weighting

Because matched events contain different numbers of eligible controls, raw row-weighting would allow events with more controls to exert greater influence on the balance diagnostic. Phase 5K v0.4 therefore gives every winner event weight 1 and distributes total control weight 1 across that event's controls.

For event e with m_e eligible controls, control j receives:

`w_ej = 1 / m_e`.

Thus winner weights sum to 62 and control weights also sum to 62.

## Predeclared target-free covariates

Five pre-event career measures are audited:

1. **PRE-window acting-film count** — the already-frozen Y−4 through Y principal-acting film count, with the nominated event film excluded.
2. **Canonical prior acting-film count** — cumulative distinct principal acting films in the frozen Phase 1A film universe through the award year, with the nominated event film excluded.
3. **Canonical prior active-year count** — number of distinct release years represented by those prior canonical acting films.
4. **Canonical career tenure** — award year minus the first release year among those prior canonical principal-acting films.
5. **Prior acting-Oscar nominations (1974+ horizon)** — prior acting nominations resolvable through the frozen Phase 5K Academy→IMDb identity crosswalk before the focal award year.

The latter four are explicitly **canonical-corpus/horizon measures**. They are not claims of complete lifetime filmography or complete pre-1974 Academy history. Their purpose is comparative balance within same-year matched sets.

No critic score, audience score, score gap, polarization outcome, or review language is used.

## Balance statistic

For each covariate X, Phase 5K v0.4 reports the standardized mean difference:

`SMD = (winner weighted mean - control event-weighted mean) / sqrt((winner weighted variance + control weighted variance) / 2)`.

The report includes signed SMD and absolute SMD. An absolute SMD of 0.10 is used only as a **diagnostic convention**, not as a p-value or formal significance threshold.

## Decision rule

The audit does not automatically change the analysis.

- If all five absolute SMDs are below 0.10, no adjusted matched sensitivity is automatically required.
- If one or more are at or above 0.10, the imbalance is reviewed before deciding whether a predeclared covariate-adjusted sensitivity is warranted.

A later sensitivity, if justified, must preserve the frozen primary results and remain explicitly secondary.

## Outputs

- unit-level target-free balance covariates and weights;
- covariate-level SMD summary;
- event-level winner-minus-control-set covariate differences;
- locally rendered Love plot;
- compliance/summary records;
- output hash manifest.

The Love plot is generated under `reports/figures/phase5k/` for inspection,
but rendered figures are intentionally excluded from Git by the repository's
existing `reports/figures/*` policy. The freeze-critical hash manifest therefore
covers the canonical tabular and machine-readable reports, not the local PNG/SVG
renderings.

## Interpretation boundary

This is a design diagnostic. Good observed balance does not establish randomization, causal exchangeability, or absence of unmeasured confounding. Poor balance does not invalidate the descriptive Phase 5K findings, but it would strengthen the case for an explicitly secondary adjusted sensitivity.
