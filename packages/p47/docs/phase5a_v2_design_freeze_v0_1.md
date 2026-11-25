# Phase 5A v0.1 — Diagnostic-Driven Model V2 Experimental-Design Freeze

## Purpose

Phase 5A opens a **new, separately versioned post-primary research experiment** after the original Phase 0–4A Model V1 chain was closed. It freezes the Model V2 research questions, chronology, predictor-set ladder, interaction families, candidate-model registry, diagnostic analyses, statistical-selection rules, historical-benchmark status, and later Reception Atlas plan **before any Phase 5 estimator is fitted**.

Phase 5A performs **zero estimator fits**, zero probability transformations, zero threshold searches, and zero target-based feature selection. The locked Phase 2C results remain the authoritative final-test evidence for Model V1.

## Evidentiary boundary

The existing 2019–2023 final-test period has already been consumed and extensively analyzed in Phases 2C–4A. It is therefore frozen for Phase 5 as a:

> **previously exposed post-primary historical benchmark**

It is not eligible for Model V2 feature selection, interaction selection, model-family selection, hyperparameter selection, threshold selection, or calibration decisions. It may be evaluated only after the Phase 5C Model V2 specification is frozen, for a paired historical comparison with Model V1. No retuning is permitted after that benchmark is viewed.

A genuinely new independent confirmatory test of Model V2 requires future data that were unavailable during V2 development.

## Development chronology

All Model V2 candidate selection is restricted to release years 1970–2018 using five expanding-window temporal evaluation folds:

1. fit 1970–1999; evaluate 2000–2004
2. fit 1970–2004; evaluate 2005–2008
3. fit 1970–2008; evaluate 2009–2011
4. fit 1970–2011; evaluate 2012–2014
5. fit 1970–2014; evaluate 2015–2018

Random K-fold cross-validation is prohibited.

## Outcomes and metrics

The three original outcomes are retained to preserve comparability with Model V1.

- **Primary:** ±10-point three-class audience-minus-critic direction; maximize macro F1.
- **Secondary regression:** continuous audience-minus-critic score gap; minimize MAE.
- **Secondary polarization:** opposite sides of the 60-point positivity threshold; maximize balanced accuracy.

Secondary metrics may characterize a candidate but may not override the frozen primary metric for that task.

## Predictor-set ladder

### P0 — Core37

Exact 37-feature Phase 1B core predictor set. Used to reproduce the Model V1 reference under the Phase 5 chronology.

### P1 — Expanded64

All 37 core plus all 27 Phase 1B secondary predictors. No outcome screen is used to choose among them.

### P2 — Expanded64 + predeclared interactions

P1 plus all seven predeclared interaction families as one block:

- MPA rating × genre
- release pattern × genre
- release pattern × language
- MPA rating × release pattern
- runtime × genre
- release year × release pattern
- documentary × language

No family may be retained or discarded because of significance or performance observed outside the frozen development protocol.

### P3 — Redundancy-controlled

P2 with target-blind, training-fold-only redundancy pruning. Associations at or above an absolute 0.90 threshold are candidates for deterministic pruning. Retention priority is core predictor, then secondary predictor, then interaction; ties are resolved by lower training-fold missingness and then lexicographic feature name. No outcome is used.

## Preprocessing

Every fitted preprocessing decision is training-fold-only, including imputation, scaling, categorical vocabulary, rare-level grouping, and interaction vocabulary. Target encoding and global future-informed frequency grouping are prohibited. The Phase 1C minimum training count of 20 remains the default high-cardinality rare-level threshold.

## Candidate models

The frozen predictive competition contains:

- **M0:** exact Model V1 HGB reference, using task-specific Phase 2B hyperparameters without retuning;
- **M1:** HGB on P1 Expanded64;
- **M2:** HGB on P2 Expanded64 + interactions;
- **M3:** HGB on P3 redundancy-controlled predictors;
- **M4:** release-pattern regime-expert HGB with a pooled fallback.

M1–M4 use the same small HGB grid originally used in Phase 2A: learning rate 0.05/0.1, max leaf nodes 15/31, L2 0/1, max iterations 150, early stopping disabled. This deliberately tests structural changes rather than launching a large hyperparameter search.

M4 may fit a release-pattern-specific expert only when the current training fold contains at least 500 rows for that regime; classification experts additionally require at least 50 rows per outcome class. Otherwise the pooled candidate prediction is used. These are support rules, not performance-based rules.

Parametric AIC/BIC models and robust regression are companion analyses rather than automatic primary-model replacements in v0.1.

## Selection

For each task, selection uses the mean metric across the five temporal evaluation folds. Exact ties at 12 decimal places are resolved by lower temporal-fold standard deviation, then the frozen simplicity order M1 → M3 → M2 → M4, then config ID. No arbitrary practical-equivalence margin is introduced in v0.1.

Paired Model V1–V2 comparisons and paired bootstrap uncertainty are required in later phases.

## Phase 5B statistical diagnostics

Phase 5B is frozen to include:

- predictor redundancy/association diagnostics;
- explicit interaction and temporal-stability analysis;
- feature-space rarity versus cross-fitted error;
- classical influence/leverage/Cook's D for applicable parametric models only;
- formal subgroup error comparisons;
- robust/nonparametric error analysis;
- covariate-adjusted explanatory companion models;
- mixed-effects eligibility and limited mixed-effects analysis where support is adequate.

These analyses must use development-era data only before Model V2 is frozen.

## Reception & Divisiveness Atlas

The requested actor/genre/writer/director/production-company rankings are frozen as a **Phase 5E-R post-freeze descriptive analysis**. They include:

1. greatest critic–audience divisiveness;
2. highest joint critic/audience reception;
3. lowest joint critic/audience reception.

Because these analyses directly use Rotten Tomatoes outcomes, they may not influence Model V2 predictors, interactions, hyperparameters, model family, or selection. Minimum-support thresholds must be frozen before rankings are viewed, raw and reliability-adjusted estimates should both be reported, and bootstrap rank stability should be reported. Production company must not be silently substituted with distributor; source-field availability must be audited first.

## Repository and data handoff rule

The Git archive intentionally excludes processed Parquet handoff files. Phase 5A can therefore be built and verified entirely from frozen report/design artifacts. Before Phase 5B reads any rows, the execution checkout must verify the relevant Phase 1B/1C processed artifacts against their existing frozen hashes.

## Next stage

**Phase 5B — development-only diagnostic/statistical analysis under this frozen design.**
