# Phase 1C v0.1 — Modeling Design & Temporal-Split Preflight

## Purpose

Phase 1C freezes the experimental protocol **before any predictive model is fitted**. It attaches the canonical Rotten Tomatoes outcomes to a separate outcome table, assigns films to predeclared chronological development/validation/test periods, audits target/class support, freezes preprocessing/model-family/metric rules, and writes a machine-readable design-freeze artifact.

Phase 1C performs no model fitting and does not use model performance to choose the split.

## Frozen temporal split

The preferred split is predeclared as:

- **Training:** U.S. theatrical release years 1970–2014
- **Validation:** 2015–2018
- **Test:** 2019–2023, with 2023 naturally truncated by the April 12, 2023 source snapshot

The rationale is to create a genuinely out-of-time final test period that includes the verified-audience era and the unusual 2020–2021 theatrical period, while retaining a multi-year validation block immediately preceding it.

Alternative temporal boundaries are produced only as descriptive preflight diagnostics. They are not eligible to replace the preferred split based on model performance. If the preferred split fails the frozen minimum sample/class-support criteria, the build stops and requires a new versioned design decision.

## Inner validation

Hyperparameter tuning is frozen to four expanding-window folds entirely inside the 1970–2014 training period:

1. fit 1970–1999; validate 2000–2004
2. fit 1970–2004; validate 2005–2008
3. fit 1970–2008; validate 2009–2011
4. fit 1970–2011; validate 2012–2014

Random K-fold cross-validation is prohibited for the primary workflow.

## Targets

### Primary task

Three-class directional reception using the already-frozen ±10-point gap rule:

- `critic_higher`: audience − critic < −10
- `similar_reception`: −10 through +10 inclusive
- `audience_higher`: audience − critic > +10

Primary metric: **macro F1**. Secondary metrics: balanced accuracy, multiclass log loss, accuracy, and per-class precision/recall/F1.

### Secondary tasks

1. Continuous `score_gap = audience_score - critic_score`: MAE primary, RMSE and R² secondary.
2. Binary polarization at the 60-point positivity threshold: balanced accuracy primary; macro F1, ROC AUC, average precision, log loss, and Brier score secondary.

### Sensitivity targets

Directional classification is repeated at ±5 and ±15 points. These analyses may not replace the ±10 primary task based on performance.

## Predictor sets

The primary predictor set is the **37-feature Phase 1B core matrix**. Phase 1B secondary features are reserved for a predeclared expanded-predictor sensitivity analysis.

Identifiers, target-derived fields, box office, streaming-release timing, awards, review-support counts, and diagnostic/provenance fields are not predictors.

## Preprocessing freeze

All fitted preprocessing occurs on training data only. This includes imputation, scaling, categorical vocabulary, rare-level grouping, and one-hot encoding. Distributor and language rare-level grouping use a minimum count of 20 within the current training fold. No global top-N grouping, target encoding, or test-informed feature selection is permitted.

Linear models may standardize numeric features. Tree-based models need not. Unseen categorical levels must be handled without modifying the training schema.

## Predeclared model families

For the primary three-class task:

- prior-probability dummy classifier
- L2-regularized multinomial logistic regression
- histogram gradient boosting classifier

For continuous score-gap regression:

- median dummy regressor
- ridge regression
- histogram gradient boosting regressor

For binary polarization:

- prior-probability dummy classifier
- L2 logistic regression
- histogram gradient boosting classifier

Hyperparameter tuning is limited to the small grids recorded in the Phase 1C model-family registry and uses only the inner expanding-window training folds.

## Validation and test discipline

The 2015–2018 validation period may be used for model-family checkpointing after inner training-era tuning. The 2019–2023 test period is untouched until preprocessing, predictor set, model family, and hyperparameters are frozen. The test set receives one final evaluation per frozen final specification.

Probability calibration is not part of primary model selection. Sigmoid calibration may be reported as a predeclared sensitivity after the underlying model specification is fixed, without using the test set for calibration choices.

## Sensitivity plan

Predeclared sensitivities include ±5/±15 gap thresholds, the expanded predictor set, minimum archived critic-review support thresholds of 5/10/20/40, balanced class weighting, and held-out subgroup reporting by calendar/policy era where sample sizes permit. None may be promoted to the primary specification because it performs better on the test set.

## Rebuild rule

The current thesis population remains provisional. Any material later Phase 0B identity/scope update requires rebuilding Phase 1A, Phase 1B, and Phase 1C and issuing a new design-freeze version before additional model fitting.

## Chronology hotfix (v0.1.1 upstream)

Temporal splits must use the Phase 1B v0.1.1 analysis chronology derived from the Rotten Tomatoes theatrical date used in Phase 0 cohort construction. TMDB U.S. theatrical dates remain scope evidence only. This prevents later rereleases (for example, a 2024/2025 TMDB release attached to an older RT film record) from moving an historical film into a future modeling period.
