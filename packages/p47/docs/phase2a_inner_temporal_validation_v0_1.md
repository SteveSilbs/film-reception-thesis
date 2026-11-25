# Phase 2A v0.1 — Baseline Model Training & Inner Temporal Validation

## Purpose

Phase 2A is the first estimator-fitting stage. It implements the Phase 1C experimental design without altering it. All model fitting, preprocessing fitting, hyperparameter comparison, and performance computation in this release are confined to the 1970–2014 training era.

No 2015–2018 validation-period performance is computed. No 2019–2023 final-test performance is computed.

## Frozen inputs

Phase 2A consumes:

- `data/processed/phase1b_core_predictor_matrix_v01.parquet`
- `data/processed/phase1c_temporal_split_assignments_v01.parquet`
- `data/processed/phase1c_outcomes_v01.parquet`
- `reports/phase1c/phase1c_v01_design_freeze.json`

The builder verifies the Phase 1B/1C output manifests and confirms that the core matrix hash is the same hash captured in the Phase 1C freeze.

## Predictor set

Only the 37 Phase 1B core predictors are used. `film_id` and `imdb_id` remain join/audit keys and are never predictors. Phase 1B secondary features are not used in Phase 2A v0.1.

Core preprocessing is fitted separately inside each inner fold:

- numeric: median imputation; standardization for linear models only;
- binary: deterministic 0/1 representation;
- categorical: training-fold one-hot encoding with unseen evaluation levels ignored.

There is no target encoding, global future-frequency grouping, or random K-fold cross-validation.

## Frozen inner folds

1. fit 1970–1999; evaluate 2000–2004
2. fit 1970–2004; evaluate 2005–2008
3. fit 1970–2008; evaluate 2009–2011
4. fit 1970–2011; evaluate 2012–2014

Same-fold preprocessing is fit only on the fit segment.

## Tasks and model families

### Primary three-class directional task

- Dummy prior classifier
- L2 multinomial logistic regression
- Histogram gradient boosting classifier

Primary metric: macro F1.

Logistic `C` grid: `0.01, 0.1, 1, 10`.

### Score-gap regression

- Median dummy regressor
- Ridge regression
- Histogram gradient boosting regressor

Primary metric: MAE.

Ridge `alpha` grid: `0.1, 1, 10, 100`.

### Binary polarization task

- Dummy prior classifier
- L2 logistic regression
- Histogram gradient boosting classifier

Primary metric: balanced accuracy.

Logistic `C` grid: `0.01, 0.1, 1, 10`.

### Histogram gradient boosting grid

For each task, the predeclared Cartesian grid is:

- learning rate: `0.05, 0.10`
- max leaf nodes: `15, 31`
- L2 regularization: `0, 1`
- max iterations: `150`
- early stopping: disabled
- random seed: `750`

This yields eight HGB configurations per task. Disabling estimator-internal early stopping avoids introducing an additional random internal validation split.

## Selection semantics

Phase 2A selects one hyperparameter configuration **within each model family** by mean primary metric across the four inner temporal evaluations. Ties are resolved by lower fold-to-fold standard deviation and then deterministic configuration ID.

Phase 2A does **not** select the final model family. Differences versus the dummy baseline are descriptive development-era diagnostics only. The 2015–2018 validation checkpoint in Phase 2B is reserved for model-family selection under the frozen Phase 1C design.

## Prohibited in Phase 2A

- 2015–2018 validation performance
- 2019–2023 final-test performance
- final model-family selection
- secondary predictor sensitivity set
- target-aware encoding
- random cross-validation
- class weighting
- probability calibration
- Phase 0B scope changes

## Outputs

All outputs are reports rather than serialized final estimators, because Phase 2B can deterministically refit each family with its Phase 2A-selected hyperparameters on the complete 1970–2014 training era.

Key reports include fold-level metrics, per-class metrics, captured warnings, exact model configuration registry, hyperparameter aggregation, within-family selections, design compliance, summary, and SHA-256 manifest.
