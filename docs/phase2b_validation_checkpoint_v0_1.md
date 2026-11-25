# Phase 2B v0.1 — Frozen-Family Validation Checkpoint (2015–2018)

## Purpose

Phase 2B opens the predeclared 2015–2018 validation period exactly once for model-family selection while preserving the 2019–2023 period as the untouched final test.

## Inputs

- Phase 1B v0.1.1 37-feature core predictor matrix.
- Phase 1C v0.1.1 frozen temporal assignments and outcomes.
- Phase 1C experimental-design freeze.
- Phase 2A v0.1 output manifest and the nine within-family hyperparameter selections.

Before validation is evaluated, the build verifies the Phase 1B, Phase 1C, and complete Phase 2A hash manifests and confirms Phase 2A did not previously evaluate either holdout period.

## Fixed chronology

- Fit: 1970–2014, 9,002 films.
- Validation checkpoint: 2015–2018, 2,297 films.
- Reserved final test: 2019–2023, 1,881 films.

## Frozen configurations

Phase 2B performs no hyperparameter search. It evaluates the exact Phase 2A selections:

### Primary ±10 three-class reception task

- Dummy prior.
- L2 multinomial logistic regression, C=10.
- Histogram gradient boosting, learning_rate=0.05, max_leaf_nodes=31, L2=1, max_iter=150.

Primary selection metric: macro F1, maximize.

### Continuous score-gap regression

- Dummy median.
- Ridge regression, alpha=1.
- Histogram gradient boosting, learning_rate=0.05, max_leaf_nodes=15, L2=1, max_iter=150.

Primary selection metric: MAE, minimize.

### Binary polarization

- Dummy prior.
- L2 logistic regression, C=10.
- Histogram gradient boosting, learning_rate=0.10, max_leaf_nodes=31, L2=0, max_iter=150.

Primary selection metric: balanced accuracy, maximize.

## Selection rule frozen before validation

For each task, choose the family with the best **2015–2018 primary metric only**. Secondary metrics do not enter family selection. If primary metrics are exactly equal at 12-decimal report precision, prefer the simpler family in this order: dummy, regularized linear, histogram gradient boosting. This tie rule is deterministic and predeclared before Phase 2B results are observed.

## Prohibited changes

Phase 2B does not permit:

- new predictors or use of the secondary predictor set;
- new model families;
- hyperparameter expansion or retuning;
- target encoding;
- class weighting changes;
- classification-threshold tuning;
- probability calibration;
- performance-driven changes to the frozen temporal split;
- any 2019–2023 prediction or performance calculation.

## Outputs

Phase 2B writes validation scores, per-class metrics, validation predictions for audit, warnings, a family-selection table, and a machine-readable final-model specification. All outputs are SHA-256 manifested.

The final-model specification is the contract for Phase 2C. Phase 2C must refit each selected specification on 1970–2018 and evaluate 2019–2023 once, without post-validation redesign.
