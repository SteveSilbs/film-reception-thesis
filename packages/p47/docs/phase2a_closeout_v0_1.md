# Phase 2A v0.1 Closeout — Inner Temporal Development

Phase 2A is closed before the 2015–2018 validation checkpoint is opened.

## Design compliance

- Training-era rows: 9,002 (1970–2014 only)
- Core predictors: 37
- Expanding temporal folds: 4
- Predeclared configurations: 39
- Estimator fits: 156
- Phase 2A selected hyperparameters only **within** model families.
- 2015–2018 validation performance was not computed.
- 2019–2023 final-test performance was not computed.
- No final model family was selected.
- No secondary predictors, target encoding, random cross-validation, class weighting, probability calibration, or threshold tuning were introduced.
- No training or convergence warnings were recorded.

## Development-era observations recorded before Phase 2B

These values describe only the 1970–2014 inner temporal development exercise and are not final thesis-performance estimates.

### Primary ±10 three-class reception task — macro F1

- Dummy prior: 0.190018 mean (SD 0.010219)
- L2 multinomial logistic, C=10: 0.360649 (SD 0.020077)
- Histogram gradient boosting, learning_rate=0.05, max_leaf_nodes=31, L2=1: 0.425330 (SD 0.031766)

### Continuous score-gap regression — MAE

- Dummy median: 16.599927 (SD 0.944125)
- Ridge, alpha=1: 16.186851 (SD 0.467986)
- Histogram gradient boosting, learning_rate=0.05, max_leaf_nodes=15, L2=1: 15.144657 (SD 0.630097)

### Binary polarization — balanced accuracy

- Dummy prior: 0.500000
- L2 logistic, C=10: 0.501996 (SD 0.001745)
- Histogram gradient boosting, learning_rate=0.10, max_leaf_nodes=31, L2=0: 0.507191 (SD 0.013152)

The polarization task showed very weak thresholded discrimination during development and remains secondary. No task, feature set, threshold, model grid, or metric is changed in response.

## Frozen handoff to Phase 2B

Phase 2B may evaluate exactly nine frozen configurations: one Phase-2A-selected configuration for each of three model families in each of three tasks. Each is refit on all 1970–2014 training rows and evaluated once on 2015–2018. Family selection must use only the frozen primary metric for that task. The 2019–2023 final test remains sealed.
