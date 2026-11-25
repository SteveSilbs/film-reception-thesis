# Chapter 2.2 v0.6 — Registered retrospective TF-IDF alternative-model comparison

## Motivating evidence from frozen v0.5 (observational diagnostics)

- Train versus validation mean signed gap: +3.815 versus −2.966, a −6.781-point shift.
- v0.4 signed gap validation bias: +6.400, and validation R²: −0.0447.
- v0.4 absolute gap validation bias: −2.517, and validation R²: −0.0335.
- Signed gap validation predicted SD 3.60 versus observed 23.00; absolute gap predicted SD 1.98 versus observed 14.19.
- Character n-gram occurrence coverage in validation: 91.97%; lack of text coverage alone is unlikely to explain the severe predicted-range compression.
- Those findings suggested testing alternative sparse objectives; **they must not be used to select hyperparameters on validation outcomes**.

## Research questions

1. Do fixed alternative sparse regression objectives reduce training-fold heldout MAE relative to the frozen selected v0.4 Ridge estimator for any of the four targets?
2. Do alternatives expand predicted-outcome dispersion toward observed dispersion, especially for signed and absolute gap, without worsening overall training CV MAE?
3. Is the training OOF absolute error among large-gap films (absolute gap >=40) improved descriptively? This is an ex-post diagnostic, not a test-time-available predictor.

## Frozen design

- Population: 13,180 unique films; original Phase 1C splits 9,002/2,297/1,881 train/validation/test.
- Comparison cohort: 9,002 training films only, including 7 missing descriptions as zero text vectors.
- Feature representation: **v0.4 selected character-within-word TF-IDF 3–5**, cap 25,000; preserve all v0.4 analyzer, TF, DF and normalization settings.
- CV: 3-fold `GroupKFold`, grouping identical normalized nonempty descriptions. No TF-IDF fit on a holdout-fold text.
- Estimators: 2 LinearSVR and 2 stochastic elastic-net regularized SGDRegressor candidates, fully specified in JSON config. No free-form search.
- Within each fit fold, standardize each target to zero mean and unit variance for alternative estimators; undo scaling on holdout predictions.
- Fixed comparator: **v0.4 Ridge alpha=10 training OOF predictions**, reconciled against frozen v0.4 CV metrics and hashes.
- Primary outcome: pooled training OOF MAE per target. Tie break: RMSE and candidate ID. A new model gets a recommendation only if it reduces Ridge MAE by at least 1% relative.
- Secondary diagnostics: OOF RMSE, R², SD, bias, convergence warnings, and high-disagreement descriptive MAE.
- v0.6 does **not** fit/transform/evaluate validation or test observations. Both are excluded from the model fitting and scoring workflow. The cached corpus and targets are read for canonical integrity checks, not validation/test modeling.

## Statistical interpretation

Cross-validation comparisons are exploratory and subject to selection uncertainty. The 1% gate is an engineering threshold rather than a statistical significance test. Report apparent improvements without declaring statistical significance. The validation partition was already investigated in v0.3–v0.5; any subsequent validation reuse must be explicitly labeled non-pristine. The older final-test partition also has a prior global-thesis analysis history and is not globally pristine. Historical availability of plot text is not established, so none of this is a prospective pre-release forecast.

## Reproducibility and QA

The package pins SHA-256 for the v0.4 configuration, report, CV results, selected configurations, OOF predictions, v0.5 report, and v0.5 diagnostic decision file; v0.4 itself validates v0.3 and the canonical input dataset hashes. The independent verifier checks all output hashes and recomputes reported training CV error metrics directly from stored OOF predictions and canonical training targets, with exact train-ID parity and exclusion of validation/test IDs.
