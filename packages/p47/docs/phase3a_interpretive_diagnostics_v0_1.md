# Phase 3A v0.1 — Final Results Consolidation, Error Analysis & Interpretive Diagnostics

## Purpose

Phase 3A begins only after the Phase 2C primary test has been consumed and locked. Its purpose is to understand the already-observed results without reopening model development.

## Hard boundary

Phase 3A performs **zero estimator fits**. It does not search hyperparameters, select features, select model families, change class weights, tune classification thresholds, or fit probability calibration. The Phase 2C primary metrics remain authoritative.

## Inputs

The build verifies the complete Phase 1A through Phase 2C output-hash chain before analysis. It then uses:

- Phase 1A metadata backbone for human-readable film titles in error tables;
- Phase 1B 37-feature core matrix for target-free subgroup and covariate-shift descriptions;
- Phase 1C split assignments and outcomes;
- Phase 2A selected-family inner-validation summaries;
- Phase 2B validation scores and row-level predictions for the three ultimately selected specifications;
- Phase 2C locked final-test scores and row-level predictions;
- Phase 2C primary-test consumption/compliance records.

## Diagnostics

### 1. Results timeline

For each task, consolidate the selected model's Phase 2A inner-temporal mean, Phase 2B 2015–2018 validation value, and Phase 2C 2019–2023 final-test value. Validation-to-test change is descriptive and cannot trigger model changes.

### 2. Final-test uncertainty

A deterministic post-primary nonparametric bootstrap (2,000 replicates, seed 750) estimates percentile 95% intervals for each frozen primary metric. Classification bootstraps are stratified by the observed actual class so all classes remain represented. No model is refit during bootstrap.

### 3. Classification error analysis

For the primary three-class task and the polarization task, report confusion counts/rates and per-class precision, recall, F1, and support from the locked final predictions.

For the primary three-class task, summarize prediction confidence and list the 25 highest-confidence incorrect predictions with film title, scores, actual/predicted class, class probabilities, and selected preexisting metadata.

For polarization, summarize predicted-probability bins against observed polarization rates. This is a **diagnostic reliability description only**, not a fitted calibration procedure.

### 4. Regression residual analysis

For continuous score gap, compute residual = predicted gap − actual gap, absolute error, bias, MAE, RMSE, median absolute error, and 90th/95th-percentile absolute error overall and by release year. List the 25 largest absolute errors with identity and score context.

### 5. Validation-to-test distribution shift

Describe changes in actual reception-class proportions, polarization rate, score-gap center, and mean critic/audience scores from 2015–2018 to 2019–2023.

For all 37 frozen core predictors, describe validation-to-test covariate shifts. Numeric/binary features use mean/rate differences and standardized mean differences; categorical variables use total-variation distance plus level-specific rate differences. Release year is explicitly marked as a structural temporal feature.

### 6. Post-primary subgroup diagnostics

Using only predictor-defined groups that existed before the final test, report frozen-model performance by:

- release year;
- English / non-English / missing language group;
- MPA group;
- TMDB U.S. theatrical release pattern;
- fixed runtime bands (≤90, 91–120, >120 minutes);
- genre-count bands (0, 1, 2, 3+);
- every Phase 1B core genre indicator.

A subgroup requires at least 50 films, and classification subgroups must contain all classes required by the corresponding primary metric, before a subgroup metric is shown. These rows are explicitly **post-primary exploratory** and cannot redefine the primary result.

## Interpretation rule

Phase 3A can explain where errors occurred and whether the validation/test populations differ, but it cannot use those observations to produce a second primary final test. Later calibration, alternate thresholds, expanded predictors, revised-scope populations, or alternate model specifications must be separately versioned and labeled sensitivity/robustness/exploratory analyses.
