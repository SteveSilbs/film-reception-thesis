# Phase 3B v0.1 — Interpretive Figures, Tables & Post-Primary Sensitivity

## Status

Phase 3B begins only after the Phase 2C primary final test has been consumed and Phase 3A has closed. It is **not** a continuation of primary model development.

The locked Phase 2C ±10 reception-direction result remains authoritative regardless of any Phase 3B finding.

## Objectives

Phase 3B has four bounded objectives:

1. Create reproducible, publication-oriented figures and compact technical tables from the locked results.
2. Execute the ±5 and ±15 score-gap thresholds that were predeclared in Phase 1C as **post-primary target-definition sensitivity analyses**.
3. Test whether performance/error severity changes when evaluation is restricted to films with progressively stronger archived critic-review support, without using review support as a predictor.
4. Quantify original-feature permutation importance for the exact frozen HGB specifications on validation and final-test eras as **post-primary interpretive associations**, not causal effects.

## Model-fit accounting

Phase 3B permits exactly ten estimator fits, all after the primary test has already been consumed:

- 4 target-definition sensitivity fits:
  - T=5, fit 1970–2014 → evaluate 2015–2018;
  - T=5, fit 1970–2018 → evaluate 2019–2023;
  - T=15, fit 1970–2014 → evaluate 2015–2018;
  - T=15, fit 1970–2018 → evaluate 2019–2023.
- 6 exact frozen-specification refits for permutation importance:
  - 3 frozen tasks on 1970–2014 → 2015–2018;
  - 3 frozen tasks on 1970–2018 → 2019–2023.

The six interpretive refits must reproduce the already-recorded Phase 2B/2C primary metrics before permutation importance is computed. A mismatch is a hard failure.

No Phase 3B model fit can replace, retune, or revise a Phase 2C primary result.

## Gap-threshold sensitivity

T=5 and T=15 were specified before model fitting in Phase 1C. Phase 3B changes only the target-definition threshold. It carries forward the exact HGB family and hyperparameters frozen for the T=10 primary task.

There is no threshold-specific hyperparameter search. The purpose is robustness to the substantive definition of "similar reception," not optimization at each threshold.

The official T=10 rows in the sensitivity table are copied from the locked Phase 2B/2C records and are not refitted for this analysis.

## Critic-review-support sensitivity

The canonical Phase 0 cohort already contains archived critic-review counts reconstructed from the Rotten Tomatoes critic-review file. Those counts remain prohibited as predictors.

Phase 3B reports the performance of the **already-frozen predictions** after restricting evaluation to films with at least 5, 10, 20, or 40 archived critic reviews. It also reports review-support profiles for the largest/highest-confidence errors.

This is an asymmetric measurement-reliability analysis: the 2023 source does not provide a comparable audience-rating count, so Phase 3B must not claim symmetric critic/audience score reliability.

## Permutation importance

Permutation importance is calculated at the original 37-feature level by permuting one original predictor column at a time through the full fitted pipeline. This avoids treating one-hot dummy columns as separate conceptual features.

For each task, importance is computed separately for:

- the exact frozen specification fitted on 1970–2014 and evaluated on 2015–2018;
- the exact frozen specification fitted on 1970–2018 and evaluated on 2019–2023.

The reported quantity is the mean decrease in the task's primary score when the feature is permuted. For regression, the scorer is negative MAE, so positive importance corresponds to an increase in MAE after permutation.

Permutation importance is predictive/associational. It is not a causal effect, and correlated predictors can share or mask importance.

## Figures

Phase 3B generates PNG (300 dpi) and SVG versions of 13 figures:

1. primary performance timeline;
2. final-test primary confusion matrix;
3. final-test primary per-class recall/F1;
4. reception-direction outcome shift;
5. U.S. release-pattern shift;
6. regression MAE by year;
7. regression bias by year;
8. primary confidence versus observed accuracy;
9. polarization probability diagnostic;
10. T=5/T=10/T=15 sensitivity;
11–13. final-test permutation importance for the three frozen tasks.

## Explicitly deferred sensitivities

Phase 3B does not fit probability calibration or tune a different classification decision threshold. Those require a separately versioned protocol that uses pre-test validation data for fitting and keeps the official Phase 2C metrics unchanged.

Similarly, expanded secondary-predictor models and any future corpus rebuilt after Phase 0B identity/scope adjudication must be separate post-primary sensitivity/reproducibility analyses.

## Interpretation rule

Phase 3B may strengthen or weaken confidence in robustness, identify which variables carry predictive information, and improve presentation of the locked results. It may not redefine the primary endpoint, select a replacement model, or erase weak/null findings.
