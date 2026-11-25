# Chapter 2.2 v0.3 — Four-target retrospective TF-IDF baseline protocol

## Design and estimands

This phase answers whether a fixed sparse word n-gram representation of cached plot descriptions is associated with film reception outcomes in the **frozen** 13,180-film DMC cohort. The corpus is **retrospective**, not historically certified as available before theatrical release. Results cannot substantiate pre-release forecasting claims.

The four outcomes are independent regression targets:

1. critic_score (0–100)
2. audience_score (0–100)
3. signed_gap_audience_minus_critic = audience_score − critic_score
4. absolute_gap = |signed_gap_audience_minus_critic|

As a structural check, predictions of the two score outcomes also induce a signed and an absolute gap. These are compared against directly trained gap regressions. No actual critic/audience outcome is used as an input for any regression.

## Cohort and fit/validation policy

The exact v0.2 film membership and Phase 1C split assignment is maintained. Of 13,180 films, 13,169 have usable descriptions; 11 are absent: 7 training, 4 validation, and none in final test. Missing descriptions are encoded as empty strings in the vectorizer (zero sparse rows) to preserve all film rows. Results may differ from a complete-case analysis; a later predefined sensitivity may exclude no-text cases.

The frozen test partition has 1,881 films. It is not fitted, transformed, scored, or used to choose features or models here. The train and validation split has 9,002 and 2,297 films. The vocabulary, IDF values, and Ridge parameters are learned only from training. No cross-fold feature leakage is possible because there is no cross-validation in this initial fixed baseline. The final-test cohort is not guaranteed pristine in the history of the wider thesis.

## Pre-registered preprocessing / models

Word n-grams (unigrams and bigrams), lowercased, accent-stripped, >=2 Unicode word characters; TF-IDF with `min_df=3`, `max_df=0.95`, at most 25,000 features, sublinear term frequency, and L2 normalization. The baseline is the training-set target mean, replicated on validation. The first linear model is Ridge with alpha=10, fit_intercept=true, solver=lsqr, tol=1e-5; fixed, not selected for good results.

Metrics are MAE, RMSE, R² on validation with the exact same sample across all four targets, including the 11 missing-text films split between train and validation. No thresholding, clipping, target transformations, or text-based feature selection using the outcome.

## Integrity requirements

- Frozen SHA-256 checks for both input Parquets and v0.2 report linkage.
- Unique film IDs, exact 13,180 membership and split counts, one-to-one corpus/targets join, four-target arithmetic checks.
- Text presence flags reconcile and historical pre-release verification flags remain false.
- Validation predictions contain only the 2,297 validation IDs and numeric scores; no plot text.
- Independent verifier cross-checks every reported metric against the saved predictions and outcomes, validates hashes, and checks derived gap arithmetic.
- The old v0.2 corpus, previous predictive results, and Phase 6S datasets remain unchanged.

## What is *not* established

This package is not a comprehensive TF-IDF hyperparameter search, a controlled comparison against stronger metadata baselines, an external validity test, a historically justified pre-release prediction system, or a final-test model-selection exercise. The 23 source-conflict flags and descriptive text provenance issues warrant future sensitivity analyses. All outputs are an additive post hoc research branch.
