# Chapter 2.2 — Retrospective Plot TF-IDF Feature and Regularization Study v0.4

## Objective

Assess whether sparse lexical representation and Ridge regularization choices alter the predictive relationship between cached movie-plot descriptions and (1) critic score, (2) audience score, (3) audience-minus-critic signed score gap, and (4) absolute score gap. This is retrospective association/prediction within a frozen historical population, **not historical pre-release forecasting**.

## Fixed data population and evidence

- Canonical film IDs: exactly 13,180; verified independently against the Phase 1C predictive roster under Phase 6S v0.5.1.
- Training = 9,002; validation = 2,297; final test = 1,881.
- Plot description availability = 13,169; missing = 11, maintained as empty-text vectors.
- Source choices frozen in Chapter 2.2 v0.2: TMDb preferred and OMDb fallback; 23 source-conflict flags; no accepted same-rank unresolved conflicts.
- v0.3 baseline is pinned and left unchanged: word (1,2), 25k features, Ridge alpha=10 versus mean dummy.

## New train-only candidate study

Representations (each `max_features=25000`, `min_df=3`, `max_df=.95`, normalized TF-IDF, lowercase Unicode accent stripping, sublinear TF):

1. Word unigram `(1,1)`.
2. Word unigram and bigram `(1,2)`.
3. Character n-grams at word boundaries `char_wb` `(3,5)`.

Ridge regularization alphas: `1`, `10`, `100`; intercept on, `solver=lsqr`, tolerance `1e-5`. Four distinct target outcomes. Vocabulary and IDF are fitted only within training-fold members; never on validation/test members.

Use three-fold **GroupKFold**, grouping exact text duplicates after whitespace normalization and case-folding. Film IDs with absent text receive unique groups rather than sharing one giant empty-text group. Each candidate's training out-of-fold predictions cover each of the 9,002 training films once. Rank candidate configurations by *pooled* training out-of-fold MAE separately for each outcome. Ties: RMSE then representation name then alpha. This is deliberately a compact first comparison, not an unconstrained optimization search.

## Validation-only comparisons

Fit four target-specific selected Ridge models on all 9,002 training films and transform the same 2,297 validation films. Report MAE/RMSE/R² per target and differences from the **frozen** v0.3 direct Ridge and dummy baselines. Additionally derive signed gap from the separately selected score predictions and absolute gap from its magnitude; compare with directly fit gap models without selecting from validation.

The validation cohort was examined in v0.3. Treat v0.4 as an exploratory extension with restricted tuning, **not an untouched external validation**. Do not use validation outcomes to revise candidates, alpha grids, grouping, target definitions, missing-text policies or source choices within this version. Final test is **never vectorized or scored**.

## Leakage, limitations, and further actions

- Cached plot descriptions were retrieved after film releases, and there is no certification they existed prior to theatrical release.
- Identity/split membership checks are strict; frozen upstream file hashes must match.
- The only predictors are the text TF-IDF features. Rotten Tomatoes review excerpts, Fresh/Rotten labels, TextBlob/VADER output, TMDb popularity/votes, targets, and target-derived columns are excluded from the design matrix.
- Train–validation exact duplicate-text overlap is quantified and reported; this diagnostic alone is not a full semantic-duplicate or temporal-provenance audit.
- The frozen last-test subset has been analyzed in other thesis branches and must not be called globally pristine.
- Metrics can be poor for the signed/absolute gaps. Avoid post hoc testing loops aimed at obtaining positive R².
- Later modifications require separately versioned outputs, new method registration, and an explicit explanation of whether a criterion was selected after viewing results.

## Expected audit

The independent verifier checks all source/output hashes, exact full-cohort counts, all selected training out-of-fold predictions and metrics, selection reproducibility from the candidate table, all validation metrics against recorded numerical predictions, fixed v0.3 baselines, reconstructed gap predictions, and absence of final-test film IDs from output predictions.
