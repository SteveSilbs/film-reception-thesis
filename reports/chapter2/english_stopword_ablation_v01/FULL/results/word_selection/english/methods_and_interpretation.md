# Methods and reporting notes

The film corpus was matched by `film_id` to the canonical Phase 1C split. Of these, 8,995 films entered train-only 3-fold randomized CV, 2,293 were reserved for a single post-selection validation evaluation, and 1,881 final-test films were not transformed, modeled, or evaluated. Within each CV fold, a word-and-bigram TF-IDF vocabulary was fitted exclusively to the fold-training documents. Candidate methods were Ridge on sparse TF-IDF, training-fold `f_regression` feature selection, and TruncatedSVD latent features. The model with smallest training-CV average MAE was considered the unconstrained winner; the unreduced TF-IDF reference was retained unless the CV advantage met the preregistered 1% threshold. 

## Model selection and validation

Unconstrained CV choice: **tfidf_svd200_ridge**. Retained choice: **tfidf_svd200_ridge**. One final fit on all training films preceded the separate validation comparison of the unreduced reference, the best-SVD candidate, and the best supervised-selection candidate. 

Paired percentile bootstrap resampled film-level differences in absolute validation error; a positive baseline-minus-challenger difference favors the challenger. Neither an observed small MAE advantage nor a confidence interval crossing zero justifies a claim of robust predictive superiority. 

## Limitations

Retrospective plot descriptions: availability before the theatrical release has NOT been established. No prerelease predictive claim permitted.
Cross-validation was shuffled inside the original training cohort rather than restricted to forward-in-time folds. Selected terms and weights describe associations, not causal effects.
