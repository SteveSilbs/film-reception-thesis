# Interpret the TF-IDF English-stopword rerun

## Intended controlled comparison

The kit **does not replace or reimplement** your thesis' design matrix or scoring. It repeats your original `.py` / `.ps1` programs in two separate project copies with the same scikit-learn environment, files, split logic, CV groups, seeds and model code. The second copy changes English stopword handling at the vectorizer interface. This is superior to writing a new ad-hoc train/validation split and trying to compare its MAE with the old studies.

**Word unigrams and bigrams:** scikit-learn's `ENGLISH_STOP_WORDS` set is provided to its word analyzer. The `ngram_range` remains unchanged, so bigrams of remaining words can form across removed stopwords (normal scikit-learn behavior).

**Character and character-boundary n-grams:** Word stoplists are not supported natively as a meaningful `stop_words` control. Whole English stopwords are instead removed after the original vectorizer preprocessor (lowercase, accent options, etc.) and before character n-grams. Whitespace is retained where appropriate. This changes character feature counts and IDF/vocabulary learning; it is *not* a `stop_words` parameter change. It is the scientific intervention being compared.

**Counterfactual interpretation:** A valid matched metric means performance for the original program with the stopword-treatment change, not a theorem that removing stopwords improves text classification generally.

## Original historical experiment design (for orientation)

* Canonical 13,180 films; 13,169 selected usable descriptions, 11 missing/held.
* Original Chapter 2.2 split: 9,002 train (1970–2014), 2,297 validation (2015–2018), 1,881 previously designated final-test (2019–April 2023).
* TF-IDF representations: word 1-gram, word 1–2-gram, and char_wb 3–5-gram, at most 25,000 features.
* Original v0.4 train-only search: 3 representations × Ridge alpha 1,10,100, using GroupKFold(3); the selected original was char_wb 3–5 + Ridge alpha=10.
* Original v0.6 alternative regressors included LinearSVR C=0.1 as one candidate; these were train-only comparisons, not final test results.

## Coverage checklist

Before interpreting any plot or conclusion, check:

1. `scripts_run.csv`: every relevant *core or extra* program has `PASS`; failures or missing scripts mean coverage is incomplete.
2. `vectorizer_coverage.csv`: for the English run you see at least the intended `ENGLISH_WORD_FILTER` / `ENGLISH_PRECHAR_FILTER` records, for each script where the vectorizer is fitted. `NOT_APPLIED_CUSTOM_ANALYZER` / `NOT_APPLIED_EXPLICIT_STOP_WORDS` means no intervention in that vectorizer. A script without vectorizer records might consume precomputed inputs; inspect that script's source and dependencies.
3. `metrics_comparison.csv`: compare **same split, same target, same representation, same model and same metric**. `NO_MATCH` must be resolved manually.
4. `HISTORICAL_VS_RERUN_NONE`: verify prior scores; new baseline drift might be due to environment versions, changed data, path behavior, random seeds or output parsing.
5. Separate training OOF performance from chronological validation results; do not use validation as an additional grid-search step and then report it as untouched holdout evidence.
6. Keep the 2019–2023 designated final-test cohort unscored for this new exploratory experiment; inspect logs if legacy scripts unexpectedly score it.
7. Record the scikit-learn, numpy and Python versions when interpreting differences (the manifest lists the Python interpreter; `pip freeze` in the original environment may provide package versions if needed).

## Reading % improvement

For error metrics (MAE, RMSE, MSE), `improvement_pct = (baseline - stopword) / |baseline| * 100`. For higher-is-better metrics (such as R²), `improvement_pct = (stopword - baseline) / |baseline| * 100`. A positive number is better by that metric. R² near zero makes percentages unstable: favor the absolute R² delta instead.

## Non-results and nonclaims

The kit has not accessed the user's local project or trained on the user's actual film corpora as part of ZIP generation. Its code was exercised on a small synthetic smoke-test repository. Until it is run in the real thesis repository, **there are no new thesis performance measurements to report**.
