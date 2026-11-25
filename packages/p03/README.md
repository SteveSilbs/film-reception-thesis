# DMC Chapter 2.2 v0.3 — First Retrospective Plot TF-IDF Baselines

This package begins the four-target **retrospective** TF-IDF regression study from the user-verified v0.2 corpus. It never modifies the original master, predictive models, frozen train/validation/test split, or Phase 6S outputs. The source-cache plot descriptions have **not** been certified to exist before movie release.

## Prerequisites

The prior v0.2 corpus must already pass `PASS_V02_CORPUS_VERIFY` (confirmed in the user's latest run). The required files are:

- `data/processed/chapter2_2_plot_corpus_v02.parquet`
- `data/processed/chapter2_2_four_targets_v02.parquet`
- `reports/chapter2/tfidf_plot_corpus_v02/report.json`

They are pinned to exact SHA-256 digests in `config/chapter2_2_tfidf_word_baseline_v03.json`; mismatches stop the build.

Requires Python 3.13, pandas, numpy, pyarrow, scikit-learn, pytest. In the existing `.venv_phase6s` environment run once:

```powershell
.\.venv_phase6s\Scripts\python.exe -m pip install scikit-learn
```

## Windows PowerShell (repository root)

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_TFIDF_Baseline_v03.zip" -DestinationPath . -Force
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_tfidf_baseline_v03.py
.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_tfidf_baseline_v03.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_baseline_v03.py --root .
```

Expected build status: `PASS_V03_RETROSPECTIVE_TFIDF_TRAIN_VALIDATION_ONLY`

Expected independent verifier: `PASS_V03_TFIDF_BASELINE_VERIFY`

## Outputs

`reports/chapter2/tfidf_word_baseline_v03/`:

- `validation_metrics.csv` (10 fixed model–target comparisons)
- `validation_predictions.csv` (only 2,297 validation films, numeric predictions, no review text or plot text)
- `report.json` (input hashes, output hashes, feature counts, methods, limitations)
- `summary.txt` (readable model results)

Upload `report.json`, `summary.txt`, and `validation_metrics.csv` for interpretation. Do not upload raw plot descriptions; they may contain licensed third-party text.

## Frozen experimental protocol

- **13,180 film population**; train 9,002, validation 2,297, and frozen final test 1,881.
- **Missing-text policy:** 7 training, 4 validation descriptions absent. Keep every film and pass empty string through the train-fitted TF-IDF vocabulary, producing an all-zero sparse vector. This is not an estimate of actual text.
- **Features:** word (1,2)-gram TF-IDF, `min_df=3`, `max_df=0.95`, `max_features=25,000`, `sublinear_tf=True`, lowercasing and unicode accent stripping; IDF learned only on **training** records.
- **No feature leakage:** only cached plot text is vectorized. No critic reviews, sentiment scores, TMDb votes, target fields, or target-derived features enter the regressors.
- **Four independently fitted targets:** `critic_score`, `audience_score`, `signed_gap_audience_minus_critic`, `absolute_gap`.
- **Baseline estimators:** constant-mean DummyRegressor and Ridge alpha 10.0 on exactly the same input matrix. Also compare two algebraically derived gap predictions from the two separate Ridge score models.
- **Validation metrics:** MAE, RMSE, and R² for 10 model/target combinations. No hyperparameter selection or final-test evaluation in this run. No clipping of score predictions.
- **Conflicts:** 23 source-choice conflict flags are carried through as supplied by the frozen target-blind v0.2 corpus. Exclusion sensitivity is deferred, not secretly done.

## Governance

Existing predictions/results are not overwritten. If v0.3 outputs already exist, the builder fails closed; archive or explicitly version a new analysis before rerunning. Historical text provenance and selection bias remain unresolved. The original frozen final test split may have been examined in other thesis research and should not be presented as a pristine new holdout.
