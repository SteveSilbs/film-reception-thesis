# DMC Chapter 2.2 v0.4 — Training-CV TF-IDF Feature Selection and Validation

This package advances the **retrospective cached-plot-description** four-target study after the user's `PASS_V03_TFIDF_BASELINE_VERIFY`. It does **not** certify that cached plot descriptions were available before release. It does **not** modify any v0.2/v0.3 artifacts or the frozen predictive-model pipeline.

## Prerequisites

Run from the repository root `C:\Users\steph\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis` using the already-configured `.venv_phase6s` environment (Python, NumPy, pandas, PyArrow, scikit-learn, pytest).

- The frozen v0.2 plot corpus and four-target Parquet files exist under `data/processed/`.
- The unchanged v0.3 TF-IDF configuration, builder script, `report.json`, and `validation_metrics.csv` exist.
- The independent v0.3 verifier has already reported `PASS_V03_TFIDF_BASELINE_VERIFY`.
- The v0.4 specification pins exact v0.2 corpus/target SHA-256 hashes and the original v0.3 specification and metrics hashes.

## PowerShell execution

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_TFIDF_Feature_Selection_v04.zip" -DestinationPath . -Force

.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_tfidf_feature_selection_v04.py

.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_baseline_v03.py --root .

.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_tfidf_feature_selection_v04.py --root .

.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_feature_selection_v04.py --root .
```

Expected build status: `PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY`.

Expected verification status: `PASS_V04_TFIDF_SELECTION_VERIFY`.

The package contains 18 unit tests, including a PyArrow availability test. In the authoring environment, 17 passed and one PyArrow-dependent test was skipped. The complete corpus cannot be executed without the user's local Parquet files.

## What is tested

1. **Exactly 13,180 films**, with the original Phase 1C memberships: 9,002 train / 2,297 validation / 1,881 test.
2. **Three sparse TF-IDF feature representations**, 25,000 features maximum each: word unigrams, word unigrams+bigrams, and character `char_wb` 3–5-grams.
3. **Three fixed regularization strengths:** Ridge `alpha` 1, 10, 100; 9 candidate combinations per target.
4. **Training-only GroupKFold (3 folds)** with identical normalized nonempty descriptions grouped together, including vocabulary/IDF re-fitting independently on every CV fold.
5. **Target-specific selection based only on pooled out-of-fold training MAE**, with deterministic ties resolved by RMSE, representation name, then alpha.
6. **Validation evaluation** of the four selected target-specific models and two derived score-gap alternatives. All compared to the unchanged v0.3 dummy/Ridge metrics.
7. **Train/validation identical-plot diagnostic** (only aggregate SHA-256 fingerprint counts exported; no plot text or per-film hashes exported).
8. **No final-test prediction, vectorization, tuning, or evaluation.** All 1,881 test films remain reserved within this study.

The prior final-test population has appeared in other thesis work and is **not globally pristine**. The validation cohort was already inspected under v0.3, so new validation findings are not an independent pre-registered test of the modeling family.

## Output directory

`reports/chapter2/tfidf_feature_selection_v04/` contains:

- `cv_results.csv`: 36 model/target combinations, scored by training-only out-of-fold prediction.
- `selected_configs.csv`: one selected configuration per each of four targets, with training-CV metrics.
- `validation_metrics.csv`: four directly fitted regressors + two derived-gap models, including delta versus v0.3 Ridge and dummy MAE.
- `validation_predictions.csv`: numerical predictions for the 2,297 validation films only.
- `selected_train_oof_predictions.csv`: numerical out-of-fold predictions for the 9,002 training films only, used by the independent verifier.
- `duplicate_text_audit.json`: aggregate train–validation identical-description statistics.
- `report.json` and `summary.txt`: configuration, hashes, QA, results, interpretation warnings.

**Please upload** `report.json`, `summary.txt`, `selected_configs.csv`, `validation_metrics.csv`, and `duplicate_text_audit.json` when complete. Do not upload the raw cached plot-text corpus; some descriptions may be third-party copyrighted material.

## Reproducibility and interpretation

All results are from **retrospective plot descriptions as observed in current caches** and cannot be described as historical pre-release forecasts. The four targets are related: signed and absolute gaps derive from critic and audience scores. The numerical outputs distinguish independently fitted direct gap regressors from gaps constructed using independently selected score predictors.

No previous reports or models are overwritten. The builder refuses to overwrite an existing v0.4 output; if a new run is needed, create a new separately versioned study.
