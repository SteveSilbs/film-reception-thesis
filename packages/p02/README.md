# DMC Chapter 2.2 v0.6 — Targeted Train-Only Alternative Sparse-Model Assessment

**Status before local execution:** scripts and synthetic tests built; full canonical-data analysis NOT run here.

## Goal

Investigate the v0.5 observation that predictions are compressed toward their means, especially the signed and absolute critic–audience gaps. Compare a **small, preregistered, training-CV-only** set of alternative sparse estimators against the **frozen v0.4 character TF-IDF Ridge alpha=10** baseline. The v0.4 validation metrics are already known, so v0.6 deliberately does **not** score or inspect validation outcomes again. The final-test cohort is neither vectorized nor scored.

## Preconditions

From the repository root, ensure the v0.2 canonical text/target Parquets, the v0.3 and v0.4 scripts/artifacts, and verified v0.5 artifacts are all still present. The package uses the existing `scikit-learn`, `pandas`, `numpy`, `scipy`, `pyarrow`, `pytest` in `.venv_phase6s`. It imports the **existing** v0.4 builder and v0.3 validator; do not delete them.

## Install/extract (Windows PowerShell)

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_TFIDF_Alternative_Models_v06.zip" -DestinationPath . -Force
```

## Tests

```powershell
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_tfidf_alternative_models_v06.py
```

## Run (TRAIN grouped CV only)

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_tfidf_alternative_models_v06.py --root .
```

Expected status in report: `PASS_V06_TRAIN_ONLY_ALTERNATIVE_MODELS`.

## Independent verification

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_alternative_models_v06.py --root .
```

Expected status: `PASS_V06_ALTERNATIVE_MODELS_VERIFY`.

## Fixed model candidate set

- **Frozen comparator:** v0.4 `char_wb_3to5` TF-IDF (max_features 25,000), Ridge alpha=10, grouped 3-fold training OOF.
- **LinearSVR:** C=0.1 and C=1.0; epsilon=0.05 in **training-fold standardized target units**; squared epsilon-insensitive loss.
- **SGDRegressor Elastic Net:** alpha=0.0001 and alpha=0.001; l1_ratio=0.15; `penalty='elasticnet'`, squared loss. **This is not exact coordinate-descent `ElasticNet`.**
- For all new alternatives, fit a **separate model for each target and fold**, standardizing its target **using only the fit portion** of that fold and reversing scaling after inference.
- Refit the TF-IDF vocabulary on **fit-fold texts only** and transform the holdout fold. Group exactly identical nonempty descriptions in the same fold; empty texts are unique per film.
- Candidate ranking by **pooled training OOF MAE**. Compare against frozen v0.4 Ridge training OOF (not its validation scores).
- Model-change gate: minimum **1% relative MAE gain** versus frozen Ridge, on training OOF only. Below this threshold retain Ridge as the reference even if another model ranks first.
- Diagnostics include R², RMSE, prediction standard deviation, prediction bias, convergence warning counts, and **descriptive** MAE for training OOF films with actual absolute gap >=40 points. The large-gap diagnostic does not determine model selection.

## Files produced

Directory: `reports/chapter2/tfidf_alternative_models_v06/`

- `cv_results.csv`: five candidates x four targets; all metrics based on training OOF only.
- `selected_train_only.csv`: minimal train-CV MAE candidate plus the 1% change-gate decision per target.
- `train_oof_predictions.csv`: training-film IDs and all alternative-model OOF predictions, without description text.
- `cv_fold_audit.csv`: fold sizes, vocabulary sizes and convergence-warning counts.
- `model_readiness.json`: target-by-target reference recommendations, no validation/test choice.
- `report.json`: statuses, frozen provenance hashes and emitted-file hashes.
- `summary.txt`: concise results.

## Critical interpretation restrictions

The descriptions were collected retrospectively and are not certified historically available pre-release. The 1,881-film original final-test partition is not globally pristine in the larger thesis because prior research has evaluated it; v0.6 adds **no** final-test access. None of these CV model-comparison results establishes future performance; past validation has been inspected and must not influence v0.6 candidate design. Treat improvements under 1% as insufficient for a model change. Do not infer causal effects from these regressions.

## After running

Upload `report.json`, `summary.txt`, `selected_train_only.csv`, `cv_results.csv`, and `cv_fold_audit.csv`. Do not upload text Parquets or prediction CSV unless needed to debug a verification mismatch.

This build refuses to overwrite any existing v0.6 output; if rerunning, preserve/archive your first v0.6 results and document any change rather than silently deleting/replacing them.
