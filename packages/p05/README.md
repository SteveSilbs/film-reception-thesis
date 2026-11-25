# DMC Chapter 2.2 v0.5 — TF-IDF Diagnostics and Model-Readiness

This is the next step after the verified **`PASS_V04_TFIDF_SELECTION_VERIFY`**. It studies *why* the signed/absolute critic–audience-gap models had negative validation R², using the existing 13,180-film retrospective plot-description dataset. It does **not** train or select a new regression model and does **not** inspect the final test partition.

## Prerequisites

- Project root: `C:\Users\steph\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis`
- Existing `.venv_phase6s` with Python 3.13, NumPy, pandas, PyArrow, scikit-learn and pytest.
- Verified v0.2 plot corpus + targets Parquet, v0.4 config and all six frozen v0.4 results, including `selected_train_oof_predictions.csv` and `validation_predictions.csv`.
- A v0.4 report that exactly matches the frozen SHA-256 (`54dfba3594f1e78522c002aa3c6ca7030bb24a43281b69762c97ab404f4e8fdb`).

The v0.4 build and independent verifier were already confirmed in your preceding session. If any source hash differs, the v0.5 builder will **stop**, rather than silently re-estimating results on altered data.

## Run in PowerShell

```powershell
# Run from the DMC repository root
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_TFIDF_Diagnostics_v05.zip" -DestinationPath . -Force

.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_tfidf_diagnostics_v05.py

.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_feature_selection_v04.py --root .

.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_tfidf_diagnostics_v05.py --root .

.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_diagnostics_v05.py --root .
```

**Expected status:** `PASS_V05_TFIDF_DIAGNOSTICS_NO_MODEL_SELECTION`, followed by `PASS_V05_TFIDF_DIAGNOSTICS_VERIFY`.

### Where the results go

`reports\chapter2\tfidf_diagnostics_v05\`

Upload these small, **aggregate-only** files:

1. `report.json` and `summary.txt`
2. `target_shift.csv` and `prediction_error_summary.csv`
3. `gap_error_decomposition.csv` and `gap_magnitude_errors.csv`
4. `text_feature_coverage.csv` and `text_length_error_bands.csv`
5. `diagnostic_decisions.json`

No review excerpts, plot text, target rows, per-film IDs or large Parquet files need to be uploaded.

### If you need to rerun

The code **refuses to overwrite** an existing v0.5 output. Preserve that output as an immutable run and create a separately versioned patch if a substantive correction is needed.

## What these results can and cannot establish

The experiment freezes all previously selected model configurations. It quantifies target shift, errors and shrinkage, relative error in large-gap films, and feature coverage; it does not establish that those mechanisms caused predictive failure. The train OOF residuals were obtained with smaller fit folds than the full-train model used on validation. This is not an apples-to-apples paired generalization experiment. Historical pre-release availability of cached descriptions remains **unverified**; this research is *retrospective*.

The 1,881 films in the prior thesis final-test cohort are not transformed, predicted, or scored by this diagnostic. That cohort was used in other thesis branches; it should not be described as globally untouched.

See `docs/chapter2/CHAPTER2_2_TFIDF_V05_DIAGNOSTICS_PROTOCOL.md` for definitions and constraints.
