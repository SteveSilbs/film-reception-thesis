# DMC Chapter 2.2 v0.7 — Train-OOF Paired Uncertainty and Model Closeout

**Purpose.** Analyze whether the small v0.6 LinearSVR (`C=0.1`) improvements over the already-frozen v0.4 character n-gram Ridge (`alpha=10`) are consistent. Preserve v0.6's *prespecified 1% training-OOF MAE change rule*: all four targets retained Ridge, and v0.7 **will not reverse that decision**.

This is a retrospective plot-text analysis. No plots are certified to have been available before a film's release. No new models are fit, selected, or promoted. **No validation or final-test rows are loaded, vectorized, predicted, or scored by v0.7.** The full thesis final-test data have been seen in earlier research branches; this is not a new untouched test set.

## Extract (Windows PowerShell)

From `C:\Users\steph\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis`:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_TFIDF_Uncertainty_Closeout_v07.zip" -DestinationPath . -Force
```

Requires existing v0.2 Parquets, v0.4 selected TRAIN OOF predictions, verified v0.6 artifacts, and `.venv_phase6s` with NumPy, pandas, PyArrow, scikit-learn, pytest. SHA-256 of pinned prerequisites is checked on execution.

## Validate package

```powershell
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_tfidf_uncertainty_closeout_v07.py
```

Expected: `18 passed`. This includes an in-memory synthetic end-to-end build-and-independent-verify test (the actual data never leave your machine).

## Build

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_tfidf_uncertainty_closeout_v07.py --root .
```

Expected: `PASS_V07_TRAIN_OOF_UNCERTAINTY_CLOSEOUT`. This script is **write-once**: it refuses to overwrite existing v0.7 output files. It writes only to `reports/chapter2/tfidf_uncertainty_closeout_v07/`.

## Independently verify

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_tfidf_uncertainty_closeout_v07.py --root .
```

Expected: `PASS_V07_TRAIN_OOF_CLOSEOUT_VERIFY`. The verifier recomputes grouped paired bootstrap percent-change intervals and all 12 per-fold error comparisons using existing out-of-fold predictions. It does not fit any models.

## Outputs

- `paired_bootstrap.csv`: one row per target, direct paired comparison of frozen Ridge and fixed LinearSVR `C=0.1`; observed % MAE improvement; 95% percentile bootstrap interval; **descriptive**, post-selection bootstrap probabilities.
- `fold_consistency.csv`: 3 folds x 4 targets, using *exact* v0.6 GroupKFold text grouping/order to evaluate paired MAE consistency. These are non-temporal, grouped folds.
- `closeout_decisions.json`: **retain Ridge for all four targets**, without promotion based on retrospective bootstrap intervals.
- `report.json`: output hashes, pinned input hashes, status, data-access scope, limitations.
- `summary.txt`: concise findings.

## Fixed statistical design

1. Read **TRAIN rows only** from corpus and targets Parquet using the `split == train` filter, and load existing v0.4 Ridge and v0.6 LinearSVR `C=0.1` training-OOF CSVs. Require exact film-ID parity and pinned SHA-256 hashes.
2. Compute paired film-level absolute errors; positive % improvement is `100 * (MAE_Ridge - MAE_SVR) / MAE_Ridge`.
3. Construct resampling clusters by case-folded, whitespace-normalized exact plot text. Blank plots remain independent film clusters. Sample the same clusters for Ridge and SVR; keep duplicated-plot films together.
4. Repeat 2,000 times with fixed seed 5307, use percentile 2.5/97.5% limits. Report descriptive probabilities only. Because the comparator was identified in v0.6 after looking at the training data, the intervals are **not confirmatory** and must not be interpreted as unbiased post-selection inference.
5. Reconstruct v0.6's grouped 3-fold assignment (not chronological forward-chaining) and report comparative fold MAE. A small gain in random/grouped training CV can fail on temporally later films.
6. **Do not change the model**: the 1% pooled training OOF MAE threshold was not met for any target in v0.6. v0.7 does not revisit validation or final-test performance.

**Interpretation limits:** This is a descriptive robustness check of a previously observed training-CV difference, not an independent replicated experiment. No prospective pre-release forecast, statistical significance claim, external-validation claim, or causal result follows from this package. Catastrophically poor SGD configurations in v0.6 are model-configuration/optimization failures, not grounds to declare the Elastic Net family fundamentally inferior.

**Send back:** `report.json`, `summary.txt`, `paired_bootstrap.csv`, `fold_consistency.csv`, `closeout_decisions.json`.
