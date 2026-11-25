# DMC Phase 6S v0.5 — Film-level sentiment robustness

This is the **next phase after v0.4**, based on the report already completed for 13,180 canonical films and 949,675 scored excerpts. It is **additive**: existing Phase 6A, 6A-R, 6S v0.1–v0.4, predictive models, and optional human-annotation files are **not written to**.

## Install / run (PowerShell, from your repository root)

Extract `DMC_Phase6S_v05_Robustness.zip` into the **repository root**, preserving the ZIP's `scripts/`, `tests/`, `config/`, and `docs/` subfolders.

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Phase6S_v05_Robustness.zip" -DestinationPath . -Force

.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_phase6s_robustness_v05.py

# Confirm the previous v0.4 build is still intact.
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v04_outputs.py --root .

# New analyses (this fails rather than overwriting existing v0.5 results).
.\.venv_phase6s\Scripts\python.exe scripts\build_phase6s_robustness_v05.py --root .

# Independently check v0.5 output hashes, identities, counts, CSV/JSON consistency.
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v05_outputs.py --root .
```

The package relies on **NumPy, pandas, PyArrow, pytest** already installed in `.venv_phase6s`. The full study needs your locally generated v0.4 Parquet frame; it cannot be reproduced from the uploaded v0.4 summary/CSV files alone.

## What is estimated

1. **S4: formal discovery/replication difference**, using separate-period OLS with exactly the v0.4 covariates, comparing the *raw-unit* coefficients across periods with 999 stratified film-level bootstrap draws. TextBlob and VADER are tested separately; Benjamini–Hochberg adjusts their two p-values. A parallel 1-within-era-SD effect difference is reported descriptively, because predictor distributions differ by era. These are observational comparisons, not causes or forecasts.
2. **S4: retrospective 5-fold held-out fit**, using deterministic film-level splits *within each era*: baseline Tomatometer/genre/era/review-support controls vs adding TextBlob, VADER, or both. Reports out-of-fold R²/MAE and increments relative to the same baseline. All predictors originate post-release; **do not interpret as pre-release prediction**.
3. **S5: Top Critic difference stability**, equal-film-weight paired contrasts with ≥3, ≥5, and ≥10 reviews of **each** critic type. Uses normal-approximation intervals for these *exploratory* review-support sensitivity analyses. The ≥3 point estimates must exactly reproduce v0.4; v0.4's 499-replicate bootstrap remains the primary inference for S5.
4. **S3: negative-result closeout**, directly from v0.4's BH-adjusted findings. There is no refitting, specification search, or selective rewriting of S3.

## Outputs

All new files appear under `reports\phase6s\v05_robustness\`:

- `s4_era_comparison.csv` — two direct historical contrast tests, confidence intervals, BH q-values
- `s4_heldout_cv.csv` — eight same-fold out-of-fold comparisons across methods/periods
- `s5_review_support.csv` — 18 support-threshold sensitivity estimates
- `s3_closeout.json` — formal unchanged-v0.4 negative-result closeout
- `report.json` — all results, pinned hashes, and methodology restrictions
- `summary.txt` — concise report

`report.json` is the most useful upload, along with `summary.txt` and the three CSV files. **Do not upload large film Parquet files or private reviewer annotation CSVs.**

## Integrity and reversibility

- Pin and verify the exact v0.4 frame, primary table, sensitivity table, and v0.4 configuration hashes from the original submitted report.
- Reproduce all four v0.4 S4 raw-unit coefficients before running the new tests.
- Refuse to overwrite an existing v0.5 output. To re-run, archive the previous v0.5 report folder elsewhere, *then* rerun; never overwrite the evidence history.
- No review text, critic names, raw review IDs, or human annotation sheets are read or exported.
- Future human-validation results should be added as another version, not spliced into v0.4/v0.5.

## Verification limitations

The 16 bundled synthetic tests ran successfully during package preparation. **Full-corpus integration was not run in the package-building environment**, because the user's 13,180-film v0.4 Parquet is on their computer. A successful local build and `PASS_V05_VERIFY` are required before treating v0.5's actual results as established.

Review [PHASE6S_V05_METHODS.md](docs/phase6s/PHASE6S_V05_METHODS.md) for estimands, assumptions, and reporting safeguards.
