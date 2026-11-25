# DMC Phase 6S v0.4 — Film-Level Sentiment Analysis

This package **analyzes** already-scored TextBlob/VADER review Parquets. It does *not* rescore the archive, modify the canonical master, alter earlier Phase 6A/6A-R or predictive models, touch coder sheets, or change the reversible annotation-deferral decision.

## Files in this ZIP

- `config/phase6s_v04_analysis_spec.json` — versioned research design, outcome definitions, inference parameters and SHA-256 source pins.
- `scripts/build_phase6s_film_level_v04.py` — original S3–S5 film-level analyses with film bootstrap and sensitivity estimates.
- `scripts/verify_phase6s_v04_outputs.py` — independent output/provenance QA.
- `tests/test_phase6s_film_level_v04.py` — unit tests (no text, no historical outputs changed).
- `docs/phase6s/PHASE6S_V04_METHODS_AND_INTERPRETATION.md` — methodological specification and limitations.
- `PACKAGE_SHA256_MANIFEST.json` — package-file hashes.

## Requirements

Run in your already-created `.venv_phase6s` with pandas, NumPy and PyArrow. No additional packages are required beyond v0.2/v0.3. Ensure Phase 6S v0.3 passed. The v0.3.1a human-annotation event ledger is optional for this run; if present, its current status is captured for provenance but not changed.

## PowerShell instructions (from repository root)

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Phase6S_v04_Film_Level_Analysis.zip" -DestinationPath . -Force
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_phase6s_film_level_v04.py
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v02_outputs.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v03_outputs.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\build_phase6s_film_level_v04.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v04_outputs.py --root .
```

Expected statuses after a complete local run: `PASS_V04_FILM_LEVEL_OBSERVATIONAL` and `PASS_V04_VERIFY`. The test run may complete before the full dataset analysis; the tests use synthetic data. If the local analysis fails, retain the console output. The script has been intentionally designed **not** to overwrite previously created v0.4 results; after a partial failure, inspect and archive the partial output before attempting a rerun.

## Outputs

- `data/processed/phase6s_v04_film_analysis_features.parquet` — 13,180 film rows; film-level analytical variables and derived >10-word excerpt summaries, but no review identifiers or excerpts.
- `reports/phase6s/v04_film_level/primary_results.csv` — 14 primary question/period/method rows: S3, S4 and S5; 499-bootstrap percentile intervals and within-family BH q-values.
- `reports/phase6s/v04_film_level/sensitivity_results.csv` — 24 supplementary S3/S4 support and excerpt-length checks (HC3 standard errors).
- `reports/phase6s/v04_film_level/period_summary.csv` — sample eligibility by film-release era partition.
- `reports/phase6s/v04_film_level/figure_primary_effects.svg` — forest figure for S3/S4 standardized-by-exposure-scale point associations.
- `reports/phase6s/v04_film_level/report.json` — QA, exact source hashes and all numerical results.
- `reports/phase6s/v04_film_level/summary.txt` — concise results and interpretation warning.

**After running:** upload `report.json`, `summary.txt`, and optionally `primary_results.csv` / `sensitivity_results.csv`. The two Parquets and any private human-annotation sheets should remain local.

## Scientific interpretation

All results are **post-outcome algorithm-estimated lexical sentiment**, not human-verified reviewer attitudes. S3 controls for both mean sentiment and film traits while studying sentiment dispersion; S4 controls for critic score and other film traits while studying audience score; S5 compares Top vs other critics within the same films. No pre-release prediction or causal inference is made. The 400/80 blind annotation study can be resumed later and incorporated as a separately versioned validation supplement without overwriting v0.4.
