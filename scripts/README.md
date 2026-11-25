# DMC Phase 6S v0.1 — TextBlob + VADER frozen-design preflight

This package implements only **the next required phase**. It does **not** score actual review sentiment, build predictive models, overwrite Phase 6A/6A-R, or amend the canonical master.

## Installation (Windows PowerShell, from your DMC repo root)

Unzip the package into the repository root, preserving `config/`, `scripts/`, and `tests/`. The included files have new unique Phase 6S filenames. Keep the existing raw CSV and canonical Parquet where they are.

**Prefer a separate Phase 6S virtual environment** so the environment used for the already-frozen predictive models is not altered. From a regular PowerShell prompt in the DMC repository root:

```powershell
py -3 -m venv .venv_phase6s
.\.venv_phase6s\Scripts\python.exe -m pip install textblob vaderSentiment pandas pyarrow pytest
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_phase6s_preflight_v01.py
.\.venv_phase6s\Scripts\python.exe scripts\build_phase6s_preflight_v01.py --root .
```

If the `py` command is unavailable, use an installed Python 3 interpreter to create the environment. The preflight report records installed Python/analysis-library versions; after a successful run these can be locked for Phase 6S v0.2. Do **not** modify the frozen project's requirements/environment solely for this extension.

The script reads the existing `reports\phase6a_sentiment_readiness_v01\audit.json` by default. If that report is elsewhere, supply `--audit`:

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\build_phase6s_preflight_v01.py --root . --audit "C:\path\to\audit.json"
```

It uses the frozen master `data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`. If stored elsewhere, supply `--master "C:\path\to\file.parquet"`. A different master should **not** be substituted without a fresh design/version review.

## Outputs (local, new files only)

- `reports\phase6s\v01_preflight\report.json` — aggregate programmatic evidence and per-check pass/fail.
- `reports\phase6s\v01_preflight\summary.txt` — short go/no-go synopsis.

Exit code `0` means `GO_FOR_V02_DUAL_SCORING`; exit code `1` means a failed gate, including absent TextBlob or VADER. The script does not automatically install packages or loosen checks. Runtime errors/missing essential inputs return `2`.

## Frozen methodology

- Corpus: April 2023 SHA-256-pinned Rotten Tomatoes critic-review archive and 13,180-film canonical theatrical master; exact `id` -> `film_id` join.
- Review-ID deduplication **before** text scoring; duplicate conflicts block next phase.
- Cleaning: decode HTML entities, collapse whitespace. Preserve negation, capitals, punctuation, emoji, contractions. The Phase 6A-R term-cleaning routine **must not** be reused to score VADER.
- Required methods: TextBlob default `PatternAnalyzer` and VADER `SentimentIntensityAnalyzer`. No new model training or use of Rotten Tomatoes polarity as input to these algorithms.
- Polarity categorization: TextBlob negative < −0.05, neutral inclusive [−0.05, 0.05], positive > 0.05; VADER negative ≤ −0.05, neutral (−0.05, 0.05), positive ≥ 0.05. These are conventions for comparative tabulations; the continuous scores are primary. Sensitivities are specified in the configuration.
- Temporal replication defined by **film release year**, not review creation date. Historical critic-review text is post-outcome, not eligible for pre-release predictive model inputs.
- v0.1 deliberately uses **synthetic expressions only** in TextBlob/VADER fixture tests; it provides aggregate real-corpus diagnostics, not full-scale sentiment scores.

## Notes on implementation / interpretation

The earlier `audit.json` is an aggregated static code inventory. This package checks for unchanged Phase 6A and Phase 6A-R source-file hashes, but it does **not** claim to have audited their complete internal behavior. Before implementing v0.2, inspect the function bodies for normalization and aggregation and reuse only validated logic.

The default analysis imports `TextBlob` directly for default PatternAnalyzer polarity and subjectivity. VADER uses the PyPI `vaderSentiment` package. Preflight records versions to lock v0.2 environment after successful execution. These methods can disagree on critic prose; neither is a ground-truth annotation.

No copyrighted raw review excerpts or critic-identifying text is exported. No existing project code, model, or raw data is overwritten.
