# DMC Film Reception Thesis — Phase 6S v0.2 Dual Sentiment Scoring

**Source:** User-provided v0.1 `report.json` and `summary.txt` show `GO_FOR_V02_DUAL_SCORING`, 949,675 scoring-eligible canonical review excerpts, 13,180 canonical films, and 290,878 eligible Top Critic reviews. No failed v0.1 checks.

**Purpose:** Execute the two **predeclared** lexicon sentiment methods, TextBlob 0.20.1 and VADER 3.3.2, once per canonical review excerpt. Produce numerical review-level and film-level Parquet datasets for downstream Phase 6S validation and research-question analysis. **No source files, old Phase 6A/6A-R outputs, Model V1/V2 artifacts, or original v0.1 config are changed.** This does not fit a model or use sentiment as a pre-release predictor.

## Installation and execution (Windows PowerShell)

1. Download the ZIP and place it in your Windows Downloads folder.
2. In the existing DMC repository root (where the PowerShell prompt ends in `dmc-film-reception-thesis>`), extract it **before running scripts**:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Phase6S_v02_Dual_Scoring.zip" -DestinationPath . -Force
```

3. Check that extraction worked:

```powershell
Test-Path .\config\phase6s_v02_scoring_spec.json
Test-Path .\scripts\build_phase6s_dual_scoring_v02.py
Test-Path .\scripts\verify_phase6s_v02_outputs.py
Test-Path .\tests\test_phase6s_dual_scoring_v02.py
```

All four results should be `True`.

4. The existing `.venv_phase6s` is already installed with the correct libraries and passed v0.1. No reinstall is necessary. Run tests then scoring:

```powershell
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_phase6s_dual_scoring_v02.py
.\.venv_phase6s\Scripts\python.exe scripts\build_phase6s_dual_scoring_v02.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\verify_phase6s_v02_outputs.py --root .
```

The last two commands should report `PASS_V02_DUAL_SCORING` and `PASS_V02_VERIFY`, respectively. If a command fails, do not bypass a QA gate or modify your frozen v0.1 input files. Share the exact error output.

## Inputs and gate

- Frozen design: `config/phase6s_design_freeze_v01.json`, SHA-256 `a8d1b29d301a22a92916bf7401cf6531e835629dcd0a102b57e0a9a7c308c492`.
- Original review CSV: `data/raw/rotten_tomatoes_movie_reviews.csv`, SHA-256 `fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f`.
- Frozen master: `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`.
- Passed preflight: `reports/phase6s/v01_preflight/report.json`.
- New independent specification: `config/phase6s_v02_scoring_spec.json` (do not alter the original v0.1 file).

The code stops if any of those are absent or inconsistent, if the previous Phase 6A source file hashes changed, or if installed runtime package versions differ from the versions that passed v0.1.

## What v0.2 actually computes

- Deduplicate by exact `reviewId`; check fingerprints of all other fields to disallow conflicting duplicates.
- Match raw `id` to canonical `film_id` **exactly**, never by title/IMDb/TMDB.
- Exclude only empty or whitespace-only raw review text from scoring; preserve coverage counts.
- Clean one pass of `html.unescape`, collapse whitespace, preserve punctuation, letter case, negation, emoji, and contractions. **Do not reuse Phase 6A-R's term-specific cleaning** before VADER.
- Independently score each remaining excerpt with `TextBlob(text).sentiment` (default PatternAnalyzer) and `vaderSentiment.SentimentIntensityAnalyzer().polarity_scores(text)`.
- Preserve continuous values and freeze categorical thresholds from v0.1. TextBlob neutral includes scores equal to ±0.05; VADER positive/negative include compound scores at ±0.05 boundaries.
- Keep all canonical films in the film-level output, including the 101 previously known to lack review text; their sentiment features remain missing (`null`), **not 0**.
- Generate within-film means, sample standard deviations (undefined for a single review), median, IQR, positive/negative/neutral shares, model class disagreement, and separate Top Critic/other-critic means.

### New outputs

| Path | Content |
| --- | --- |
| `data/processed/phase6s_v02_review_sentiment.parquet` | 949,675 numerical, text-free review records (expected) |
| `data/processed/phase6s_v02_film_sentiment.parquet` | 13,180 film-level rows with support and aggregation features |
| `reports/phase6s/v02_dual_scoring/report.json` | Source hashes, version lock, QA counts, method/reference cross-tabs, file hashes |
| `reports/phase6s/v02_dual_scoring/summary.txt` | Quick audit summary and status |

Review-level metadata is limited to `film_id`, a SHA-256 hash of the original review ID, Top Critic status, a Fresh/Rotten-derived reference label, excerpt length, the 1800-date-placeholder flag, and model scores/classes. It **does not export raw review excerpts, original review IDs, critic names, publications, URLs, or original score strings**. The review-ID hash is pseudonymous and must not be treated as truly anonymous.

No v0.2 outputs are overwritten on a rerun; the script explicitly refuses an existing output. This is intentional to keep exploratory reruns from silently replacing a completed frozen analysis. New output files are only moved from a staging directory to their final locations after the full corpus passes count and schema gates.

## Independent verification

The verification script separately opens both Parquet files, recomputes their file hashes, checks the absence of raw text and identifying fields, tests every score domain and frozen classification threshold, checks review-key uniqueness, and reconciles film-level review counts and TextBlob/VADER averages back to scored reviews. It is read-only.

## What's not part of v0.2

- No sentiment accuracy/validity claims; archived Fresh/Rotten labels are not an independent manual annotation of excerpt tone.
- No cross-validation, hypothesis testing, or relationship with audience score yet (next stages v0.3/v0.4).
- No manual coding or review-text excerpts printed/exported in reports.
- No trained classifier, no use of film description/synopsis, and no update to the prior primary models.

## Testing status before delivery

Source files were syntax-compiled and local synthetic unit tests passed. An end-to-end test using actual PyArrow files is included, but **could not be exercised in the authoring environment because PyArrow was unavailable there**. The user's local `.venv_phase6s` has PyArrow 26.0.0 installed, so the included test will execute there. The real 410 MB CSV and 13,180-film Parquet are not present in the authoring environment, and **no actual review sentiment scores have been generated here**.
