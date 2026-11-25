# Chapter 2: Most Divisive Critic-Review TF-IDF Features (v0.1)

## Research question

**Which expressions appearing in published Rotten Tomatoes critic-review excerpts are statistically associated with disagreement between Audience Score and Critic Score? Which expressions most influence a TF-IDF Ridge model's prediction for one particular film?**

This package makes the distinction explicit:

- **Absolute Gap** `abs(Audience Score - Critic Score)` measures **how large** the disagreement is. The main **top 10 most divisive expressions** are the ten positive TF-IDF Ridge coefficients most associated with *larger* Absolute Gaps, subject to a minimum of 25 distinct film documents containing the term.
- **Signed Gap** `Audience Score - Critic Score` measures **who rates the movie higher**. Large positive term coefficients are associated with audience-favored reception; large negative term coefficients with critic-favored reception. Two additional top-10 charts show each direction.
- **Individual film**: For a specified `film_id` or exact film title, the script calculates `coefficient × TF-IDF value` for every word/phrase actually present in its critic-review document. These contributions sum (plus the model intercept) to the model prediction for that film. This explanation comes from the **out-of-fold model that did not train on that film**, not the final corpus-wide fit.

**Caveats:** these are **associations in already-published reviews**, not phrases that *cause* disagreement. Review text may describe or directly influence Rotten Tomatoes' critic scores. Coefficients change when correlated n-grams, corpus membership, or regularization settings change. They are **not standardized effect sizes, significance tests, or causal attributions**. Film-specific top-10 contributions do not sum to the complete prediction because all other features and the intercept also contribute. The user should not mistake a signed-gap term for a term associated with greater **magnitude** of disagreement.

## Data provenance and design

Uses the existing Windows thesis repository:

- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`
- `data/raw/rotten_tomatoes_movie_reviews.csv`

The script **reads but does not modify** these files. Film identity uses exact source identifiers from the previously audited `cross_corpus_analysis.py` functions, copied from the completed Chapter 2 fusion package. There is **no fuzzy title matching** for original review-film linkage. The review excerpt archive is streamed and exact `reviewId` duplicates are discarded; conflicting duplicate IDs are fatal.

**Default corpus:** every canonical film with at least **5 distinct, nonempty critic review excerpts**, not just the historical development cohort. The original 2019–2023 final-test films are included because this is **all-data, nonchronological retrospective exploratory analysis**; it must not be called a fresh final test or prerelease prediction. The complete archive is used without a film-level review cap; no text is generated or imputed. The exact count of eligible films and review excerpts is determined at run time.

**Models:** two independent outcomes fitted together with `TfidfVectorizer` (word unigrams+bigrams, 20,000 maximum terms, `min_df=3`, `max_df=0.95`, sublinear TF, Unicode accent stripping) + Ridge regression (`alpha=10`, `solver='lsqr'`). 5 shuffled film-level CV folds (decade-stratified if supported) generate out-of-fold evaluation predictions and the selected film's explanation. The global top terms are ranked using a separate descriptive refit on all eligible films. All full-corpus rankings are exploratory, selected on the same corpus whose outcomes fit their coefficients. Five-fold vocabulary sign agreement is listed alongside global coefficients as a **descriptive stability diagnostic**.

## Run in Windows PowerShell

1. Download `DMC_Chapter2_Divisive_Review_TFIDF_Features_v01.zip` to your Downloads folder.
2. In PowerShell:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter2_Divisive_Review_TFIDF_Features_v01"

Expand-Archive -LiteralPath "$pkg.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Divisive_Review_TFIDF_v01.ps1" -RepoRoot $repo
```

That **default run** selects an **illustrative film with the largest *observed* Absolute Gap** among review-eligible canonical films. This is selected after looking at the score outcomes, so do not treat that film as representative.

For a specific film by exact title, add `-FilmTitle`:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Divisive_Review_TFIDF_v01.ps1" `
    -RepoRoot $repo -FilmTitle 'The Matrix'
```

If exact title is duplicated or missing, use an exact `film_id`: the file `eligible_films.csv` from the default run lists valid film IDs and titles.

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Divisive_Review_TFIDF_v01.ps1" `
    -RepoRoot $repo -FilmId 'FILM_ID_FROM_ELIGIBLE_FILMS_CSV'
```

If the automatic archive-ID match fails or is ambiguous, check `review_identifier_match_audit.csv`; choose `-MasterReviewKey COLUMN` or `-ReviewMap path\to\audited_mapping.csv` (exact identifier mapping; never fuzzy title matching).

The launcher checks `.venv_phase6s` then `.venv`, installs missing Python dependencies into the available venv if necessary, runs the experiment, and performs the independent saved-output verifier. Manual Python alternative:

```powershell
& "$repo\.venv_phase6s\Scripts\python.exe" "$pkg\divisive_review_tfidf_v01.py" --repo $repo --film-title "The Matrix"
```

A full run aggregates nearly one million archived excerpts and fits several sparse regressions, so CPU/RAM/time requirements are greater than a basic plotting script. The script never claims real-corpus findings until the local run completes.

## Output directory

Default results:

`reports\chapter2\divisive_review_tfidf_features_v01\`

When `-FilmTitle` or `-FilmId` is supplied, a distinct film-suffixed output directory is used to avoid accidentally mixing two different explanations.

### Six PNG charts (first five also SVG)

| Figure | Interpretation |
| --- | --- |
| `01_corpus_top10_divisive_terms.png` | **Primary request**: 10 critic-review phrases with the largest *positive* coefficients for Absolute Gap; their numerical coefficient weights are printed on the bars |
| `02_corpus_top10_audience_favored_terms.png` | 10 largest *positive* Signed Gap coefficients: audiences rate higher |
| `03_corpus_top10_critic_favored_terms.png` | 10 largest *negative* Signed Gap coefficients: critics rate higher |
| `04_selected_film_absolute_gap_terms.png` | Top 10 *actual-film* positive contributions to predicted disagreement magnitude (if none positive, shows the strongest negative contributions and labels them correctly) |
| `05_selected_film_signed_gap_terms.png` | Top 10 actual-film signed contributions by absolute magnitude, showing which direction each term pushes |
| `06_oof_gap_reconstruction.png` | Observed vs genuinely out-of-fold scores for both gap targets (diagnostic, not causal evidence) |

### Audit and numeric tables

- `global_term_coefficients.csv`: all TF-IDF features, per-film document frequency, fitted coefficient for each outcome, fold sign agreement, and fold vocabulary presence.
- `global_top10_absolute_gap.csv`, `global_top10_audience_favored.csv`, `global_top10_critic_favored.csv`: exact data used in the corpus-wide plots.
- `film_all_absolute_gap_contributions.csv` and `film_all_signed_gap_contributions.csv`: all film-specific feature values, fitted coefficients, and individual score-point contributions.
- `film_top10_absolute_gap.csv` and `film_top10_signed_gap.csv`: exact top-ten local chart data.
- `film_oof_predictions.csv`: one out-of-fold prediction per eligible film, for both outcomes; **no copyrighted review excerpts**.
- `eligible_films.csv`: film IDs, film titles (if present), target values, review counts, for choosing a specific film.
- `analysis_summary.json`: method, actual film, source-file hashes, score/review counts, CV MAE/RMSE/R² versus fold-median baselines, description of limitations.
- `review_identifier_match_audit.csv`: candidates and matches used for raw review ID reconciliation.
- `RESULTS_AND_INTERPRETATION.txt`: concise summary and top expressions.
- `independent_verification_summary.json`: independently checks metrics, target arithmetic, film-level exact contribution sums, rankings, and source SHA-256 where files are accessible. **It does not independently rerun the models or establish the correctness of the original source data.**

## Statistical interpretation

For a film-specific feature j, the model's exact **linear contribution** is:

`local contribution in RT score points = film's TF-IDF value_j × (out-of-fold Ridge coefficient_j)`.

These contributions are **conditional on the model's selected vocabulary and normalization**. For example, a corpus-wide coefficient of +12 points per TF-IDF unit with a film-specific feature weight of 0.08 contributes only +0.96 points to that film's predicted gap (not +12 points). Negative Absolute Gap contributions are *associated with smaller predicted disagreement*. Negative Signed Gap contributions move the score estimate toward critics being more favorable than audiences.

To make claims that a term is **statistically significant** across different film samples, this package is insufficient: correlated vocabulary, researcher selection of top terms, and repeat observations require additional stability or confirmatory testing. The optional fold sign consistency is a descriptive sensitivity, not a coefficient p-value. Do not confuse the model's R² and MAE with the evidence supporting any individual term.

## Synthetic tests

```
python -m pytest -q "$pkg\tests\test_divisive_review_tfidf_v01.py"
```

These tests cover: exact target algebra, duplicate-film rejection, invalid-score rejection, review support, exact film selection, contribution sum parity, opposite Signed Gap coefficient direction, conflicting duplicate review IDs, end-to-end out-of-fold plotting, tampered coefficient detection, and tampered prediction detection. They do not establish actual feature rankings until the local source corpus is processed.
