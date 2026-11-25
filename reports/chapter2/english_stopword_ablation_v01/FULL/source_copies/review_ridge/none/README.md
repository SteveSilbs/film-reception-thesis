# v0.1.1 hotfix / RESUME the interrupted v0.1 run

**Corrects the official Phase 1C split merge**: the canonical master may already
have a `split` column, leading pandas to suffix the columns as `split_x`/`split_y`.
Version 0.1.1 explicitly discards only the incidental master `split` before
merging the official Phase 1C `split`, with one-to-one film ID checks preserved.

Because your v0.1 run already finished the plot/OMDb work, run **reviews only**
from this package to avoid repeating the slow JSON cache scan and sentiment scoring.
The launcher uses the ORIGINAL v0.1 output directory. If an earlier analysis summary
exists, v0.1.1 imports its plot findings ONLY if the canonical master and official
split SHA-256 hashes match; otherwise it will not copy prior plot metadata. Existing
plot CSVs/PNGs are left unchanged. The summary will be replaced with a combined
plot + completed-review audit upon success.

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_Cross_Corpus_Text_Analysis_v011"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Chapter2_Cross_Corpus_Text_Analysis_v011.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v011.ps1" -RepoRoot $repo -Mode reviews
```

Alternatively use `-Mode all` to regenerate both analyses from scratch.
If the next error concerns **archive movie identifier mapping**, upload the resulting
`review_identifier_match_audit.csv`: the program intentionally does not guess film
matches by title, nor will it forge coverage.

---

# DMC Chapter 2 cross-corpus experiment v0.1.1

## What the package actually does

**A — TF-IDF on Rotten Tomatoes critic review excerpts.** Reads the existing `data/raw/rotten_tomatoes_movie_reviews.csv` in chunks (expected fields `id`, `reviewId`, `reviewText`), resolves the archive movie key to the canonical master by *exact key only*, deduplicates by reviewId, and combines the retained excerpts into **one film document per film**. Fits scikit-learn word/bigram TF-IDF (`max_features=20000, min_df=3, max_df=.95, sublinear_tf=True`) **on Phase 1C training films only**, fits Ridge regression (`alpha=10`), and assesses held-out validation films against a training-mean reference. Final Phase 1C test text is neither vectorized nor evaluated; it is excluded from document assembly. Outputs sparse `.npz` matrices, dictionary and learned weights, row-order CSVs, per-film prediction and support audit, MAE/RMSE/R2 and two Matplotlib figures. It produces one prediction per FILM, not one per review.

**B — TextBlob/VADER on TMDb/OMDb film descriptions.** Reads `data/processed/chapter2_2_plot_corpus_v02.parquet` (`description_text`, `film_id`, and `description_source`), calculates TextBlob polarity/subjectivity and VADER compound for each selected synopsis, and generates separately labeled scatterplots against RT critic and audience scores. By default, correlations use **Phase 1C training+validation** only, preserving final test labels for modeling. All film sentiment values are exported, but no test outcome correlation is computed. The PowerShell launcher also scans existing local `data/raw/**/*.json` cache files for separately sourced OMDb `Plot` / IMDb ID and TMDb `overview` / TMDb movie ID records, matching exact IDs only. Uncertain or conflicting same-source descriptions are excluded and audited. It additionally accepts optional independent, film-keyed TMDb-only and OMDb-only input files. The scan does not call the internet and does not promise the cache contains all historical source descriptions. Source counts are printed, because the canonical selected text is almost entirely from TMDb (historically 13,161 TMDb vs 8 OMDb).

If the existing Phase 6S v0.4 review-sentiment table is present, the package also writes review-vs-plot sentiment correlations on the SAME overlapping development films, rather than comparing unmatched groups of films.

**Critical limitations**: reviews are mostly excerpts, not necessarily full-length articles, and those reviews can contribute directly to the RT score being modeled. TF-IDF validation therefore tests retrospective *reconstruction*, not independent prerelease prediction. Plot descriptions were also obtained retrospectively; their availability before opening day has not been established. TextBlob/VADER are pretrained/lexicon-based tools; correlations do not test their human-label accuracy. Do not compare raw correlations with predictive R2 and do not claim causality.

## Standard PowerShell run

Download/extract ZIP into Downloads, then:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_Cross_Corpus_Text_Analysis_v01"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Chapter2_Cross_Corpus_Text_Analysis_v01.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v01.ps1" -RepoRoot $repo
```

Python is selected from `.venv_phase6s`, then `.venv`. Missing libraries are installed only into that environment. The default launcher attempts the offline JSON cache scan; add `-SkipRawCacheScan` to skip it. Input files are never modified. Output: `reports/chapter2/cross_corpus_text_analysis_v01/`.

Optional quick wiring test (not thesis evidence):

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v01.ps1" -RepoRoot $repo -Quick
```

Plot-only run:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v01.ps1" -RepoRoot $repo -Mode plot
```

If a matching master movie-ID column requires manual selection, for example `rt_movie_id`:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v01.ps1" -RepoRoot $repo -MasterReviewKey rt_movie_id
```

The source-key audit uses exact archive movie keys and refuses ambiguous or low-coverage mappings (at least 80% of master films must have matched archive movie keys). Inspect `review_identifier_match_audit.csv` if this fails. **Do not fix this by matching on film title or by renaming arbitrary columns**. An authorized, documented 2-column `film_id` / `id` CSV can be given via `-ReviewMap` if necessary. A mismatch in raw text or archive schema also fails clearly.

For a separately keyed TMDb-only or OMDb-only corpus (each requires `film_id` and an identifiable text column):

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Cross_Corpus_Chapter2_v01.ps1" -RepoRoot $repo -Mode plot -TmdbCorpus "C:\path\tmdb_only.parquet" -OmdbCorpus "C:\path\omdb_only.parquet"
```

Optional retrospective correlations on ALL films including the final test (exposes test outcomes, **not recommended for protected test**): add `-FullCorpusDescriptive`.

## Outputs and upload instructions

- `analysis_summary.json`, `summary.txt` — exact counts, associations, status and provenance
- `plot_selected_film_sentiment.csv` — film-level TextBlob/VADER results, description source, support and split; **test-score columns are blanked by default**
- `plot_sentiment_rt_correlations.csv` — development-only correlations (or explicitly opted-in all-corpus)
- `plot_selected_plot_textblob_polarity_vs_RT_critic.png`, `plot_selected_plot_vader_compound_vs_RT_critic.png` — two primary plots
- Equivalent audience scatterplots and available separately sourced OMDb/TMDb plots from an offline scan of raw JSON cache files
- `raw_cache_source_manifest.csv` and `raw_cache_description_conflicts.csv` — cache evidence and excluded ambiguous source records; no raw descriptions exported
- `plot_vs_review_sentiment_correlations_same_films.csv` — only if prior Phase 6S film sentiment is available
- `review_identifier_match_audit.csv` — archive-ID mapping columns and match coverage
- `review_text_support_by_film.csv` — number of review excerpts per film (NO raw review text)
- `review_tfidf_word_dictionary.csv` — all 20,000 terms (or fewer if fewer exist), IDFs, Ridge coefficients
- `review_tfidf_training_features.npz`, `review_tfidf_validation_features.npz` — sparse TF-IDF arrays, use row order CSVs
- `review_tfidf_train_row_order.csv`, `review_tfidf_validation_row_order.csv`
- `review_tfidf_validation_metrics.csv`, `review_tfidf_validation_predictions.csv`
- `review_tfidf_validation_actual_vs_predicted.png`, `review_tfidf_coefficient_terms.png`
- `review_tfidf_ridge_model.joblib` — fitted train-only vectorizer and model

Upload `analysis_summary.json`, `plot_sentiment_rt_correlations.csv`, `review_tfidf_validation_metrics.csv`, and the two primary sets of figures for interpretation. If archive matching fails upload `review_identifier_match_audit.csv` plus `analysis_summary.json`.

## Scope safeguards

1. Exact canonical film-key parity across master and Phase 1C splits.
2. Source-key overlap audited; never fuzzy-match titles.
3. Source review IDs deduplicated; conflicting duplicate review IDs cause an error.
4. No reviewed text or plot text is exported, only derived features/score metadata; no final-test TF-IDF vectors.
5. Train-only TF-IDF dictionary, IDF weights and Ridge coefficients. Validation is a single untouched evaluation.
6. Per-source plot-count audit; does not misrepresent TMDb-selected synopses as OMDb-only.
7. Clear label that retrospective review text can directly overlap with Rotten Tomatoes critic scores.
8. On inputs with missing text or absent split IDs, coverage and exceptions are reported.

The package passed eight synthetic-data tests (the plot test checks wiring using a test-only mock VADER analyzer because the VADER package was unavailable in the build environment). The actual VADER algorithm runs from `vaderSentiment` when installed on Windows. However, the real-data full execution must be performed on the Windows thesis repository: its ~1.4 million raw review rows and Parquet inputs were not uploaded into this conversation.
