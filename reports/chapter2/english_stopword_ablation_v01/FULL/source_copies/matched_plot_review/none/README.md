# DMC Chapter 2 — Matched Film TF-IDF Comparison v0.1

## Research question

On **exactly the same films**, how much more accurately does TF-IDF on Rotten Tomatoes critic-review excerpts reconstruct Rotten Tomatoes critic scores than TF-IDF on the film's TMDb/OMDb plot description?

This script performs a **retrospective reception-reconstruction comparison**. It does not establish prerelease prediction accuracy. Review excerpts are drawn from the underlying critical evaluations and may include the very reviews used to construct the Tomatometer.

## Why this experiment exists

The earlier separate experiments gave:
- Plot-description TF-IDF + Ridge: validation MAE 24.109, R² 0.073, N=2,293.
- Review-excerpt TF-IDF + Ridge: validation MAE 12.422, R² 0.694, N=2,282.

The populations and fitted training samples were not identical. Subtracting the old MAEs is *not* a paired controlled comparison. This package intersects the film IDs **before training either model** and separately fits the two TF-IDF/Ridge models on those same training film IDs, then evaluates both on those same validation film IDs.

## What it does

1. Load the canonical master `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet` and the authoritative Phase 1C temporal split `data/processed/phase1c_temporal_split_assignments_v01.parquet`. The split in the master, if any, is ignored.
2. Load the Chapter 2.2 selected plot corpus `data/processed/chapter2_2_plot_corpus_v02.parquet`; use nonempty `description_text` only, keyed by exact `film_id`.
3. Stream `data/raw/rotten_tomatoes_movie_reviews.csv`, audit exact movie identifiers and deduplicate on `reviewId` (conflicting duplicate IDs are fatal). Restrict document aggregation to development-film IDs with usable plot text. **No title-fuzzy matching.**
4. Produce a film-by-film intersection. Both models use the exact same official train IDs and the exact same official validation IDs. Never load a final-test film's review text into a TF-IDF document; never vectorize or predict a final-test film's plot.
5. For each text source separately, fit a `TfidfVectorizer` using lowercase, unicode accent stripping, 1–2 grams, `min_df=3`, `max_df=.95`, `max_features=20000`, `sublinear_tf=True` and `stop_words=None`. Fit `Ridge(alpha=10, solver='lsqr')` on the same RT critic-score labels.
6. Compute validation MAE, RMSE, R² and Pearson r; include a training-score-mean baseline evaluated on the identical validation sample.
7. Compare **absolute prediction errors paired by film ID**. Compute a mean error advantage, 5,000 film-resampled bootstrap replicates with a 2.5–97.5% interval, and a 10,000-repetition within-film sign-flip randomization test (exploratory, requires film-level label-exchangeability). Positive advantage indicates that review-text TF-IDF has lower MAE.
8. Recompute performance separately among the same validation films having at least 5, 20, or 50 archived review excerpts. These support groups are different film subsets, not treatment effects.
9. Render four Matplotlib plots and write a CSV of paired predictions. Neither raw review excerpt text nor plot text is exported.

## PowerShell (Windows)

Download `DMC_Chapter2_Matched_Corpus_TFIDF_v01.zip` to Downloads, then run:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_Matched_Corpus_TFIDF_v01"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Chapter2_Matched_Corpus_TFIDF_v01.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Matched_TFIDF_v01.ps1" -RepoRoot $repo
```

Uses `.venv_phase6s\Scripts\python.exe` when present, otherwise `.venv\Scripts\python.exe`. Installs any absent required packages (`numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib`). **Does not require TextBlob/VADER to run:** those sentiment experiments are complete and separate.

Run an abbreviated, **nonthesis** smoke test:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Matched_TFIDF_v01.ps1" -RepoRoot $repo -Quick -BootstrapRepetitions 100 -RandomizationRepetitions 500
```

`-Quick` runs fewer training/validation film IDs, caps the vocabulary at 2,000 and uses `min_df=1`. It writes to the separate `matched_review_vs_plot_tfidf_v01_QUICK` folder. **Only the full run (`PASS_COMPLETE`) should be used for thesis reporting.**

Explicit archive key parameters are available: `-MasterReviewKey` or `-ReviewMap`. If exact movie-ID matching fails, inspect `review_identifier_match_audit.csv`. Do not guess movie IDs or fuzzy-join film titles.

## Default output folder

`<RepoRoot>\reports\chapter2\matched_review_vs_plot_tfidf_v01\`

| File | Contents |
|---|---|
| `analysis_summary.json` | Full status, input SHA-256s, ID mapping, matched counts, validation metrics, caveats |
| `summary.txt` | Short human-readable findings |
| `population_audit.csv` | Official train/validation/test, plot coverage, common train/validation population |
| `review_identifier_match_audit.csv` | Candidate exact-source keys, match counts, ambiguity checks |
| `matched_validation_predictions.csv` | Every common validation film ID, actual score, two predictions, error differences, review support |
| `matched_validation_metrics.csv` | Mean baseline, plot TF-IDF and review TF-IDF on identical films |
| `paired_bootstrap_summary.json` | Paired MAE improvement, bootstrap percentiles, randomization p and sign counts |
| `paired_bootstrap_replicates.csv` | Full resampling estimates for reproducibility |
| `paired_review_support_metrics.csv` | Same-film comparison within selected review-support thresholds |
| `verification_summary.json` | Independent output verification, including official validation ID parity and recalculated errors |
| `01_matched_actual_vs_predicted.png` | Two panels with identical axes and matched films |
| `02_matched_validation_mae.png` | Three models, same film population |
| `03_paired_bootstrap_mae_difference.png` | Film-level resampling histogram |
| `04_paired_film_absolute_errors.png` | Every film's absolute errors for both models |

## Important interpretation and limitations

- Review excerpt TF-IDF is **not** independent of the Tomatometer construction; the underlying reviews may be identical or related. High validation R² is therefore retrospective reconstruction, *not* a fair estimate of advance film forecasting.
- TMDb/OMDb plot descriptions are archival/retrospective. Their prerelease availability is not verified.
- Same-film validation controls differences in the validation population and matched training IDs, but does **not** equalize text type, length, review count, or source mechanism. That is expected for this comparison.
- The paired bootstrap treats a film as a resampling unit, not individual reviews. Its interval describes conditional stability on the validation-film sample; historical and distribution-shift limitations remain.
- Sign-flip p-values are exploratory and assume exchangeability of the paired model-error labels under the null. Do not overstate causal or prerelease predictive conclusions.
- Keep the official final-test set unscored. This package only creates outputs in a new versioned reports folder, never overwrites the canonical data files or the previous v0.1/v0.1.1 reports.
- When interpreting high-review-support subgroups, note that film composition changes with thresholds.
- Do not use reported v0.1.1 values as matched model estimates; the matched results only exist after this new run completes.

## Validation already performed

Six pytest tests passed (including a synthetic end-to-end corpus of films/reviews with wrong `split` column in master, duplicate `reviewId`, and independent output verification), and the resulting report, Matplotlib figures, and final-test-ID protection were checked.

To repeat tests:

```powershell
& "$repo\.venv_phase6s\Scripts\python.exe" -m pytest -q "$pkg\tests\test_matched_tfidf.py"
```

Test files use synthetic data; actual thesis results must be generated on the local canonical files.
