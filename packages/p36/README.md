# Phase 6S — Paired TextBlob vs VADER correlation comparison (v0.2)

## Purpose

Use the **same film IDs** to compare the Pearson correlations between retrospective mean film-review sentiment (TextBlob/VADER) and Rotten Tomatoes critic score. A paired-film bootstrap assesses the difference `delta_r = r_TextBlob - r_VADER`, resampling all three measures jointly within each film. It does not assume the correlations are independent.

Also generates independent scatterplots for each sentiment measure with an ordinary-least-squares fitted trend and 20 equal-frequency binned means, a bootstrap histogram, exploratory subgroup comparisons by release period and (where identifiable) review support and genre, plus a clean paired-film CSV.

## Windows PowerShell — launch

Download ZIP to Downloads; execute from **any directory**:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$folder = "$HOME\Downloads\Phase6S_Sentiment_Comparison_v02"
Expand-Archive -LiteralPath "$HOME\Downloads\Phase6S_Sentiment_Comparison_v02.zip" -DestinationPath $folder -Force
powershell -ExecutionPolicy Bypass -File "$folder\Run_Phase6S_Comparison_v02.ps1" -RepoRoot $repo
```

If Matplotlib is missing, the launcher attempts to install `numpy pandas matplotlib pyarrow` into the selected `.venv_phase6s` environment.

### Optional arguments

```powershell
powershell -ExecutionPolicy Bypass -File "$folder\Run_Phase6S_Comparison_v02.ps1" -RepoRoot $repo -Bootstrap 5000 -SubgroupBootstrap 1000 -Seed 5306
```

If release year, review-count or genre are not detected, you can specify the **actual column name** in the relevant input file:

```powershell
powershell -ExecutionPolicy Bypass -File "$folder\Run_Phase6S_Comparison_v02.ps1" -RepoRoot $repo -ReviewCountColumn n_reviews -YearColumn release_year -GenreColumn primary_genre
```

Do not supply guessed names. Unavailable optional fields cause the related subgroup analysis to be skipped, while the primary paired bootstrap still runs.

## Inputs

- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet` — `film_id`, `critic_score` and optional release year / genre.
- `data/processed/phase6s_v04_film_analysis_features.parquet` — unique `film_id`, mean TextBlob polarity and VADER compound (and optional review count).

Use `python analyze_phase6s_correlations_v02.py --help` to override paths/columns if necessary.

## Output

Under `reports/chapter2/phase6s_sentiment_comparison_v02/`:

| File | Contents |
|---|---|
| `comparison_summary.txt` and `.json` | Common sample, r values, delta, 95% paired-bootstrap intervals, source-column audit |
| `textblob_scatter_trend_binned.png` | Scatter, linear fit, equal-frequency bin means |
| `vader_scatter_trend_binned.png` | Scatter, linear fit, equal-frequency bin means |
| `paired_delta_r_bootstrap.png` | Distribution of the correlation difference (bootstrap) |
| `subgroup_release_period.png` | Optional period robustness forest plot |
| `subgroup_review_support_tertile.png` | Optional review-support robustness forest plot |
| `subgroup_review_support_threshold.png` | Optional minimum-support robustness forest plot |
| `subgroup_genre_multimembership.png` | Optional genre comparison, categories can overlap |
| `subgroup_comparisons.csv` | All computed subgroup correlations and CI bounds |
| `paired_film_analysis_table.csv` | One row per complete-case film, original outcome and sentiment values |
| `textblob_binned_means.csv`, `vader_binned_means.csv` | Observed bin centers, score means, SDs and N |
| `methods_and_interpretation.md` | Reproducible numerical methods/results paragraph |
| `subgroup_notes.txt` | Optional fields skipped and methodological notes |

## Primary statistical interpretation

- The **paired bootstrap** resamples films (not separate series) and therefore preserves within-film dependencies among TextBlob, VADER and the critic score.
- The 95% interval is a **percentile bootstrap confidence interval**. If it excludes 0, the observed difference is directionally stable under this resampling procedure. This is not an assurance of superiority in prerelease prediction.
- Because the earlier v0.1 plots used per-method complete-case samples, the v0.2 correlation figures may differ if the exact paired film IDs do not coincide, even if both plots previously reported N=13,079.
- Subgroup results are exploratory and **not** adjusted for multiple comparisons. Genre groups may overlap, and only film-level clustering is addressed; reviewer-level dependence across films is not.
- The RT Tomatometer and review-text sentiment can derive from overlapping criticism. Neither the bootstrap nor correlations establish causal effects or valid out-of-time performance.

## Verification

Unit tests can be run without thesis data using `python -m unittest discover -s tests -v`. The package includes tests for one-to-one merges, strict paired sample selection, bootstrap resampling and degenerate inputs. No thesis source files are modified.
