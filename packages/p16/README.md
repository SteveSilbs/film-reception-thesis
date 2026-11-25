# DMC Chapter 3 — Actor Plot Gallery v0.1

## Aim
Generate simple, publication-ready Matplotlib plots from the *actual* US theatrical film master and the existing Phase 5L person–film bridge, with a separately reproducible slope-only gallery from the previously uploaded actor-level summary.

## Run from PowerShell

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter3_Actor_Plot_Gallery_v01"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Chapter3_Actor_Plot_Gallery_v01.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Plot_Gallery_v01.ps1" -RepoRoot $repo
explorer "$repo\reports\chapter3\actor_plot_gallery_v01"
```

## Input files
- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`
- `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`
- Optional parity reference: `reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv`

## Outputs
The output folder is `reports/chapter3/actor_plot_gallery_v01` by default.

| Filename pattern | Analysis |
|---|---|
| `01_*_vs_film_number.png` | Film RT score against ordinal film number per actor; average displayed only when >=30 actors are observed at that film number |
| `02_*_vs_career_elapsed_years.png` | RT scores against elapsed years since earliest *observed* film; summary gives equal weight to actor-year cells |
| `02_*_vs_calendar_year.png` | RT scores against calendar release year, a different time view |
| `03_*_slope_rank_scatter.png` | Scatter of actor-level OLS slopes ranked ascending |
| `03_*_slope_histogram.png` | Histograms of actor-level slopes (1st–99th percentile display restriction) |
| `03_*_slope_vs_filmcount_scatter.png` | Actor slopes against their corpus film counts |
| `03_paired_critic_audience_slopes_scatter.png` | One actor per point; critic slope vs audience slope |
| `04_top15_critic_score_film_trajectories.png` | 15 highest-credit actors' critic score film sequences + dashed per-actor OLS lines |
| `04_top15_audience_score_film_trajectories.png` | 15 highest-credit actors' audience score film sequences + dashed per-actor OLS lines |
| `top15_actor_slope_details.csv` | Actor name, number of corpus films and separate critic/audience OLS slopes |
| `top15_actor_film_points.csv` | Complete film-level points underlying the 15-actor figure |

All data are observational retrospective scores of films, **not** actor performance ratings. The corpus ends April 12, 2023; not complete careers. Actors share films and therefore scores. Plotting summary lines at later film numbers and longer career durations is subject to strong career-survival selection. There are no experimental or causal claims. No predictive train/test splits are relevant here.

## Methodology
- Actor identity is stable `person_id`. Each linked film is counted once per actor.
- Film order is the canonical theatrical date; exact-date ties are broken deterministically using film identifiers. The first observed film is not necessarily professional debut.
- Standardized slope sample: >=3 films **in >=3 distinct release years**, correcting the original v0.1 `slope_eligible` flag.
- OLS slope: score-point change per ten elapsed calendar years; not adjusted for genre or historical scoring standards. The point distributions and fitted slope lines use the same raw canonical RT scores.
- Actor–film scatterplots use a deterministic visual subsample capped at 65,000 points; plotted means use the **complete** available data.
- Histogram and slope-rank plots clip **for display only** at 1st–99th percentiles. CSV and statistics retain all eligible actors.

## Optional slope-only mode
When raw actor–film data are unavailable, the uploaded `all_actors_first_last_and_ols_slopes.csv` is sufficient to generate only category 3 figures:

```powershell
python "$pkg\plot_actor_gallery_v01.py" --actor-summary-only "C:\path\all_actors_first_last_and_ols_slopes.csv" --output-dir "C:\path\outputs"
```

This mode cannot honestly reconstruct film numbers or 15 individual film-score trajectories.
