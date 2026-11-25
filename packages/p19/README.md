# DMC Chapter 3 — Equal-Actor-Weighted Average Trajectories (5+ films) v0.1

## What it measures

For each actor credited in **at least five distinct films** in the 1970–April 2023 US-theatrical canonical master, regress the film's Rotten Tomatoes **Critic Score** and **Audience Score**, separately, on canonical decimal release year. Count every film once for that actor, even if multiple films occurred in one year; do **not** count a shared film multiple times for the same actor. A slope requires at least two distinct release years. No 10-year minimum is imposed.

For each target, calculate the **simple arithmetic mean of all eligible actors' OLS slopes** (points per decade). Each actor has equal weight, regardless of how many films they appeared in. Also report the median and 10% trimmed mean to expose sensitivity to extreme individual slopes (neither is the main estimate).

The charts show **the pooled change implied by this mean slope over a standardized ten-year span**, with each individual actor's linear trend shifted to zero at their first observed film year. The y-axis is *change in Rotten Tomatoes score points*, **not** an overall 0–100 rating. Plotting a common 1970–2023 absolute-score line would extrapolate actors' careers beyond when they were observed; we intentionally avoid that.

The line from career year 0 to 10 is a *slope visualization*; some eligible actors have under 10 calendar years of observed credits. A mean of the slopes is not the slope from pooling all individual film scores, which would give frequent-film actors more influence and combine within-/between-actor differences.

## Run on Windows (PowerShell)

Download and extract the ZIP to Downloads, then from PowerShell:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Average_Actor_Trends_5Plus_v01"
Expand-Archive -LiteralPath "$pkg.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Average_Actor_Trends_5Plus.ps1" -RepoRoot $repo
```

The script finds an existing scored actor-film panel (preferred), or rebuilds it using the canonical master and Phase 5L bridge. If raw panel and bridge are unavailable, it uses the prior full actor OLS summary instead. In all cases the selected cohort is recalculated and the individual slope audit CSV exported.

### Source paths (resolved under repo root)

1. `reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz`
2. `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet` and `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`
3. `reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv`

To choose a source explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Average_Actor_Trends_5Plus.ps1" -RepoRoot $repo -Source summary
```

Or specify a custom input path:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Average_Actor_Trends_5Plus.ps1" -RepoRoot $repo -Source summary -SummaryPath "C:\path\to\all_actors_first_last_and_ols_slopes.csv"
```

## Deliverables

All outputs land in `reports/chapter3/average_actor_trends_5plus_v01/`:

- `01_critic_mean_actor_ols_trend_5plus.png` and `.svg`
- `02_audience_mean_actor_ols_trend_5plus.png` and `.svg`
- `aggregate_slope_summary.csv`
- `all_eligible_actor_individual_slopes.csv`
- `analysis_summary.json`, with source SHA256 and methods/limits

## Reproducibility notes

A source summary generated from the original Phase 3 trajectory program is already a complete record of the individual per-actor OLS slopes. Reusing it does not change the estimand or require fitting again; choose `-Source panel` or `-Source master_bridge` to refit from film records.

The 5+ population differs from the *robust actor* cohort of **5+ films and >=10 years** reported elsewhere; do not mix their counts or mean/median slopes. The original filtered total was **4,428 actors**, with mean critic slope **-1.283725** and mean audience slope **-1.148022** score points/decade. A matching local run should reproduce these to six decimal places on the same source snapshot.

Film-level reception is not a measure of acting quality. The film reception is shared across several actors; individual actor slopes are not statistically independent. No prediction, causal claim, or confidence interval is made. These are descriptive slopes across the restricted, observed corpus, not complete careers.
