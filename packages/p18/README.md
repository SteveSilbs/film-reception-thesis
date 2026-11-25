# DMC Chapter 3 — Actor Trajectory vs Annual Critic Mean/Median and Significance (v0.1)

## The question

For all actors/actresses with **at least 5 distinct films** in the canonical 1970–April 2023 US theatrical master:

1. Fit a *separate* actor-specific OLS trend in Critic Score and Audience Score against theatrical release date (decimal year, where available).
2. Take the simple arithmetic mean of actor slopes. **Every actor has weight 1**; five-film actors and seventy-film actors have equal importance in the average slope.
3. Calculate the full-corpus (one film = one row) annual **mean** and annual **median** Rotten Tomatoes **Critic Score** across all 13,180 films.
4. Fit *film-count-weighted* OLS trends to those 54 annual mean and median values. The fitted **mean** trend equals the ordinary film-level OLS Critic Score vs year (because film counts weight yearly means). The fitted **median** trend is the count-weighted regression of annual medians, which is a different estimand.
5. On TWO clear, basic Matplotlib charts, overlay (a) equal-actor-mean Critic or Audience Score slope, (b) full-corpus yearly mean Critic Score trend, and (c) full-corpus yearly median Critic Score trend.
6. Test whether the actor mean slopes are plausibly below zero, acknowledging shared film outcomes and correlated release-year changes. Report results and sensitivity, not causal claims.

### Critical visualization choice

**All three line slopes start from zero on a common 0–10 year axis**. The y-axis shows change in score points, *not absolute Rotten Tomatoes score*. You cannot add an absolute annual mean Critic Score line (~50–80) to a first-observed-career-normalized actor slope line (~0 to −1.3) without mixing incompatible quantities. The package also generates a separate absolute-score chart displaying the actual yearly mean and median Critic Scores over calendar release years (0–100). Annual aggregate trendlines are composition sensitive; actor mean slopes are within-person, so their difference is descriptive and not causal identification.

## Input files / requirements

This package uses these existing thesis files from `RepoRoot`:

- **Required for the median:** `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet` (one row per canonical film; critic_score, audience_score, release_year, unique imdb_id or film_id).
- **Preferred for dependence-aware significance tests:** `reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz`; if absent, automatically reconstructs the film-level actor panel from the master and `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`.
- **Fallback for preliminary only:** `reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv`. This includes per-actor slopes but *not shared film IDs*, so shared-film and common-year resampling cannot be performed. The runner marks this clearly as `PARTIAL_ONLY_ACTOR_INDEPENDENCE_TESTS`.

Python dependencies: `numpy`, `pandas`, `matplotlib`, `scipy`, `pyarrow`. A launcher discovers `.venv`, `.venv_phase6s`, `venv`, `py -3`, or `python` with those packages. Input auto-detection prioritizes film-level data over the summary.

## Windows PowerShell

Download and expand `DMC_Chapter3_Actor_Trends_Annual_Reference_Significance_v01.zip` into your Downloads folder.

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Actor_Trends_Annual_Reference_Significance_v01"
Expand-Archive -LiteralPath "$pkg.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Trends_Annual_Reference_Significance.ps1" -RepoRoot $repo
```

For an initial verification with fewer resamples (these confidence intervals are preliminary):

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Trends_Annual_Reference_Significance.ps1" -RepoRoot $repo -BootstrapReps 200
```

Explicit bridge selection (preferred when there is no old film-level panel):

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Trends_Annual_Reference_Significance.ps1" -RepoRoot $repo -Source master_bridge
```

The output folder is:

`reports\chapter3\actor_trend_reference_significance_v01\`

## Outputs

- `01_critic_overlay_actor_vs_annual_critic_mean_median.png` and `.svg`: mean actor-associated Critic Score trend, annual film Critic mean, annual film Critic median.
- `02_audience_overlay_actor_vs_annual_critic_mean_median.png` and `.svg`: mean actor-associated Audience Score trend, with the *same* two annual film Critic reference trends.
- `03_actual_annual_critic_mean_median.png` and `.svg`: observed annual mean and median Critic Score (0–100) and their time-trend fits.
- `04_actor_slope_distribution.png` and `.svg`: distribution of per-actor slopes (visualization clips for clarity; tests do **not** clip).
- `05_actor_mean_slope_uncertainty.png` and `.svg`: ordinary actor-mean confidence interval alongside the two cluster-aware multiplier-bootstrap intervals (if film-level data exist).
- `annual_critic_reference.csv`: number of films, actual mean and median critic score per release year (and annual audience reference means and medians used for own-target adjustment).
- `eligible_actor_slopes.csv`: exactly the actor population used in tests.
- `shared_film_and_year_multiplier_replicates.csv`: all dependence-aware resamples, if computed.
- `analysis_summary.json`: all point estimates, confidence intervals, p values and provenance hashes.
- `RESULTS_AND_SIGNIFICANCE.txt`: human-readable results and strict confidence assessment.

## Statistical methods and interpretation

### Primary descriptive target

The *equal-actor-weighted mean slope* answers: what is the average actor's per-decade fitted change in the reception of their observed films, conditional on appearing in at least five distinct canonical theatrical releases? It does **not** say the reception of a randomly sampled film declines by the same amount, and it is not an age effect or acting ability.

### Screening tests (not sufficient on their own)

- **One-sided one-sample t-test** on 4,428 actor slopes, testing the arithmetic mean is negative. Shows a naive 95% CI.
- **One-sided binomial sign test** for more than 50% of nonzero actor slopes being negative. Tests a different hypothesis about prevalence, not the mean.
- **One-sided Wilcoxon signed-rank** of individual slopes, a rank-weighted location test requiring assumptions about the distribution, not directly a mean-slope test.
- **Actor-level bootstrap** of mean slopes (assumes actors are independent and therefore is supplementary, not decisive).

### Dependence-aware sensitivity (run requires actor-film rows)

- **Shared-film exponential multiplier bootstrap:** every unique film gets one random positive weight, and *the same weight* is applied to all actors credited in that film. Weighted actor OLS slopes are recomputed on each resample; their equal-weight mean is calculated. This preserves shared-film score and overlap in the resampling scheme.
- **Common-release-year exponential multiplier bootstrap:** every release year gets one random positive weight shared by all films and actors in that release year; this stresses correlation associated with historical years and changes in period composition.
- The script reports 95% intervals and a **97.5% interval for the two primary outcomes (Bonferroni)**, plus an approximate centered-bootstrap p value. Multiplier bootstraps are sensitivity checks and are not a guarantee of correct coverage under all forms of observational dependence.
- A stricter evidence label requires *both* film-level and year-level 97.5% confidence intervals to exclude zero negatively, negative historical-year-adjusted actor mean slopes, and a negative mean in the >=10-year observed-career sensitivity cohort. If not met, the status is **not consistently established by strict checks**, rather than falsely calling the observation significant.

### Calendar-year historical reference inference

- The annual Critic Score **mean and median** use full canonical films, one film once, with **film-count-weighted annual WLS** against calendar release year.
- **Newey–West / HAC lag-3 standard errors**, t-approximate 95% intervals, and two-sided p-values use the annual data. These account approximately for serial dependence in annual aggregate residuals but do not prove stationary behavior or causality.
- For actor historical-control sensitivity, the script subtracts *that outcome's own* annually observed mean or median from every scored actor-film row, then recomputes actor OLS slopes. For Audience Score adjustment, the reference is annual Audience Score, not annual Critic Score. **On the two overlay plots, the requested reference lines are always Critic Score mean and median.**

### Caveats

- Film ratings are shared across actors; neither actors nor outcomes are independent. Even dependence-aware resampling does not automatically eliminate selection bias and cohort confounding.
- The effect size may be small despite a low p-value. Five films in two years can produce extreme slopes. Compare the 10-year observed career sensitivity and the median/trimmed mean before asserting a general decline.
- Year trends and within-actor trends answer different statistical questions; differences do **not** demonstrate a causal actor-specific decline after controlling for historical reception.
- An all-corpus film reception time trend does not isolate changing participation/production opportunities, genre mix, survivorship, career-stage confounding, reviews or audience rating changes, or shifts in corpus inclusion.
- The 2023 observations end April 12, so 2023 is partial and later-period shifts can affect the estimated trend. This is a retrospective selected-corpus study.

## Verification

Run `python -m pytest -q tests/test_actor_reference_significance.py` from the extracted package. It tests exact master duplicate guards, annual mean equivalence to film-weighted regression, median computation, vectorized slope parity, shared-film weighting, 5+ eligibility, and end-to-end figure and bootstrap exports. All code is bundled; no internet access is needed.

## Existing thesis evidence (not a new significance verdict)

Existing actor OLS summary: 4,428 eligible actors, mean Critic slope **−1.2837246** and Audience slope **−1.1480217** points/decade. Annual mean Critic Score reference from the preserved 54-year table is **−0.2328533** points/decade (film-count-weighted WLS, HAC lag 3 p≈0.840). The available historical table did NOT include year-level median, and old actor-slope summary did not contain the film-level relationships needed to re-estimate the shared-film bootstrap. The full local run is necessary to produce complete significance evidence and actual overlay figures.
