# DMC Chapter 3 — Actor Career Trajectory Robustness v0.2

**Purpose:** Extend the completed v0.1 actor study after the 4,428-actor, 13,180-film run. This is **retrospective, exploratory, observational research**, not a test of actor talent or any causal age effect.

## What is new

1. **Reconcile the apparent bootstrap disagreement.** The earlier 95% percentile interval for Audience Score release-year multipliers was negative, but the separately computed centered two-sided p value was approximately 0.074. A percentile interval is **not** necessarily dual to a separately centered test, particularly for biased or skewed multiplier distributions. Here both the p value and the confidence interval use the **same absolute-error statistic**, `|bootstrap_mean_slope - observed_mean_slope|`, so decisions agree by construction. The symmetric CI is `[observed - q, observed + q]`, where `q` is the conservative order-statistic cutoff. The p value is `(1 + count(|bootstrap - observed| >= |observed|))/(B+1)`. The output also retains the traditional percentile interval **only as a diagnostic**, never as a conflicting significance decision. This is a pragmatic multiplier approximation, **not** an exact null-based test or guarantee of coverage.
2. **Year-adjusted uncertainty.** Within the same multiplier draw used for the raw actor score, recompute all actor OLS slopes after subtracting each film's own-year **mean** and **median** of the corresponding target score (Audience uses Audience, not Critic). This uses full-corpus annual reference values, held fixed across resamples. Report both shared-film and release-year intervals for adjusted slopes, plus a same-draw `adjusted - raw` comparison.
3. **Period restrictions.** Refit individual actor slopes after excluding (i) partial 2023, (ii) pandemic release years 2020–2021, and (iii) 2020–2023. Actors must still have **at least five distinct included films** and two distinct years in each restriction; the cohort can change. For an apples-to-apples sense of composition, output the unrestricted slope of the very same qualified actor set alongside each restricted estimate. **Do not compare period-restricted coefficients as a randomized test of the pandemic**; films, career support, and selection differ.
4. **Supplementary high-dimensional fixed-effects model.** Fit `RT_score ~ actor fixed effects + release-year fixed effects + actor's observed film-order midrank`, reporting an **approximate two-way actor/film clustered sandwich standard error**. The film-order regressor counts the actor's previous credited theatrical films, treating same-year films as tied, scaled **per 10 additional observed film credits**. It is **not the same estimand** as the primary slope in points **per calendar decade**.
5. **Independent saved-output verifier.** Recalculates 24 primary CI/p comparisons from exported multiplier draws, confirms period-output rows and target coverage, and writes `independent_verification_summary.json`. It does **not** independently inspect all raw linkages or retrain the fixed-effects models. The main script separately validates that film IDs, scores, and release years in the actor panel **exactly match** the canonical master.
6. **Annual period trends.** For context, recompute film-count-weighted annual Critic and Audience Score mean and median time trends for the same historical restrictions, with Newey–West HAC (lag=3) standard errors.

## Nonidentification of elapsed career years with actor and year FE

A model including both actor fixed effects and calendar-year fixed effects **cannot separately identify** a linear `years since first observed film` slope, because

`observed_career_years_it = release_year_it - first_release_year_i`.

The `release_year_it` part is perfectly absorbed by calendar-year effects, while `first_release_year_i` is fixed for each actor and absorbed by actor effects. Omitting this algebraic constraint would produce a rank-deficient regression with misleading estimates. Instead, we use **observed film-order progression**, which is not generally an exact linear function of calendar year. Even so, it is not automatically causal or directly comparable with the original per-decade slope.

**Film fixed effects are also inappropriate for a film-level score as the only outcome:** films' scores would be completely absorbed. We use actor **and calendar-year** fixed effects, with actor **and film** clustering for uncertainty.

## Inputs

The canonical master is required:

`data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`

Preferred scored actor-film panel:

`reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz`

If that file does not exist, the program rebuilds the panel using:

`reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`

No per-actor **summary-only** fallback is permitted here: the shared-film and release-year tests and fixed-effects fit require exact actor-film observations. This deliberate restriction prevents overstating the statistical evidence.

Dependencies: `numpy`, `pandas`, `scipy`, `matplotlib`, `pyarrow`. The launcher checks both `.venv_phase6s` and `.venv`, then installed Python.

## Run with PowerShell

After downloading the ZIP into Downloads:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Actor_Trajectory_Robustness_v02"

Expand-Archive -LiteralPath "$pkg.zip" -DestinationPath "$HOME\Downloads" -Force

powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Actor_Trajectory_Robustness_v02.ps1" `
  -RepoRoot $repo
```

For a quick **non-thesis-quality smoke test** of the pipeline:

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Actor_Trajectory_Robustness_v02.ps1" `
  -RepoRoot $repo -BootstrapReps 199 `
  -OutputDir "$repo\reports\chapter3\actor_trajectory_robustness_v02_smoke"
```

If the scored actor panel is unavailable, use `-Source master_bridge`. Optional custom paths: `-MasterPath`, `-PanelPath`, `-BridgePath`, `-OutputDir`.

Full run uses **1,999 multipliers per cluster family**, fixed seed, and exports both 95% and Bonferroni-adjusted **97.5%** intervals for the two reception outcomes.

## Output folder

`reports/chapter3/actor_trajectory_robustness_v02/`

Files:

- `RESULTS_AND_SIGNIFICANCE.txt`: human summary including strict classifications.
- `analysis_summary.json`: complete estimates, adjusted bootstrap intervals and p values, FE coefficients, period trends, provenance and caveats.
- `independent_verification_summary.json`: standalone saved-output verification.
- `paired_bootstrap_replicates.csv`: exact paired draws for raw, year-mean adjusted, year-median adjusted slopes.
- `period_sensitivity.csv`: each period restriction, qualified actor count, raw/adjusted slopes, and matched-full cohort comparator.
- `annual_period_trends.csv`: Critic/Audience annual mean/median slopes, HAC intervals and p values.
- `fixed_effects_summary.csv`: FE film-order coefficients, SE, p, partial R², and support.
- `eligible_actor_slope_cohort.csv`: the individual primary cohort and its direct slopes.
- `01_shared_film_raw_vs_adjusted_ci.png`: raw vs adjusted mean actor slopes with synchronized film bootstrap 95% uncertainty.
- `02_period_restrictions.png`: four period sensitivity results.
- `03_supplementary_film_order_fe.png`: coefficients and approximate two-way-clustered intervals.

## Decision logic and restrictions

- The principal descriptive estimand remains the **equal-actor-weighted mean** of actor-specific OLS slopes (points per decade), with >=5 distinct films and >=2 release years.
- CI and p decisions for a given target, cluster family, and adjustment use one synchronized absolute-error rule. Values on the exact p threshold can differ by one Monte Carlo count; the code **aborts on a nonconsistent decision** rather than misreporting.
- A strict summary finding requires negative raw AND annual-mean-adjusted Bonferroni intervals under **both** shared-film and release-year bootstrap, plus negative slopes in each period restriction. **Failure** means *mixed evidence* under these strict checks, not proof of no trend.
- This is an **intentionally stringent exploratory synthesis** after multiple analyses. It is not a preregistered confirmatory test.
- The actor+year FE film-order coefficient **must not be converted to points per decade** and must not be treated as the same effect as the individual OLS slopes.
- Film-level observations repeat across actor careers. Missing actors and low-support/short-span careers may be selected nonrandomly. The film corpus is a selected score-complete sample. The 2023 observations end April 12.

## Testing

```powershell
cd "$HOME\Downloads\DMC_Chapter3_Actor_Trajectory_Robustness_v02"
python -m pip install pytest
python -m pytest -q tests\test_actor_trajectory_robustness_v02.py
```

The archive also contains `PREVIOUSLY_UPLOADED_ANNUAL_REFERENCE_ONLY.csv` and its provenance JSON: real-data annual mean/median sensitivity recalculated directly from the already submitted 54-year annual reference. These are **not** new actor-film tests.

The bundled test suite covers bootstrap CI/p consistency, FE identification, fixed-effect clustering, period restrictions, paired bootstrap delta arithmetic, exact film linkage, conflicting film credits, and an end-to-end synthetic run with independent result verification.

## Prior submitted results preserved (not rerun from raw film data here)

- Canonical population 13,180 films; 4,428 actors with >=5 films.
- Mean actor per-decade slopes: Critic **−1.2837246**, Audience **−1.1480217**.
- Prior shared-film 95% percentile interval: Critic `[−2.082,−0.847]`; Audience `[−1.785,−0.801]`.
- Prior release-year 95% **percentile** interval: Critic `[−2.430,−0.605]`; Audience `[−2.579,−0.135]`.
- Prior release-year Audience **centered** two-sided p approximately 0.074, illustrating why different inference rules must not be merged into one significance claim.

**The new real-data CIs, FE estimates, and period-restricted actor slopes require running against your local actor-film panel/master. No new real actor-level statistical significance is claimed by this ZIP alone.**
