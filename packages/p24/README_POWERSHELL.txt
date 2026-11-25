DMC CHAPTER 3.4 v0.1 — NONLINEAR AND DISTRIBUTIONAL ANALYSIS
============================================================

Purpose
-------
Using the frozen 13,180-film canonical master, analyze all four targets in a
DESCRIPTIVE / OBSERVATIONAL manner. This is not prospective film-score forecasting.

Methods
-------
A. Four adjusted 5-df cubic B-spline OLS time-trend models, HC3 standard errors;
   compare linear-year vs spline AIC/R2 only descriptively. Standardized curves
   average each year setting over the observed covariate mix (not causal).
B. Five-fold leave-one-partition-out fitted trend STABILITY analysis. No test
   scoring, out-of-sample predictive performance, or confirmatory claims.
C. Unconditional 5/10/25/50/75/90/95th percentiles for all targets.
D. Conditional 10th/50th/90th quantile regressions for all four targets using
   the same release-year / MPA / release-pattern / genre design. Convergence
   warnings are flagged in their audit; do not interpret nonconverged results.
E. Four full-corpus HGBT models + four full-corpus Random Forest models;
   grouped in-sample permutation dependence on a small deterministic sample.
   This is NOT causal importance nor independent validation or feature effects.

Prespecified safety and comparability checks
--------------------------------------------
* Expected film count EXACTLY 13,180.
* Master SHA-256 EXACTLY d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2.
* Unique film IDs, outcome range, and existing signed-gap parity enforced.
* No critic/audience score, gap, ID, data provenance genre_literal flag, or
  review-derived target is used as an explanatory feature.
* Overlapping genre flags are not mutually exclusive.
* Numerical data are observational and not a representative random sample.
* Exploratory after previous Chapter 3 looks; no confirmatory hypothesis claims.
* Neither Phase 5L nor Chapter 3.3 artifacts are edited or overwritten.
* The writer early-career estimator mismatch remains OPEN. This package does
  not resolve it and does not infer true professional career start dates.

PowerShell (no Push-Location / Pop-Location necessary)
-----------------------------------------------------
Expand-Archive `
  -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_4_Nonlinear_Distributional_v01.zip" `
  -DestinationPath "$env:USERPROFILE\Downloads" `
  -Force

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_4_Nonlinear_Distributional_v01"

# If a dependency is missing, install it first:
# & $py -m pip install -r "$scriptDir\requirements.txt"

& $py -m pytest -q "$scriptDir\test_chapter34_v01.py"

& $py "$scriptDir\run_chapter3_4_nonlinear_v01.py" `
  --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
  --output "$root\reports\chapter3\phase3_4_nonlinear_distributional_v01" `
  --folds 5 `
  --quantile-max-iter 800 `
  --rf-trees 100 `
  --permutation-sample 1800

For a short model smoke check only (NOT a complete research run), add
--skip-quantile --skip-tree. Do not confuse this with a full phase result.

Outputs
-------
chapter34_summary.txt                      Main result summary
chapter34_run_audit.json                   Model inputs, references, warnings
chapter34_unconditional_quantiles.csv      Overall score distributions
chapter34_spline_model_comparisons.csv     Linear-year vs nonlinear spline
chapter34_spline_standardized_profiles.csv Standardized curves, HC3 intervals
chapter34_spline_fold_stability.csv        K-fold subset-fit trend stability
chapter34_conditional_quantile_coefficients.csv    Conditional quantile model terms
chapter34_quantile_fit_audit.csv           Convergence results
chapter34_tree_permutation_dependence.csv  In-sample model dependence
chapter34_tree_fit_audit.csv               In-sample model fit only
figure_spline_*.png                        Four figures

Upload for next review:
  chapter34_summary.txt
  chapter34_run_audit.json
  chapter34_spline_model_comparisons.csv
  chapter34_quantile_fit_audit.csv
  chapter34_tree_permutation_dependence.csv

Interpretation
--------------
No approach separates biological age from tenure; this is a film-level chapter
for reception and disagreement distribution, not a causal aging test.
Do not describe an in-sample tree R2 as out-of-sample predictive R2.
Do not describe standardized historical profiles as the causal effects of era.
