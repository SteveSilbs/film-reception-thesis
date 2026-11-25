DMC CHAPTER 3.7 v0.1 — PAIRS-BOOTSTRAP CROSS-QUANTILE EXPLORATORY TESTS
======================================================================

Purpose
-------
Examine uncertainty of exactly two previously selected conditional quantile
coefficient differences:
 D01 documentary indicator in Critic Score, q90 coefficient minus q10;
 G01 release year per decade in Absolute Gap, q90 coefficient minus q10.

These were selected AFTER inspecting Chapter 3.4/3.5 coefficients. Even if a
bootstrap confidence interval excludes zero and Holm p<0.05, this is
post-selection exploratory evidence, NOT confirmatory inference.

Data and reproducibility
------------------------
Source cohort: exact 13,180-film immutable canonical master (SHA256 pinned).
Recreates EXACT Chapter 3.4 design from a bundled, SHA-pinned original source
script and the Chapter 3.4 audit; original 3.4 source estimates are compared
with the HiGHS LP quantile estimator before results are interpreted.
Source Chapter 3.4 directory MUST include:
  chapter34_run_audit.json
  chapter34_conditional_quantile_coefficients.csv
  chapter34_quantile_fit_audit.csv

Requirements: use existing thesis virtual environment. The nonparametric
bootstrap requires four unpenalized quantile fits per film resample and is
computationally intensive. Each replicate is checkpointed so an interrupted
run can continue using --resume. No predictive test data is being evaluated
for forecasting, and no original artifacts are modified.

HOW TO RUN IN WINDOWS POWERSHELL
-------------------------------
1. Expand this package into Downloads (folder name must be retained).
2. From any PowerShell prompt:

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_7_Quantile_Bootstrap_v01"
$priorDir = "$root\reports\chapter3\phase3_4_nonlinear_distributional_v01"

& $py -m pip install -r "$scriptDir\requirements.txt"
& $py -m pytest -q "$scriptDir\test_chapter37_quantile_bootstrap_v01.py"

& $py "$scriptDir\run_chapter37_quantile_bootstrap_v01.py" `
  --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
  --phase34-dir "$priorDir" `
  --output "$root\reports\chapter3\phase3_7_quantile_bootstrap_v01" `
  --bootstrap-reps 99 `
  --seed 2026

RESUME AFTER INTERRUPTION: run the SAME command with --resume at the end.
The run spec and source hashes must match. Do not delete the partial CSV.

Outputs:
  chapter37_summary.txt
  chapter37_run_spec.json
  chapter37_estimator_parity.csv
  chapter37_two_preselected_quantile_tests.csv
  chapter37_bootstrap_replicates.csv
  chapter37_methods_notes.md

Quality gates:
 * 99 minimum bootstrap replicates, >=95% successful bootstrap fits.
 * Chapter 3.4 source hash, master hash, feature names/reference groups, and
   original fit convergence must match.
 * If HiGHS coefficients differ noticeably from original statsmodels fits,
   the run is flagged REVIEW_ESTIMATOR_DIFFERENCE, not exact replication.
 * All p-values/intervals remain exploratory after prior feature selection.

CAVEATS
-------
Rounded/integervalued RT scores can cause non-unique conditional quantile
coefficient solutions. Bootstrap confidence intervals are approximate.
This is a film-row resampling design, not independent confirmation.
Only two earlier nominated comparisons tested; no causal interpretation.
The Chapter 3.3 writer old-vs-new specification discrepancy remains open.
