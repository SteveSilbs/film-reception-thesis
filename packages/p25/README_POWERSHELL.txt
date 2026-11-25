DMC THESIS CHAPTER 3.5 v0.1 — NONLINEAR/DISTRIBUTIONAL ROBUSTNESS
===================================================================
Purpose:
- Read and validate the exact Chapter 3.4 source feature design and inputs.
- Refit linear and spline historical models in five alternative release-year cohorts.
- Retain full-corpus spline knots when restricting the date range, so the
  model specification is held fixed; report in-sample differences only.
- Summarize the original Chapter 3.4 leave-one-fold-out trend estimates.
- Inspect all 12 original conditional quantile fits and summarize coefficient
  differences at q=.10 / .50 / .90 without cross-quantile significance claims.
- Compare HGBT and Random Forest top-five permutation-reliance rankings;
  original in-sample permutation estimates have only TWO repeats.
- NO forecasts, NO causal claims, NO conclusion from p-value mining.

PREREQUISITES
1. Chapter3.4 v0.1 must already have run on your real master and saved its output.
2. The original v0.1 Chapter3.4 script must be available under Downloads.
3. The 13,180-film master SHA must match the frozen canonical SHA.

RUN (PowerShell; execute separate commands on separate lines):
$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_5_Robustness_v01"
$priorDir = "$root\reports\chapter3\phase3_4_nonlinear_distributional_v01"
$priorScript = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_4_Nonlinear_Distributional_v01\run_chapter3_4_nonlinear_v01.py"

& $py -m pytest -q "$scriptDir\test_chapter35_v01.py"

& $py "$scriptDir\run_chapter3_5_robustness_v01.py" `
  --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
  --phase34-dir "$priorDir" `
  --phase34-script "$priorScript" `
  --output "$root\reports\chapter3\phase3_5_robustness_v01"

OUTPUTS
- chapter35_summary.txt
- chapter35_run_audit.json
- chapter35_subset_spline_comparisons.csv
- chapter35_year_fold_stability.csv
- chapter35_quantile_coefficient_heterogeneity.csv
- chapter35_tree_method_consensus.csv
- chapter35_tree_original_ranks.csv

DATA GOVERNANCE
- Source datasets and prior Phase 3.4 artifacts are READ ONLY.
- Do not interpret standardized historical spline curves as causal year effects.
- Date-restricted models are descriptive sample-sensitivity checks, not
  independent forecasting validation.
- Genre indicators overlap; no causal genre attribution is attempted.
- True professional tenure and actor/director/writer age are not evaluated here.
