DMC CHAPTER 3.8 v0.1 — QUANTILE BOOTSTRAP PRECISION AND PERIOD SENSITIVITY
==============================================================================

GOAL
----
Improve Monte Carlo precision for exactly TWO previously selected exploratory
hypotheses using 299 paired film-level bootstrap resamples in total (reuse the
original 99 Phase 3.7 draws). Examine the same q90-minus-q10 coefficients in
1970-2023, 1980-2023, 1970-2018 and 1980-2018 release cohorts.

Unaltered models use Chapter 3.4's SHA-frozen film-characteristic design and
Phase 3.7's SHA-frozen quantile estimator/seed. All prior inputs are READ ONLY.
Bootstrap p-values and intervals are post-selection EXPLORATORY, not evidence
from an external sample or a causal experiment.

Windows PowerShell — extract downloaded ZIP into Downloads, then:

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_8_Quantile_Sensitivity_v01"
$phase34 = "$root\reports\chapter3\phase3_4_nonlinear_distributional_v01"
$phase37 = "$root\reports\chapter3\phase3_7_quantile_bootstrap_v01"

& $py -m pip install -r "$scriptDir\requirements.txt"
& $py -m pytest -q "$scriptDir\test_chapter38_quantile_sensitivity_v01.py"

& $py "$scriptDir\run_chapter38_quantile_sensitivity_v01.py" `
  --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
  --phase34-dir "$phase34" `
  --phase37-dir "$phase37" `
  --output "$root\reports\chapter3\phase3_8_quantile_sensitivity_v01" `
  --bootstrap-reps 299

If interrupted, repeat the SAME command with --resume appended. The existing
output directory/run specification is checked against source hashes, settings,
and the untouched 99 original draws. Do NOT delete the checkpoint.

Expected outputs:
 chapter38_summary.txt
 chapter38_run_spec.json
 chapter38_bootstrap_replicates.csv
 chapter38_extended_bootstrap_tests.csv
 chapter38_period_restriction_sensitivity.csv
 chapter38_prior_phase37_tests_read_only_copy.csv

IMPORTANT
---------
- Original 99 Phase 3.7 resamples must have succeeded and be present in
  chapter37_bootstrap_replicates.csv under the Phase 3.7 output folder.
- Requires EXACT original Phase 3.4 inputs and the same original Phase 3.7 seed.
- Phase 3.8 does NOT automatically change Phase 3.7's original output directory.
- If a historical subset becomes rank deficient it is marked SKIP; do not
  interpret the absence of a fit as evidence for/against the hypothesis.
- No new quantile hypotheses are selected from prior data; uncertainty estimates
  remain post-selection. Historical cohort selection and retrospective RT score
  snapshots are not resolved.
- Phase 5L writer early-career coefficient discrepancy remains open.
