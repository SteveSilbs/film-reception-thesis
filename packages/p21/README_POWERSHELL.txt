DMC CHAPTER 3.1 — FULL-CORPUS FOUR-TARGET PROFILE v0.1
=======================================================
Purpose: begin non-predictive Chapter 3 using all 13,180 films.

Input: the frozen canonical Parquet (READ ONLY).
Outputs: simple PNG figures, CSV summary tables, and one TXT report.
No models fitted; no K-folds yet. K-folds will be used in Phase 3.3
for assessing stability of adjusted nonlinear association findings.

1) Extract ZIP to C:\Users\steph\Downloads\DMC_Chapter3_Phase3_1_v01

2) Run PowerShell:

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_1_v01"

Push-Location $scriptDir
& $py -m pytest -q test_chapter3_1_v01.py
Pop-Location

& $py "$scriptDir\build_chapter3_1_corpus_audit_v01.py" `
  --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
  --output "$root\reports\chapter3\phase3_1_full_corpus_profile_v01"

3) Review first:
Get-Content "$root\reports\chapter3\phase3_1_full_corpus_profile_v01\chapter3_1_summary.txt"

Outputs:
  chapter3_1_summary.txt
  target_descriptives.csv
  target_correlations_pearson.csv
  target_correlations_spearman.csv
  field_missingness.csv
  groups_release_decade.csv [if source has release_year]
  groups_mpa_rating_group.csv [if field exists]
  groups_tmdb_release_pattern.csv [if field exists]
  groups_genre_multimembership.csv [if genre flags exist]
  critic_score.png
  audience_score.png
  signed_gap_audience_minus_critic.png
  absolute_gap.png
  critic_vs_audience_hexbin.png

Preflight protects against unexpected row counts, duplicate IDs, invalid
scores, or inconsistent pre-existing gap fields. It will stop rather
than silently repairing the canonical dataset.

Methodology notes: this is a population description of the available
Rotten Tomatoes snapshot, not all US films. Group differences are not
causal, and selection/missing score bias remains. Genre categories overlap.

If packages are missing in the thesis venv, run:
& $py -m pip install pandas numpy matplotlib pyarrow pytest
