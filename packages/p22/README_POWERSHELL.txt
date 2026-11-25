DMC THESIS | CHAPTER 3.2 v0.1 — FULL-CORPUS EXPLORATORY INFERENCE
=================================================================

PURPOSE
  Analyze all 13,180 canonical films observationally (NOT prospectively).
  Four targets: critic, audience, signed gap, absolute gap.
  Save transparent group contrasts, robust adjusted associations, and
  descriptive 5-fold leave-one-partition-out stability checks.
  Add C3-RQ7 through C3-RQ12 covering aging, tenure, and career changes.
  No personal career model runs without a verified long person-credit bridge.

INPUT PROTECTION
  Default corpus SHA256 is frozen from Chapter 3.1:
  d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2
  If the input hash differs, execution stops BEFORE writing outputs.
  Existing nonempty output directories are never overwritten.

EXTRACT
  Expand-Archive `
    -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_2_v01.zip" `
    -DestinationPath "$env:USERPROFILE\Downloads" `
    -Force

DEFINE PATHS
  $root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
  $py = "$root\.venv\Scripts\python.exe"
  $scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_2_v01"

DEPENDENCIES
  & $py -m pip install numpy pandas scipy statsmodels scikit-learn matplotlib pyarrow pytest

RUN TESTS
  Push-Location $scriptDir
  & $py -m pytest -q test_chapter3_2_v01.py
  Pop-Location

RUN FULL FILM-LEVEL PHASE 3.2
  & $py "$scriptDir\build_chapter3_2_inference_v01.py" `
    --input "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
    --output "$root\reports\chapter3\phase3_2_full_corpus_inference_v01" `
    --min-group-n 30 `
    --folds 5 `
    --seed 2026

RESULTS (all numerical, aggregate only; source Parquet remains unchanged)
  chapter3_2_summary.txt                Interpretive summary, key descriptive rankings
  omnibus_group_tests.csv              Welch ANOVA + Kruskal (exploratory)
  pairwise_group_differences.csv       Pairwise Welch contrasts, point estimates, CIs
  genre_one_vs_rest.csv                Non-exclusive genre comparisons, FDR q-values
  adjusted_ols_hc3.csv                 Adjusted score-point associations, HC3 CIs
  adjusted_ols_model_summary.csv       N, explanatory R2, design diagnostics
  kfold_effect_stability.csv           Non-predictive 5-fold stability of marginal effects
  career_field_inventory.csv           Possible columns, NOT a verified identity bridge
  career_data_readiness.txt            What career research cannot yet establish
  run_spec.json                        Hashes and reproducibility settings
  genre_unadjusted_*.png               Four descriptive bar plots

INTERPRETATION / LIMITATIONS
  FDR: BH applied separately over four testing families: omnibus, pairwise,
  genre, and multivariable-model coefficient tests. Interpret exploratory.
  OLS includes release year, MPA rating group, TMDB release pattern, and
  nonexclusive genre indicators where present. OLS is association, NOT causality.
  Reference categories for categorical dummy coefficients are data/design-based;
  coefficients are conditional comparisons relative to omitted levels.
  KFold is *not used to train and test predictions*; it checks if the magnitude
  and direction of observed group differences persist on overlapping 80% samples.
  These are not independent holdouts and offer no forward forecasting evidence.
  All-source corpus is a curated RT snapshot, not a representative census.
  Repeated films within franchises/production contexts may violate independent
  observation assumptions; robust HC3 SE address heteroskedasticity, NOT clustering.
  Groups marked missing are excluded from omnibus and pairwise comparisons.
  Binary genres overlap; one-vs-rest contrasts do not isolate independent genres.
  Do not use critic_score, audience_score, signed_gap, or absolute_gap as regressors.

OPTIONAL FUTURE CAREER BRIDGE AUDIT (only if a valid bridge already exists)
  & $py "$scriptDir\audit_career_bridge_v01.py" `
    --bridge "PATH\TO\verified_person_film_role_credits.csv" `
    --master "$root\data\processed\dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
    --output "$root\reports\chapter3\phase3_3_career_bridge_audit_v01"

  This audit requires film_id, person_id, role, birth_year, and
  first_professional_credit_year; an optional billing_order is valuable.
  It does NOT infer birth date, first credit year, or declining score slopes.

SHARE FOR REVIEW
  reports\chapter3\phase3_2_full_corpus_inference_v01\chapter3_2_summary.txt
  reports\chapter3\phase3_2_full_corpus_inference_v01\adjusted_ols_hc3.csv
  reports\chapter3\phase3_2_full_corpus_inference_v01\genre_one_vs_rest.csv
  reports\chapter3\phase3_2_full_corpus_inference_v01\career_data_readiness.txt
