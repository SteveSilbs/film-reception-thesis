# Data and missing inputs

| Original file or evidence to locate | Why it matters |
|---|---|
| phase0_rt_candidate_cohort.parquet, original RT movie snapshot, theatrical release/ID matches, source snapshots and manual eligibility ledger | Reconstruct the selection flow and verify which individual films entered the corpus. |
| mpa_enrichment_v01_manual_review_queue.csv, mpa_enrichment_v01_manual_adjudication_queue.csv, mpa_enrichment_v03_nonmanual_overrides_resubmitted.csv, final applied decisions | Reconstruct MPA rating resolution. A queue records referrals; the final applied disposition determines the rating in the master. |
| data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet | Exact film-level master referenced by the modeling and actor code. Earlier flat-builder outputs alone do not establish equivalence. |
| data/processed/phase1c_temporal_split_assignments_v01.parquet | Calendar split membership. The aggregate diagnostic CSVs cannot reconstruct membership reliably. |
| reports/rf_four_targets_70_20_10_v01/ | Retrieve rf_v01_split_manifest.csv, rf_v01_predictor_manifest.csv, rf_v01_validation_candidate_results.csv, rf_v01_validation_predictions.csv, rf_v01_final_test_results.csv, rf_v01_test_predictions.csv, direct-vs-derived comparison and feature importance exports. Find the training script by searching the original scripts for this output directory. |
| data/processed/chapter2_2_plot_corpus_v02.parquet and chapter2_2_four_targets_v02.parquet | Synopsis text with its provenance and corresponding target rows. Restore the documented cache inputs for a from-scratch run. |
| data/raw/rotten_tomatoes_movie_reviews.csv | Review excerpts for retrospective TF-IDF and sentiment; restore the frozen version, ID crosswalk, aggregation, eligibility, sentiment resources and any manual annotations. |
| Original model reports and per-film predictions for each run | Preserve temporal block/fold, film ID, target, observed value, prediction, seed and model ID where recorded. Retain inner/outer assignments and trained stack specifications for nested CV. |
| reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz | The actor script requests this role-level bridge. A different entity–film bridge requires a documented equivalence check. |
| Oscar event, identity and control registries, matched sets and run reports | Required to reproduce the award event exclusions, matched sample and uncertainty estimates. |

For each external input, record provider, dataset title/version, original source URL, retrieval date, relative path, SHA-256, access terms, and the script that consumes it. Raw source text, credentials and third-party materials should stay out of Git unless redistribution is authorized. Where access is restricted, record how an authorized reviewer obtains the same snapshot. A changing API response alone cannot reproduce an old snapshot.
