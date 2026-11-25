# Phase 6S v0.5.1 — Population Scope and Reanalysis Policy

## Definitions

A film count in an estimand's results table is the number of **films eligible for that estimand**, not the number of newly added films. A review count is a count of *criticism excerpts*. Multiple model instruments or model specifications repeatedly analyze the same films. A chronological split can partition a population without adding films.

## The three questions that must not be confused

1. **Did Phase 6S include films outside the canonical 13,180-film US theatrical master?** The actual v0.2 and v0.4 sources explicitly restrict to canonical `film_id` and validate set equality, respectively. Existing reports are consistent with that requirement.
2. **Did S3, S4 and S5 analyze the same number of films?** No, eligibility differs: S3/S4 need >=5 excerpts, S5 >=3 excerpts from each critic group; these are overlapping subsets.
3. **Are all 13,180 films exactly those eligible for the frozen predictive model V1/V2?** Not proven just by Phase 6S counts. A model may use a smaller eligible sample or separate training/validation/test cohorts. Verify its *actual saved roster* by exact film identifiers.

## Frozen invariants

Do not alter original `data/raw/rotten_tomatoes_movie_reviews.csv`, canonical master, v0.2 review and film scoring Parquets, v0.4 feature Parquet, frozen predictive models or their split manifests, v0.3 sample and v0.3.1/a annotation history.

## If exact predictive membership differs

- Define the predictive model version and **which population**: development+validation+test, train-only, or final-test-only. Do not compare a test-only cohort to the entire master and call the non-test films leakage.
- Build an explicitly labeled matched-cohort export, including films with missing review text as unmatched measurement coverage (not deleted films), then recompute the film-level model eligibility on the matched cohort.
- Refit S3/S4/S5 and the retrospective CV using the matched film frame in a **new version**; preserve historical period splits and all pre-registered controls where estimable. Handle absent categories/zero variance transparently; freeze new population-specific estimands before reviewing new results.
- Validate membership via exact set hashes, observed counts, no nonpredictive review rows, output digests and new independent verification.
- Distinguish two interpretations: a 13,180-film canonical US-theatrical reception analysis versus a possibly smaller predictive-model-aligned supplemental analysis. Both can coexist if appropriately titled.

## No manual film re-filtering from scores or model predictions

Do not select films based on critic–audience gap, sentiment score, model error, film year alone, or which films improve p-values. Cohort membership must come from the frozen predictive-model split/eligibility artifact, applied **before** re-estimation.
