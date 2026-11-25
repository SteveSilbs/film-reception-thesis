# Phase 1B v0.1 — Feature Engineering & Predictor Eligibility Review

## Purpose

Phase 1B v0.1 converts the closed Phase 1A v0.1 target-free metadata baseline into a documented set of predictor candidates and a conservative core predictor matrix. It does **not** join critic or audience outcomes, train models, tune hyperparameters, select features based on target association, or change Phase 0B scope.

The stage has four goals:

1. convert low-dimensional source metadata into explicit reproducible features;
2. classify every proposed feature as core, secondary, sensitivity/diagnostic, or prohibited;
3. enforce temporal safeguards on career-history variables; and
4. keep model-dependent preprocessing inside later training folds rather than learning global encodings from the full dataset.

## Phase 1A handoff contract

The build requires the validated Phase 1A artifacts:

- `data/processed/phase1a_metadata_backbone_v01.parquet`
- `data/processed/phase1a_imdb_person_links_v01.parquet`
- `reports/phase1a/phase1a_v01_output_hashes.json`

Before reading the data, Phase 1B verifies that both Parquet files still match the Phase 1A output-hash manifest. The expected current corpus is 13,180 films with one unique `film_id` and one unique effective IMDb ID per row.

## Canonical release timing

Phase 1B v0.1.1 uses the Rotten Tomatoes theatrical date (`releaseDateTheaters`) carried through Phase 0/Phase 1A as the canonical analysis chronology. This is the date field that defined the Phase 0 study window and is bounded by the April 2023 source snapshot. TMDB country-specific type-2/type-3 dates remain evidence for U.S.-theatrical scope, but are not allowed to rewrite release chronology because a TMDB record may describe a later rerelease.

The Rotten Tomatoes theatrical date remains available upstream as provenance and a cross-source diagnostic, but it is not simultaneously used as a second primary release-timing predictor in v0.1.

Derived timing features include:

- U.S. release year;
- cyclical month sine/cosine terms; and
- U.S. release day of week.

## Core predictor tier

The core tier is intentionally parsimonious and high-coverage. It includes:

- release year and month-cycle terms;
- release day of week;
- continuous runtime;
- RT multi-label genre indicators and genre count;
- English-language and language-missing indicators;
- grouped MPA rating;
- TMDB U.S. theatrical-release pattern;
- IMDb director count;
- IMDb writer count; and
- IMDb principal-cast count.

The core artifact is **not yet an encoded/scaled final model matrix**. Categorical encoders and numeric scalers, when used, must be fit inside the training data/fold during later modeling.

## Secondary predictor tier

Secondary features are plausible but require more cautious interpretation or preprocessing. They include:

- quadratic runtime;
- normalized base language;
- raw distributor label;
- rating-content descriptor count and transparent lexical indicators;
- corpus-relative prior-credit history for directors, writers, and principal cast; and
- approximate person-age summaries plus birth-year coverage shares.

Distributor and multicategory language encodings must be fit within training folds. v0.1 deliberately does not create a global top-N distributor list or target encoding from the full corpus.

## Multi-label genre features

The RT `genres_rt` pipe-delimited field is converted into one boolean indicator per observed genre label. A film may therefore belong to multiple genre features simultaneously. `genre_primary_rt` is not used as a substitute for the full multi-label representation.

## Rating-content indicators

The raw rating-content strings are not used as thousands of categorical levels. v0.1 creates transparent substring-based indicators for broad descriptors involving:

- violence;
- language/profanity;
- sexual content;
- nudity;
- drugs/substances/alcohol/smoking;
- frightening/disturbing content;
- thematic material; and
- peril/danger.

These are secondary features because descriptor wording and rating practices vary historically.

## Career-history temporal invariant

Career-history variables are **corpus-relative**, not complete industry filmographies.

For each credited person and role, a prior film is counted only if that film's canonical U.S. theatrical date is strictly earlier than the focal film's date. Same-date films are tied and do not count as prior to one another. Future credits therefore cannot increase an earlier film's experience feature.

Role-specific summaries include mean/max prior corpus films and the share of credited people with at least one prior corpus film. The labels explicitly retain `corpus` in their names to prevent overclaiming industry-wide experience.

A regression test adds a future film credit and verifies that features for earlier films remain unchanged.

## Person age

Approximate age is `canonical U.S. release year - IMDb birth year`. Invalid values outside 0–120 are set missing. Death year is not used because a death occurring after the focal release could encode future information.

Age variables are secondary because IMDb birth-year coverage is incomplete. Each role therefore also receives an age-known share.

## Sensitivity/diagnostic fields

Fields such as sound mix and RT-vs-IMDb/TMDB source conflicts remain outside the primary candidate frame. They are preserved upstream and listed in the predictor registry as sensitivity or diagnostic variables.

## Prohibited variables

Phase 1B prohibits:

- critic score;
- audience score;
- score gap and reception labels;
- box office;
- streaming-release timing;
- critic-review support/count fields; and
- award outcomes.

No target-aware feature selection or target encoding is performed.

## Outputs

Primary data artifacts:

- `data/processed/phase1b_feature_candidates_v01.parquet`
- `data/processed/phase1b_core_predictor_matrix_v01.parquet`

Primary review artifacts:

- `reports/phase1b/phase1b_v01_predictor_eligibility_registry.csv`
- `reports/phase1b/phase1b_v01_feature_missingness.csv`
- `reports/phase1b/phase1b_v01_core_feature_missingness.csv`
- `reports/phase1b/phase1b_v01_feature_tier_summary.csv`
- `reports/phase1b/phase1b_v01_genre_feature_prevalence.csv`
- `reports/phase1b/phase1b_v01_rating_content_feature_prevalence.csv`
- `reports/phase1b/phase1b_v01_language_base_levels.csv`
- `reports/phase1b/phase1b_v01_mpa_rating_group_levels.csv`
- `reports/phase1b/phase1b_v01_release_pattern_levels.csv`
- `reports/phase1b/phase1b_v01_career_history_coverage.csv`
- `reports/phase1b/phase1b_v01_summary.json`
- `reports/phase1b/phase1b_v01_output_hashes.json`

## Run order

```powershell
python -m pytest -q
python scripts/build_phase1b_features_v01.py
python scripts/verify_phase1b_v01_outputs.py
```

Phase 1B v0.1 does not claim a final thesis population or final fitted model specification. The next planned checkpoint is Phase 1C modeling-design and temporal-split preflight after the Phase 1B reports are reviewed.
