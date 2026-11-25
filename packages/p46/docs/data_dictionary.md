# Data Dictionary

## Phase 0 canonical source fields

These names are the project-wide analytical schema after source ingestion. Source-specific Rotten Tomatoes/Kaggle field names are confined to `src/dmc_thesis/schema.py`.

| Canonical field | Timing | Primary model? | Notes |
|---|---|---:|---|
| `film_id` | identifier | no | Rotten Tomatoes source ID; external cross-source IDs added later |
| `title` | pre | identifier | not modeled as raw title initially |
| `audience_score` | post/snapshot | **TARGET** | Rotten Tomatoes audience percentage observed in source snapshot |
| `critic_score` | post/snapshot | **TARGET** | Rotten Tomatoes critic percentage observed in source snapshot |
| `mpa_rating_raw` | pre/source | maybe | raw RT rating field; normalization required before modeling |
| `rating_contents_raw` | pre/source | maybe | raw RT content-rating detail |
| `release_date_theaters` | pre | yes | parsed theatrical release date |
| `release_date_streaming` | post or contemporaneous | no by default | timing varies; not assumed pre-release |
| `runtime_minutes` | pre | yes | numeric runtime |
| `genres_raw` | pre/source | yes after normalization | raw multi-genre string |
| `original_language_raw` | pre/source | maybe | not a proxy for U.S. status |
| `director_raw` | pre/source | maybe | normalization / ID resolution required |
| `writer_raw` | pre/source | maybe | normalization / ID resolution required |
| `box_office_raw` | post | **no** | leakage for pre-release prediction; selection diagnostic only |
| `distributor_raw` | pre/source | maybe | normalization required |
| `sound_mix_raw` | pre/source | maybe | high missingness; suitability unresolved |

## Derived outcome and provenance fields

| Field | Timing | Primary model? | Notes |
|---|---|---:|---|
| `release_year` | pre | yes | derived from `release_date_theaters` |
| `release_decade` | pre | yes/descriptive | temporal diagnostics |
| `score_gap` | post | **TARGET** | `audience_score - critic_score` |
| `gap_direction_class` | post | **TARGET** | configured primary gap threshold |
| `gap_direction_t5` | post | sensitivity | ±5 gap classification |
| `gap_direction_t10` | post | sensitivity | ±10 gap classification |
| `gap_direction_t15` | post | sensitivity | ±15 gap classification |
| `polarity_class` | post | **TARGET** | four-way positive/negative combination at configured 60% threshold |
| `is_polarized` | post | **TARGET** | true when critic and audience scores lie on opposite sides of 60% |
| `polarization_direction` | post | **TARGET** | direction of cross-threshold polarization or `not_polarized` |
| `score_snapshot_date` | provenance | no | provisional fixed source snapshot date: 2023-04-12 |
| `snapshot_lag_days` | provenance | no | release-to-snapshot measurement age |
| `snapshot_lag_years` | provenance | no | release-to-snapshot measurement age |

## Future enrichment fields

These are not part of the Phase 0 RT schema and should be added only with documented provenance.

| Field | Timing | Primary model? | Notes |
|---|---|---:|---|
| `imdb_id` / other external ID | identifier | no | stable cross-source resolution |
| `production_countries` | pre | yes/scope | needed to operationalize American-film scope |
| `us_release_status` | pre | yes/scope | alternative/release-market scope variable |
| `cast_ids` | pre | maybe | high-cardinality representation required |
| `director_ids` | pre | maybe | normalized external IDs |
| `writer_ids` | pre | maybe | normalized external IDs |
| `production_companies` | pre | maybe | |
| `budget_usd` | pre | yes | inflation adjustment recommended |
| `source_ip_type` | pre | yes | original/sequel/remake/adaptation/etc. |
| `critic_review_text` | post | no | secondary NLP only |
| `audience_review_text` | post | no | secondary NLP only |
| `final_box_office` | post | no | leakage for primary pre-release prediction |

For every added field document source, acquisition date, license/usage note, transformation, missingness, and whether it was knowable before release.

## Phase 0 critic-review support fields

| Field | Role | Primary model? | Definition |
|---|---|---:|---|
| archived_critic_review_count | measurement support | no | distinct archived `reviewId` rows for the film after exact-ID deduplication |
| archived_fresh_critic_review_count | measurement support | no | archived reviews labeled Fresh |
| archived_rotten_critic_review_count | measurement support | no | archived reviews labeled Rotten |
| archived_top_critic_review_count | measurement support | no | archived reviews flagged Top Critic |
| archived_distinct_critic_count | measurement support | no | distinct critic names in the archive |
| archived_distinct_publication_count | measurement support | no | distinct publication names in the archive |
| archived_review_first_date | provenance | no | earliest archived review date |
| archived_review_last_date | provenance | no | latest archived review date |
| archived_tomatometer_reconstructed | reconciliation | no | 100 × Fresh / archived critic review count |
| archived_tomatometer_abs_error_pp | reconciliation | no | absolute percentage-point difference between rounded reconstructed share and stored `critic_score` |
| archived_fresh_share_wilson95_width_pp | support diagnostic | no | Wilson interval width for the observed archived Fresh proportion |
| archived_critic_review_count_band | support diagnostic | no | descriptive count band; not a reliability grade |

Audience-rating count is not available in the paired 2023 massive source and remains unresolved.


## Phase 0 temporal diagnostic fields

| Field | Role | Interpretation |
|---|---|---|
| `rt_critic_criteria_release_era` | diagnostic | Release before vs. on/after the 2018-08-28 critic-criteria refresh; **not** score provenance |
| `rt_audience_verification_release_era` | diagnostic | Release before vs. on/after the 2019-05-23 Verified Audience launch; **not** proof of verified-only score content |
| `rt_joint_policy_release_era` | diagnostic | Three-period release-era proxy spanning the two policy dates |
| `release_on_or_after_critic_criteria_refresh` | diagnostic boolean | Release-date boundary flag |
| `release_on_or_after_verified_audience_launch` | diagnostic boolean | Release-date boundary flag |
