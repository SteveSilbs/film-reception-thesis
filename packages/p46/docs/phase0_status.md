# Phase 0 Status — Rotten Tomatoes Target Corpus

## Executed source fingerprint

- File: `rotten_tomatoes_movies.csv`
- SHA-256: `7a2e0e33d77def8b5da502227d9465a07c4131055c5a4c55d0653e2a490512bf`
- Raw rows: 143,258
- Raw columns: 16
- Exact provenance: **unresolved; must be confirmed before thesis freeze**

The user-supplied Kaggle URL points to the Stefano Leone Rotten Tomatoes dataset, but the observed 143K+ schema corresponds closely to the later Massive Rotten Tomatoes Movies & Reviews dataset. The notebook records both URLs without asserting an unverified attribution.


## Canonical schema and target implementation

Phase 0 now normalizes the source-specific Rotten Tomatoes CSV schema immediately after ingestion. Raw field names are confined to `src/dmc_thesis/schema.py`; all downstream analysis and processed exports use the canonical project schema.

The canonical score fields are `audience_score` and `critic_score`, the film identifier is `film_id`, the theatrical date is `release_date_theaters`, and runtime is `runtime_minutes`. `config/project.yaml` is the single source of truth for canonical column names and target thresholds. Target construction is implemented only in `src/dmc_thesis/labels.py`; the Phase 0 notebook calls `add_configured_target_columns()` once and subsequently only summarizes the generated outcomes.

Automated tests enforce this contract and fail if required schema keys disappear, the raw source schema changes unexpectedly, or configured target construction diverges from the primary sensitivity column.

## Target snapshot semantics and staleness

The schema-matching Massive Rotten Tomatoes dataset documents that its Rotten Tomatoes data were scraped **as of April 12, 2023**. Phase 0 therefore uses **2023-04-12 as a provisional operational source snapshot date**, pending final confirmation that the uploaded SHA-256 file belongs to that exact dataset/version.

Supporting source pages:
- https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews
- https://editorial.rottentomatoes.com/article/tomatometer-scores/

The target scores are interpreted as **point-in-time Rotten Tomatoes measurements observed in the April 12, 2023 source snapshot**. They are not assumed to reproduce the critic or audience scores that existed when each film originally opened. Rotten Tomatoes has explicitly described the Tomatometer as a living measure that can change as new, archival, or rediscovered reviews are added.

The Phase 0 empirical theatrical-release window is now explicitly:

`1970-01-01 <= release_date_theaters <= 2023-04-12`

There are **116 deduplicated 1970+ records dated after the snapshot boundary**. None has both valid RT target scores. They are now excluded explicitly at the snapshot gate rather than disappearing indirectly through the missing-score requirement.

Because the April 2023 snapshot predates the August 27, 2026 thesis reference date by **1,233 days (approximately 3.38 years)**, the current corpus must not be described as extending through 2026 or to the present. Unless a newer approved source is added, the thesis should state the study period as **1970 through April 12, 2023** and disclose that post-April-2023 releases are outside the observed dataset.

Candidate exports now retain `score_snapshot_date`, `snapshot_lag_days`, and `snapshot_lag_years` as measurement/provenance fields. The median film in the current cohort was released about **12.53 years before the source snapshot**, illustrating why snapshot reception and release-time reception are not interchangeable constructs.

## Population-first candidate-cohort ledger

Phase 0 now establishes the candidate population **before** assessing target-score availability. Redundant exact-copy rows are removed first; theatrical/date eligibility comes next; only then are Rotten Tomatoes target scores required.

| Step | Remaining rows | Excluded at step |
|---|---:|---:|
| Raw source | 143,258 | — |
| Remove redundant exact-copy rows | 142,054 | 1,204 |
| Plus parseable theatrical release date | 30,512 | 111,542 |
| Plus theatrical release >= 1970-01-01 | **24,298** | 6,214 |
| Plus theatrical release <= 2023-04-12 source snapshot | **24,182** | **116** |
| Plus both RT target scores valid on 0–100 scale | **16,492** | **7,690** |

Thus the scientifically relevant target-availability denominator is **24,182 deduplicated theatrical records within the explicit January 1, 1970 through April 12, 2023 study window**. Of these, 16,492 (68.20%) have both valid Rotten Tomatoes target scores and 7,690 (31.80%) do not.

The candidate cohort contains 16,492 unique RT IDs and spans theatrical releases from 1970-01-01 through 2023-04-07.

## Row-level exclusion provenance

Every one of the 143,258 raw source rows now receives:

- `source_row_number`
- `is_duplicate_id`
- `is_conflicting_duplicate_id`
- `is_redundant_exact_duplicate`
- `dedup_kept`
- `has_parseable_theatrical_date`
- `release_on_or_after_start_date`
- `release_on_or_before_snapshot_date` and `release_after_snapshot_date`
- audience/Tomatometer presence, validity, and out-of-range flags
- `eligible_after_dedup`
- `eligible_after_theatrical_date`
- `eligible_after_start_date`
- `eligible_after_snapshot_boundary` / `eligible_after_date_window`
- `eligible_after_scores`
- `phase0_included`
- one mutually exclusive `phase0_exclusion_reason`
- `phase0_manual_review_required` and `phase0_manual_review_reason`

The complete generated audit is written to `reports/phase0/phase0_row_eligibility_audit.csv.gz` and intentionally kept out of Git history because it is a large reproducible derivative.

### Primary exclusion reasons

| Reason | Rows |
|---|---:|
| Missing/unparseable theatrical date | 111,542 |
| Theatrical release before 1970 | 6,214 |
| Missing/invalid Tomatometer only | 3,953 |
| Missing/invalid both scores | 2,926 |
| Redundant exact duplicate | 1,204 |
| Missing/invalid audience score only | 811 |
| Theatrical release after 2023-04-12 snapshot | 116 |
| **Included** | **16,492** |

## Conflicting duplicate-ID review

The raw source contains two IDs with non-identical duplicate records:

- `nick_fury_agent_of_shield`
- `our_kind_of_traitor_2016`

These records are **not** automatically collapsed as exact duplicates. The complete source records are exported to `phase0_conflicting_duplicate_records.csv`.

One included candidate row (`our_kind_of_traitor_2016`) carries `phase0_manual_review_required = True` because a second, largely blank source record shares its RT ID. The blank companion independently fails the theatrical-date gate, so the objective Phase 0 population rules still yield one included row for that ID; the source conflict remains visible for later identity review.


## Score-availability / selection diagnostics

The relevant selection population is the **24,182 deduplicated theatrical records dated from 1970-01-01 through the provisional 2023-04-12 source snapshot** immediately before the target-score gate.

- Both valid RT target scores: **16,492 (68.20%)**
- One or both target scores unavailable/invalid: **7,690 (31.80%)**

Score availability varies materially across observed characteristics:

### Release era

| Release decade | Date-eligible | Scored | Score availability |
|---:|---:|---:|---:|
| 1970s | 1,254 | 737 | 58.77% |
| 1980s | 1,558 | 1,074 | 68.93% |
| 1990s | 2,736 | 1,945 | 71.09% |
| 2000s | 5,691 | 4,153 | 72.97% |
| 2010s | 9,546 | 6,703 | 70.22% |
| 2020s | 3,397 | 1,880 | 55.34% |

### Runtime

Scored films have a mean runtime of **103.50 minutes** and median of **100 minutes**, versus **95.61 minutes** and median **92 minutes** among target-missing films. The standardized mean difference is **0.359**, indicating a non-trivial observed composition difference.

### Metadata completeness

Several fields are substantially more complete among scored films than among target-missing films:

| Field | Scored available | Unscored available | Difference |
|---|---:|---:|---:|
| Box office | 65.41% | 11.56% | +53.85 pp |
| Distributor | 90.17% | 51.08% | +39.09 pp |
| Rating | 46.94% | 11.59% | +35.36 pp |
| Rating contents | 46.94% | 11.59% | +35.36 pp |
| Sound mix | 41.66% | 12.86% | +28.80 pp |
| Streaming release date | 94.39% | 70.59% | +23.81 pp |
| Writer | 87.85% | 78.56% | +9.29 pp |

These completeness differences remain visible within multiple release decades, so they are not explained solely by the age composition of the source database.

### Genre and language

Score availability also differs across major observed categories. Examples include:

- Documentary: **59.37%**
- Horror: **61.92%**
- Drama: **66.16%**
- Comedy: **72.58%**
- Romance: **76.27%**
- Biography: **84.26%**

For major original-language categories, examples include:

- Chinese: **57.08%**
- Hindi: **59.88%**
- Spanish: **59.62%**
- English: **70.28%**
- French (France): **77.96%**
- English (United Kingdom): **76.63%**

Accordingly, the scored Rotten Tomatoes cohort should **not** be described as a random subsample of all date-eligible theatrical records in the source. These diagnostics demonstrate selection on observed characteristics, but they do not establish a formal missingness mechanism or quantify the resulting bias in later model estimates.

The selection audit must be repeated after the U.S.-scope and feature-film restrictions are applied.

## Provisional gap-direction balance

For `score_gap = audience_score - critic_score`:

| Threshold | Critic higher | Similar | Audience higher |
|---:|---:|---:|---:|
| ±5 | 40.86% | 21.34% | 37.80% |
| ±10 | 30.61% | 39.15% | 30.24% |
| ±15 | 21.78% | 54.29% | 23.93% |

The ±10 definition remains the provisional primary **gap-direction** specification; ±5 and ±15 are retained as sensitivity analyses. These labels do not imply that either group liked the film.

## Polarity / isolation outcome

Using 60% as the positive threshold for both RT scores:

| Polarity class | Films | Share |
|---|---:|---:|
| Both positive | 7,456 | 45.21% |
| Both negative | 4,882 | 29.60% |
| Audience positive / critics negative | 2,094 | 12.70% |
| Critics positive / audience negative | 2,060 | 12.49% |

The two cross-threshold classes contain **4,154 films (25.19%)** and are marked `is_polarized = True`. This is the project's true polarization/isolation outcome, distinct from simple score-gap direction.


## Missingness-by-era diagnostics

Phase 0 now exports metadata missingness by release decade for both the date-eligible population and the scored candidate cohort, plus per-field drift summaries showing the minimum, maximum, and range of missingness across decades. A second candidate-cohort table stratifies missingness by the joint Rotten Tomatoes policy release-era proxy. These tables are intended to detect cases where missing-value patterns encode release era and therefore need special care in temporal validation.

In the scored candidate cohort, the largest across-decade missingness ranges are substantial:

| Field | Minimum missing | Maximum missing | Range |
|---|---:|---:|---:|
| Box office | 11.77% | 92.67% | **80.90 pp** |
| Sound mix | 12.29% | 81.60% | **69.31 pp** |
| MPA/rating field | 30.99% | 99.07% | **68.08 pp** |
| Rating contents | 30.99% | 99.07% | **68.08 pp** |
| Writer | 7.61% | 32.40% | **24.80 pp** |
| Distributor | 3.67% | 26.32% | **22.65 pp** |
| Streaming date | 1.60% | 19.36% | **17.77 pp** |

Examples of directional drift include distributor missingness declining from **26.32% in the 1970s to 3.67% in the 2020s**, while streaming-release-date missingness rises to **19.36% in the 2020s**. These patterns reinforce that missing-value treatment can encode release era and must be performed inside temporal validation folds.

## Tightened Rotten Tomatoes release-era indicators

The former ambiguous `rt_audience_release_regime` field has been removed. Phase 0 now uses release-date policy proxies:

- `rt_critic_criteria_release_era` — release before vs. on/after the **2018-08-28** critic-criteria refresh;
- `rt_audience_verification_release_era` — release before vs. on/after the **2019-05-23** Verified Audience launch;
- `rt_joint_policy_release_era` — three mutually exclusive release periods spanning those breakpoints;
- boolean boundary flags for each policy date.

These are **release-date policy proxies, not score-regime provenance fields**. The August 28, 2018 critic breakpoint uses the date of Rotten Tomatoes' official criteria-refresh announcement as an operational breakpoint. The May 23, 2019 audience breakpoint is the documented launch date of Verified Ratings. Phase 0 deliberately does not create a separate February 25, 2019 score-regime indicator because that earlier audience-system update concerned the pre-release Want-to-See percentage/comments and continued to describe the released-title Audience Score as the percentage of positive user ratings.

The candidate cohort is distributed across the combined release-era proxy as follows:

- pre-2018 critic refresh: **13,501 films (81.86%)**;
- 2018 critic refresh to pre-Verified Audience launch: **652 (3.95%)**;
- post-Verified Audience launch: **2,339 (14.18%)**.

These proportions describe release timing only. They do not establish that an older movie's April 2023 Tomatometer was generated solely under pre-2018 critic criteria, nor that every post-May-2019 stored audience score in the source is definitively the verified-only score.

Official Rotten Tomatoes sources:
- https://editorial.rottentomatoes.com/article/updated-tomatometer-critics-criteria/
- https://editorial.rottentomatoes.com/article/introducing-verified-audience-score/

## Unresolved gates

Phase 0 deliberately does **not** yet exclude films by language, country, or runtime. Before final cohort freeze:

1. define "American Feature Film release" operationally;
2. add a defensible U.S. production/release-market field;
3. justify a feature-film definition;
4. resolve stable external IDs (e.g. IMDb/TMDb or another approved source);
5. manually resolve/confirm the surviving conflicting duplicate-ID history;
6. confirm the exact Kaggle dataset version/license represented by the SHA-256 fingerprint.

## Next notebook

`Phase 0B — U.S. Scope, Feature-Film Definition & Cross-Source ID Resolution`

## Reproducibility hardening (v1.8)

Phase 0 now treats reproducibility as an executable contract. The paired raw movie/review files are SHA-256 pinned and asserted before analysis. Core population construction has moved into tested `src/dmc_thesis/phase0.py` functions. Deterministic CSV/gzip/JSON writers and output hashing live in `src/dmc_thesis/reproducibility.py`. A clean thesis environment is specified by `.python-version` plus `requirements-lock.txt`, and the canonical processed cohort is required to be written as typed Parquet with the locked `pyarrow` version. `phase0_output_hashes.json` is generated last and hashes every finalized Phase 0 artifact except itself.
