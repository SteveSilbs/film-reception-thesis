# Research Design

## Unit of analysis
One U.S. theatrical feature-film release.


## Schema and target-definition contract

The analytical pipeline uses a canonical snake-case schema. Source-specific Rotten Tomatoes/Kaggle names are translated once during ingestion by `src/dmc_thesis/schema.py`. The canonical field names are configured in `config/project.yaml`; target thresholds and polarity rules are configured separately and do not duplicate column-name configuration.

All target construction is performed by `src/dmc_thesis/labels.py`. Analysis notebooks must import and call the configured target functions rather than reimplementing score gaps, thresholds, or polarity logic inline.

## Outcomes

### Continuous reception gap
- `critic_score`: Rotten Tomatoes critic score, 0-100
- `audience_score`: Rotten Tomatoes audience score, 0-100
- `score_gap = audience_score - critic_score`

### Gap-direction target
At threshold `T`:
- `audience_higher`: gap > +T
- `similar_reception`: -T <= gap <= +T
- `critic_higher`: gap < -T

Analyze threshold sensitivity at 5, 10, and 15 points. The labels intentionally describe score direction rather than favorability.

### Polarization / isolation target
Using Rotten Tomatoes' 60% positive threshold:
- `both_positive`: audience >= 60 and critics >= 60
- `both_negative`: audience < 60 and critics < 60
- `audience_positive_critics_negative`: audience >= 60 and critics < 60
- `critics_positive_audience_negative`: critics >= 60 and audience < 60

`is_polarized = True` only for the two cross-threshold cases. `polarization_direction` records which group is positive, otherwise `not_polarized`.

These are separate constructs: a large score gap can occur while both groups remain positive or both remain negative.

## Target measurement time and source snapshot

Phase 0 currently treats **April 12, 2023** as the provisional Rotten Tomatoes source snapshot date, based on the documentation of the schema-matching Massive Rotten Tomatoes Movies & Reviews Kaggle dataset. Exact dataset/version provenance must still be confirmed before thesis freeze.

Source documentation:
- Kaggle dataset page: https://www.kaggle.com/datasets/andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews
- Rotten Tomatoes discussion of Tomatometer scores changing over time: https://editorial.rottentomatoes.com/article/tomatometer-scores/

Accordingly, the empirical theatrical-release window is:

`1970-01-01 <= release_date_theaters <= 2023-04-12`

The stored Rotten Tomatoes scores are interpreted as **point-in-time snapshot measurements observed in April 2023**. They are not assumed to reproduce the critic or audience scores that existed at the film's original theatrical release. This distinction is especially important for older films because Rotten Tomatoes can add newly published, archival, or rediscovered reviews over time, changing the Tomatometer. Audience ratings are likewise observed at the dataset snapshot rather than reconstructed historically.

For each candidate film, Phase 0 therefore retains:

- `score_snapshot_date = 2023-04-12`;
- `snapshot_lag_days`;
- `snapshot_lag_years`.

These are measurement/provenance fields and must not be treated as ordinary pre-release predictors.

### Staleness / temporal generalization

The April 2023 snapshot predates the August 27, 2026 thesis reference date by **1,233 days (approximately 3.38 years)**. Unless a newer approved dataset is incorporated, the thesis must:

- describe the empirical release window as **1970 through April 12, 2023**;
- avoid language implying coverage through 2026 or the present;
- distinguish snapshot reception from release-time reception;
- acknowledge that relationships estimated through April 2023 may not remain unchanged for 2023-2026 releases.

## Score-availability / selection analysis
Before modeling reception outcomes, compare date-eligible films with both RT scores against date-eligible films missing one or both scores.

Report:
- overall score-availability rate;
- availability by release year/decade;
- runtime differences with standardized mean differences;
- metadata-completeness differences;
- score availability by major genre and original-language categories;
- within-decade completeness comparisons.

These diagnostics establish whether the complete-outcome cohort is selective on observed characteristics. They do not by themselves establish Missing-at-Random or Missing-not-at-Random status, and they do not identify causal selection mechanisms.

Repeat this audit after U.S. and feature-film scope restrictions are applied.


## Missingness by era and RT policy release-era proxies

Phase 0 reports metadata missingness by release decade for both the date-eligible theatrical population and the final scored candidate cohort. The purpose is to identify temporal drift in source coverage before modeling. Fields whose missingness changes substantially across decades may act as implicit proxies for release era; missing-value handling must therefore be learned inside training folds and evaluated under temporal validation.

Two documented Rotten Tomatoes policy dates are retained as **release-date sensitivity breakpoints**:

- **2018-08-28:** Rotten Tomatoes announced refreshed Tomatometer critic criteria that broadened the types of critics and platforms eligible for approval. Phase 0 uses the announcement date as an operational release-date breakpoint; it is not asserted as a film-level score-provenance timestamp.
- **2019-05-23:** Rotten Tomatoes launched Verified Audience Ratings for new theatrical movies and made the verified score the primary Audience Score shown for those applicable titles. The February 25, 2019 audience-system update is not modeled as a separate score regime because it primarily changed pre-release Want-to-See/comments while retaining the released-title Audience Score definition.

The derived fields `rt_critic_criteria_release_era`, `rt_audience_verification_release_era`, and `rt_joint_policy_release_era` are explicitly **release-date proxies only**. They do not establish the provenance of the stored April 2023 score for an individual film. In particular, an older film's April 2023 Tomatometer can contain reviews added after the film's original release, and the source movie table does not identify whether each stored audience score represents a verified-only or all-ratings view. These variables are therefore suitable for descriptive stratification and sensitivity analysis, not causal attribution to Rotten Tomatoes policy changes.

Official Rotten Tomatoes policy references:
- https://editorial.rottentomatoes.com/article/updated-tomatometer-critics-criteria/
- https://editorial.rottentomatoes.com/article/introducing-verified-audience-score/

## Descriptive analysis
- score distributions by decade and genre;
- gap distribution;
- gap-direction prevalence by era;
- polarity/polarization prevalence by era;
- cross-tabulation of gap direction vs polarity;
- missingness;
- group comparisons with effect sizes and uncertainty.

## Baseline models
1. majority-class baseline;
2. multinomial logistic regression;
3. decision tree;
4. random forest or gradient boosting if sample size supports it.

Gap-direction and polarization should be modeled as distinct outcomes rather than collapsed into one ambiguous target.

## Validation
Prefer release-date splits or rolling expanding-window validation. Do not rely solely on random splitting because tastes, production practices, and platform behavior change over time.

## Metrics
Primary for multiclass targets: macro F1.

Secondary:
- balanced accuracy;
- per-class precision/recall/F1;
- confusion matrix;
- multiclass log loss;
- calibration / Brier-style probability diagnostics.

For binary `is_polarized`, additionally report ROC-AUC and precision-recall metrics where appropriate, while retaining calibration diagnostics.

## Statistical language
Use "associated with" unless a design supports causal inference. The observational dataset alone does not justify claims that changing a film feature will cause reception to converge.

## Critic-score support and measurement reliability

The 2023 massive Rotten Tomatoes source includes a paired critic-review archive. Phase 0 deduplicates this archive by `reviewId` and constructs film-level **archived critic-review support** counts. These counts are treated as measurement diagnostics, not pre-release predictors and not automatic cohort exclusions.

For each film the project records the number of distinct archived critic reviews, Fresh/Rotten counts, Top Critic counts, distinct critics/publications, and the first/last archived review dates. The archived Fresh share is compared with the movie-table Tomatometer to assess source reconciliation. Because the critic-review scrape may not perfectly reproduce the movie-table score snapshot, the stored `critic_score` remains the thesis target; the archive-derived share does not replace it.

Primary analyses are not weighted by critic-review count. Weighting would change the estimand toward heavily reviewed films. Instead, results will be repeated at configurable minimum archived critic-review counts (5, 10, 20, and 40) as sensitivity analyses. A Wilson interval around the archived Fresh proportion is reported only as a finite-count support diagnostic; it is not interpreted as a probability interval for a population-level 'true' critic opinion.

The 2023 massive source does not provide an audience-rating count. Therefore Phase 0 does **not** claim symmetric measurement reliability for critic and audience scores. If a separate audience-count source is incorporated later, its snapshot date and compatibility with the April 2023 score snapshot must be documented before use.
