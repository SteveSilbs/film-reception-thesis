# Phase 6S v0.2: Dual Scoring Protocol and Implementation Contract

This stage executes the v0.1 design freeze after successful preflight. Its end product is **two separate sentiment score families** and canonical film aggregates, not inferential results.

## Provenance, population and eligibility

- Entire raw archive: 1,444,963 rows, pinned original SHA-256.
- Distinct review rows after deduplication: 1,432,569, including 12,394 duplicate review ID rows removed.
- Canonical matched review rows (including no-text): 987,132.
- Canonical no-text rows: 37,457.
- **Score-eligible canonical review rows: 949,675**, including **290,878 Top Critic reviews**.
- Canonical master: 13,180 films, 13,079 with text, 12,647 with ≥5 text reviews, 11,196 with ≥3 Top Critic text reviews.
- Film matching on source `id` to master `film_id`, exact string. Never use a title join or metadata-derived film ID.
- `scoreSentiment` and `reviewState` are the same binary label encoding (zero disagreements across all 1,432,569 distinct reviews), not independent gold labels.

## Scoring and interpretation

TextBlob 0.20.1's default PatternAnalyzer returns `polarity` and `subjectivity`. VADER 3.3.2's SentimentIntensityAnalyzer returns `compound`, `pos`, `neu`, and `neg`. Use the same source text after single-pass HTML-entity decoding and whitespace normalization; preserve negation, punctuation, capitalization and word order. No text fitting, lexicon modifications, train/test optimization or label-based preprocessing.

TextBlob categories: negative < −0.05; neutral [−0.05, 0.05]; positive > 0.05. VADER: negative ≤ −0.05; neutral (−0.05, 0.05); positive ≥ 0.05. Continuous values are the primary data. Six-decimal score serialization precedes category assignment to guarantee persisted-score/class consistency; this affects only values extremely close to a boundary. VADER components normally sum to 1; empty-lexicon neutral outputs with all components zero and zero compound are accepted and audited separately.

## Aggregation

The film table retains **all 13,180 canonical IDs**. For every film with review text, report both mean and median TextBlob polarity and VADER compound; sample SD when n≥2; IQR using linear interpolation of quartiles; mean TextBlob subjectivity; categorical shares; model disagreement; Fresh share; and Top Critic/other-critic means. A missing mean is not synonymous with a zero/neutral sentiment. The primary inferential film population remains ≥5 texts; Top Critic sensitivity remains ≥3 Top Critic texts. Full post-outcome analyses should be executed in separately versioned Phase 6S v0.3/v0.4 artifacts.

## Immutable prior work and release protocol

- Do not modify v0.1 design JSON, v0.1 reports, Phase 6A/6A-R modules/tests, original CSV, canonical Parquet, or any frozen predictive-model result.
- Block if package versions change, source hashes differ, any duplicate review IDs conflict, or review/model score count targets fail.
- Write to new-only v0.2 locations, then verify output hashes, row counts and mean/support reconciliation with an **independent** read-only verifier.
- Report only aggregates and code/data hashes, no raw review quotes. Review-level score Parquet is a pseudonymized local analytic input and must not be treated as a public release without checking licensing/privacy restrictions.
- There is no causal or pre-release model claim.

## Dependencies on later phases

Phase 6S v0.3: blinded human annotation sampled under the frozen plan, label-alignment diagnostics, model agreement by length and source; handle neutral lexical outputs transparently. Phase 6S v0.4: S1–S5 predeclared film-level descriptive inference, confidence intervals, release-year temporal replication, review-support sensitivity, clustered uncertainty and multiple-testing control. These steps do not retroactively revise v0.2 lexical scores or any older prediction model.
