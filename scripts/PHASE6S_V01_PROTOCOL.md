# Phase 6S v0.1: Design Freeze and Preflight Protocol

**Date:** 2026-10-22  
**Type:** post-outcome descriptive/measurement extension; **not** a new version of Model V1/V2.  
**Status:** Design frozen for preflight; full review-level scoring remains gated.

## Provenance

Based on the user's `audit.json`, the 2023-04-12 Rotten Tomatoes review CSV has 1,444,963 source records, 1,432,569 review-ID-deduplicated records, and 1,363,875 nonempty excerpts. SHA-256 matches `fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f`. The master contains 13,180 unique `film_id` records; review `id` is the correct key. Of those films, 13,079 have at least one nonempty review excerpt, 12,647 have >=5, and 11,196 have >=3 Top Critic excerpts. The count of **reviews** belonging specifically to the canonical population is not yet established; v0.1 computes it.

## Objective

Determine whether independently scored critic-review prose adds *descriptive* information beyond the numeric critic score and previous Phase 6A language-feature associations. Required independent algorithms: **TextBlob** default PatternAnalyzer and **VADER** `SentimentIntensityAnalyzer`. Retain continuous measures and separate models throughout; do not average TextBlob and VADER into a single unvalidated index.

## Exclusion and integrity constraints

The unit for scoring is a unique, nonempty `reviewText` after review-ID deduplication. Unique film ID determines master membership; no fuzzy match, title join, or TMDB/IMDb bridge is permitted. The existing corpus and original Phase 6A/6A-R artifacts are frozen. `reviewState` and `scoreSentiment` are benchmark/reference labels only and must never feed the sentiment algorithms. This is post-release criticism; no pre-release explanatory or forecasting claims may be made.

Minimal cleaning is *only* HTML-entity decoding plus whitespace normalization, with original case and punctuation retained. No ngram-oriented cleaning from Phase 6A-R may be reused for VADER unless proven semantically safe. Reviews may be excerpts, not complete reviews. Language identification is a future diagnostic and should not silently exclude records during preflight.

## Five prespecified research questions

1. **S1, reference alignment:** how well do scores align with Fresh/Rotten verdicts? Report continuous-score distributions plus classification performance, accounting for neutral outputs and imperfect label construct alignment.
2. **S2, method disagreement:** quantify directional and categorical disagreement of TextBlob vs. VADER by excerpt length, genre, and release era.
3. **S3, critical dispersion:** compare within-film standard deviation and interquartile range of critical sentiment with audience–critic reception differences, standardized for review support.
4. **S4, conditional audience reception:** compare audience-score distributions conditional on critic score, era, genre and review support. Explicitly avoid naïve correlation of sentiment with `audience_score - critic_score` that can mechanically couple explanatory and outcome components.
5. **S5, Top Critic sensitivity:** compare Top Critic vs. other critic textual sentiment and TextBlob subjectivity **within films**.

## Validation and inference contracts

Continuous scores are primary. For TextBlob, use polarity negatives below -0.05, neutrals in [-0.05, 0.05], and positives above 0.05; perform sensitivity at boundaries 0 and ±0.10. VADER uses the published -0.05/+0.05 boundaries and sensitivity at ±0.50. TextBlob subjectivity is not the truth of the review: it is a lexicon-based indicator of subjective language. Neutral polarity can represent no lexicon signal rather than a genuinely neutral verdict.

Before S1–S5 inference, document missingness, label equivalence, errors by excerpt length and polarity, and a future stratified 400-review blinded annotation design (80 double-coded), per the machine-readable design freeze. Film release year, not review creation year, defines temporal discovery/replication. Use film-level clustered uncertainty and prespecified within-family Benjamini–Hochberg adjustments. No new estimate from Phase 6S may rewrite previously frozen predictive decisions or final-test metrics.

## Preflight acceptance criteria

All 17 programmatic checks must pass: raw source hash, counts, deduplication integrity, canonical unique master and review-coverage counts, review label concordance, unchanged source-code inventory, and both libraries' synthetic fixtures. Preflight exit `0` emits `GO_FOR_V02_DUAL_SCORING`. Failed gates emit `HOLD_FIX_PREFLIGHT_BLOCKERS`; investigate without weakening thresholds merely to obtain a pass.

**Preflight does not actually sentiment-score the real data.** Full execution is Phase 6S v0.2, after review of the Phase 6A shared function bodies and captured package versions.
