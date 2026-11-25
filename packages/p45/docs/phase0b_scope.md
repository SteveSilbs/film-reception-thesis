# Phase 0B — U.S. Theatrical Feature Scope & External ID Resolution

## Purpose

Phase 0B narrows the locked Phase 0 candidate corpus to the thesis population without changing any Rotten Tomatoes target values.

The Phase 0 candidate cohort contains 16,492 unique Rotten Tomatoes film IDs with both target scores and theatrical dates from 1970-01-01 through the April 2023 source snapshot boundary.

## Operational scope

**Market scope:** a title must have at least one documented U.S. theatrical release. This defines the U.S. theatrical marketplace; it is not the same as requiring U.S. production nationality. Production country will be retained separately during enrichment.

**Feature length:** use a runtime strictly greater than 40 minutes as the operational length boundary. The Rotten Tomatoes runtime is only a preliminary screening field; final decisions should use external title-type/runtime evidence and manual review when evidence conflicts or is missing.

**Stable identity:** IMDb `tconst` is the primary external title identifier. Matching must not use Rotten Tomatoes critic score, audience score, score gap, or reception class.

## External evidence plan

1. IMDb Non-Commercial Datasets for stable title IDs, title type, titles/alternate titles, year, runtime, and director linkage.
2. TMDB API for country-specific U.S. release evidence. Release type 2 means limited theatrical and type 3 means theatrical.
3. All dynamic external data must be treated as a dated snapshot. Retain raw downloads/API JSON locally, record retrieval time, and hash raw files. Do not commit API credentials.

## Decision states

Phase 0B should preserve explicit states rather than silently forcing uncertain records into or out of scope:

- `included`
- `excluded_not_feature_length`
- `excluded_not_movie_title_type`
- `excluded_no_us_theatrical_release`
- `ambiguous_external_match`
- `conflicting_external_evidence`
- `manual_review`
- `unmatched`

No final exclusions are made by the Phase 0B preflight script. Its runtime flags are diagnostics only.

## Matching stages

Phase 0B record linkage is intentionally staged.

**Stage 1 — IMDb `title.basics`:** generate target-blind candidates using normalized RT title, IMDb primary/original title, `titleType=movie`, release year within ±1, and runtime agreement when available. This stage generates candidates only; it does not auto-accept matches.

**Stage 2 — unresolved/ambiguous records:** use IMDb alternate titles plus director evidence to disambiguate. Any remaining uncertain record is exported for manual review.

**Stage 3 — U.S. theatrical evidence:** after a stable movie ID is resolved, query/capture TMDB country-specific release dates and require at least one U.S. release of type 2 (limited theatrical) or type 3 (theatrical) for market-scope inclusion.
