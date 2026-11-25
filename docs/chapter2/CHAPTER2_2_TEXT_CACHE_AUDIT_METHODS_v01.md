# Chapter 2.2 — Candidate text-source audit v0.1 (not a corpus freeze)

## Scope
Source: `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`, containing 13,180 canonical US-theatrical film identifiers. Outcomes: `critic_score`, `audience_score`, `audience_score - critic_score`, and the absolute value of this difference. The two gaps are derived variables; the latter two need not exist as stored master columns.

The reported 18,732 JSON-like files and 12,489 occurrences of description keys are **file counts**, not verified eligible-film counts. A file may refer to an excluded film, have `Plot: N/A`, have a mismatched ID, contain short text, duplicate another file, or contain a different payload altogether.

## Audit algorithm
1. Load only the master film identifiers, external IMDb/TMDb identities, and the two parent scores. Assert `film_id` uniqueness, expected 13,180-film count, and score coverage.
2. Create unambiguous maps from IMDb and both TMDb ID columns to canonical `film_id`. Do not use title-only identity matching.
3. Inspect `.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, `.ndjson`, and `.ndjson.gz` under `data/raw`, `data/processed`, and `data/interim`; parse up to the configured decompressed-byte limit per file. Recognize only top-level OMDb `Plot` and TMDb movie `overview` records. Do not treat nested results as independent canonical films.
4. OMDb matches require payload `imdbID` equal to a canonical value and no conflict with an IMDb-stem filename. Filename-only matches are recorded but not counted as verified. TMDb matches require a canonical top-level movie `id`, movie-title marker, and `overview`. TMDb IDs mapping ambiguously to multiple canonical films cannot be used.
5. Flag missing and placeholder text, word counts below the audit threshold (default 10), multiple distinct cached descriptions from the same provider, and possible review/score vocabulary. Report provider, union, overlap, and split-level coverage. All output tables exclude the raw descriptions.
6. Do **not** create a corpus or vectorize any text at this stage. Record the exact master and split file hashes.

## Audit gate interpretation
- `AUDIT_COMPLETE_PROVENANCE_NOT_ESTABLISHED`: the script completed its available cache inventory. It does **not** establish training readiness or pre-release availability.
- Structural problems (missing master, duplicated film IDs, missing score fields, incompatible split selection) are either fatal or explicitly flagged in the report.
- A film without a usable synopsis remains a row in the 13,180-film population with a missing-text status. It should not be silently discarded from reporting.
- Excerpt/description availability and usable length may vary by release year; quantify that before fitting.

## Scientific limitations
- **Prediction timing**: contemporary OMDb/TMDb descriptions have unknown historical editing histories. Even if these describe plot information rather than reception, a later revision may not have been knowable at release time. Cache retrieval time is not an original publication timestamp.
- **Selection**: `>=10` words is an initial diagnostic cutoff only; freeze any final threshold in a separate corpus protocol based on missingness/length distributions and planned sensitivity analyses.
- **Leakage**: simple keyword flags cannot guarantee that the text lacks retrospective plot developments, reception discussion, or later knowledge. A content and provenance audit is still needed.
- **Rights**: respect source terms for redistribution; report only identifiers, scores/counts, and hashes in shared artifacts until usage rights are reviewed.
- **Statistical design**: keep the frozen Phase 1C membership and train-only TF-IDF fitting. The four target variables are not statistically independent because both gap outcomes are deterministic functions of the critic and audience scores.

## Before model building
After examining the audit report, select a deterministic source policy (e.g., one preferred provider with audited fallback), fix the source text fingerprint for each film, document availability/eligibility by split, then freeze TF-IDF candidate n-grams, vocabulary and regularization search, model baselines, and evaluation procedure. Perform vocabulary and IDF fitting on training folds only; do not fit on the full 13,180 films before cross-validation. Maintain prospective and retrospective research labels separately.
