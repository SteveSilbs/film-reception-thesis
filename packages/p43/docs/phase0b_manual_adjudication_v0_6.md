# Phase 0B v0.6 — Structured Manual Adjudication & Identity Freeze

## Purpose

Phase 0B v0.6 ends the broad automated IMDb-matching sequence and turns the residual identity
problem into a version-controlled human adjudication process. It does **not** determine U.S.
theatrical eligibility and it does **not** exclude films from the thesis population.

The v0.5 checkpoint entering this stage contains 16,492 Rotten Tomatoes rows:

- 14,903 rows with an automatically accepted IMDb ID;
- 1,512 candidate-bearing manual-review rows; and
- 77 rows still unmatched.

Therefore 1,589 rows require explicit v0.6 adjudication.

## Frozen automated identities

Every non-null `accepted_imdb_id` entering v0.6 is frozen. Manual decisions are permitted only
for rows that were unresolved at the v0.5 checkpoint. The v0.6 freeze creates a new canonical
field, `final_imdb_id`, rather than overwriting automated provenance.

## Target blindness

The adjudication worksheet intentionally excludes critic score, audience score, score gap,
polarization, reception class, and other outcome fields. The record-linkage target-leakage
assertion remains active for preparation, validation, and freezing.

## Manual decision vocabulary

Only three terminal values are permitted in `manual_decision`:

### `accept_candidate`

Use when one of the displayed/known v0.5 IMDb candidates is the correct identity.

Required:

- `manual_imdb_id` containing a known candidate IMDb ID;
- `manual_reviewer`;
- `manual_review_date` in `YYYY-MM-DD` format;
- `manual_confidence` of `high`, `medium`, or `low`.

### `accept_external`

Use when independent research identifies a correct IMDb title that was not in the v0.5
candidate set.

Required:

- a valid `manual_imdb_id` (`tt...`);
- `manual_reviewer`;
- `manual_review_date`;
- `manual_confidence`;
- `manual_evidence_url_1`; and
- `manual_notes` explaining the evidence.

### `unresolved`

Use when no defensible IMDb identity can be established after review. This is an identity state,
**not a thesis-population exclusion**.

Required:

- blank `manual_imdb_id`;
- `manual_reviewer`;
- `manual_review_date`;
- `manual_confidence`; and
- `manual_notes` describing what was checked / why the identity remains unresolved.

## Worksheet integrity

The worksheet includes a SHA-256 digest of stable, non-editable row context. The validator
reconstructs the authoritative worksheet from the v0.5 resolution and candidate files and fails
if title/ID/candidate context has been changed accidentally. Reviewers should edit only columns
whose names start with `manual_`.

The preparation script refuses to overwrite an existing worksheet unless `--force` is supplied.
Do not use `--force` after manual review has started.

## Suggested workflow

1. Run `python scripts/prepare_phase0b_manual_adjudication_v06.py` once.
2. Open `reports/phase0b/phase0b_imdb_manual_adjudication_v06.csv`.
3. Work through rows in `phase0b_v06_review_sequence` order or by `phase0b_v06_review_batch`.
4. For known candidates, use the displayed IMDb URLs and identity evidence.
5. Enter only the `manual_*` columns.
6. Save as CSV (UTF-8).
7. Periodically run `python scripts/validate_phase0b_manual_adjudication_v06.py`.
8. Commit/push reviewed batches to Git so decisions are historically auditable.
9. When validation reports zero pending rows, run `python scripts/freeze_phase0b_identity_v06.py`.

## Freeze outputs

The strict freeze creates:

- `data/processed/phase0b_identity_freeze_v06.parquet` — canonical typed identity ledger;
- `data/processed/phase0b_identity_freeze_v06.csv.gz` — deterministic interchange mirror;
- `reports/phase0b/phase0b_identity_freeze_manifest_v06.json` — provenance and hashes;
- `reports/phase0b/phase0b_identity_freeze_counts_v06.csv` — final identity-state counts; and
- `reports/phase0b/phase0b_identity_duplicate_imdb_ids_v06.csv` — multiple RT rows mapped to the same IMDb identity.

Duplicate IMDb identities are preserved and reported, not silently deleted. They are evidence for
the later duplicate/rerelease and final population-scope stage.

## Downstream rule

After the v0.6 freeze, `final_imdb_id` is immutable for downstream scope/enrichment code. Any
future identity correction must be made in an explicit new identity-freeze version with a new
manifest rather than by silently editing the v0.6 artifact.
