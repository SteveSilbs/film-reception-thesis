# Phase 0B v0.3 — IMDb second-pass identity resolution

## Purpose

Phase 0B v0.3 improves external-ID recall for the films that remained unresolved after
v0.2. It does not revisit the already accepted v0.2 links and does not make final U.S.
theatrical-market inclusion decisions.

## Frozen v0.2 identity links

All non-null `accepted_imdb_id` values produced by v0.2 are frozen. v0.3 candidate
generation is restricted to the previously unresolved pool, and the resolver contains
an invariant that raises an error if a frozen v0.2 ID changes.

## New evidence

v0.3 adds the official IMDb Non-Commercial `title.akas.tsv.gz` dataset. IMDb documents
this file as providing localized/alternate titles with region, language, type,
attributes, and original-title status. The raw daily snapshot is retained locally and
hashed.

Candidate recall is expanded in two ways:

1. Exact normalized RT-title matches against IMDb alternate titles.
2. Article-stripped title matching and a ±2-year direct-title search against
   `title.basics`.

The broader evidence is intentionally asymmetric with acceptance rules. A candidate may
be generated at ±2 years or through article stripping, but those conditions alone can
never produce an automatic match.

## Identity scoring

v0.3 uses an interpretable rule score rather than a calibrated probability. Evidence
includes direct primary/original-title equality, exact AKA equality, U.S.-region AKA
support, IMDb-display AKA support, release-year proximity, and runtime proximity.
Severe runtime disagreement is penalized.

## Auto-acceptance safeguards

A new v0.3 auto-match must have an exact normalized AKA title match. For singleton
candidates, exact-year candidates may tolerate up to 10 runtime minutes (or missing
runtime), while one-year-offset candidates require runtime within 5 minutes. Two-year
offsets are never auto-accepted.

For multi-candidate cases, the top candidate must have exact AKA evidence, exact year,
runtime within 5 minutes, a high identity score, and a sufficiently large top-vs-second
score margin. It must also have either U.S.-region AKA evidence or a direct
primary/original title match.

Any pre-existing Phase 0 identity-conflict flag overrides automatic acceptance.

## Target blindness

Critic score, audience score, score gap, polarization, and reception-class fields are
prohibited resolver inputs. The second pass uses no reception outcomes.

## Important scope distinction

An IMDb AKA with `region=US` means that IMDb associates that alternate title with the
United States. It is useful identity evidence, but it is **not evidence that the film
received a U.S. theatrical release**. U.S. theatrical scope remains a later Phase 0B
step based on country-specific release evidence.

## Outputs

Primary intermediates:

- `data/interim/phase0b_imdb_aka_evidence_rows.csv.gz`
- `data/interim/phase0b_imdb_aka_evidence.csv.gz`
- `data/interim/phase0b_imdb_second_pass_candidates.csv.gz`
- `data/interim/phase0b_imdb_second_pass_ranked_candidates.csv.gz`
- `data/interim/phase0b_imdb_match_resolution_v03.csv.gz`
- `data/interim/phase0b_imdb_accepted_matches_v03.csv.gz`

Audit reports:

- `reports/phase0b/imdb_title_akas_source_manifest.json`
- `reports/phase0b/phase0b_imdb_second_pass_candidate_summary.json`
- `reports/phase0b/phase0b_imdb_second_pass_resolution_summary.json`
- `reports/phase0b/phase0b_imdb_second_pass_resolution_counts.csv`
- `reports/phase0b/phase0b_imdb_manual_review_after_second_pass.csv`
- `reports/phase0b/phase0b_imdb_unmatched_after_second_pass.csv`
