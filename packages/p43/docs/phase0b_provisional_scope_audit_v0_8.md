# Phase 0B v0.8 — Provisional Scope Audit & Selection Diagnostics

## Purpose

v0.8 audits the provisional U.S.-theatrical feature scope created in v0.7. It does **not** perform additional entity resolution, TMDB retrieval, inclusion, exclusion, or reclassification.

The current v0.7 run contains 16,492 Phase 0 seed films, of which 13,181 are provisionally in scope and 3,311 remain pending/review/not-yet-documented. These values remain provisional because incomplete v0.6 identity adjudication and incomplete external release documentation may be updated later.

## Immutable scope rule

`phase0b_v07_provisional_in_scope` and `phase0b_v07_provisional_scope_status` are imported from v0.7. v0.8 checks that the two agree and refuses to silently repair a disagreement. The audit then copies the v0.7 decision exactly.

No v0.8 calculation is allowed to turn a film from in-scope to pending, or vice versa.

## Diagnostics

v0.8 reports provisional-scope rates by:

- release decade;
- original language;
- primary Rotten Tomatoes genre;
- provisional identity state and identity source;
- feature-evidence status;
- TMDB release-evidence status;
- documented TMDB type-2/type-3 theatrical pattern.

It also reports repeated working IMDb IDs so potential RT duplicate/rerelease records remain visible rather than being silently deduplicated.

## Outcome/target diagnostics

Critic score, audience score, score gap, and 60%-boundary polarization are summarized **after** the v0.7 scope has already been fixed. These statistics diagnose possible selection effects. They are not evidence for whether a film belongs in the population and are never fed into the scope rule.

Thus:

- target scores used to define scope: **no**;
- target scores used post hoc to diagnose selection: **yes**;
- interpretation: descriptive association only, not causal and not an inclusion criterion.

## Main outputs

- `data/processed/phase0b_provisional_scope_audit_v08.parquet`
- `data/processed/phase0b_provisional_scope_audit_v08.csv.gz`
- `reports/phase0b/phase0b_v08_scope_status_counts.csv`
- `reports/phase0b/phase0b_v08_scope_by_decade.csv`
- `reports/phase0b/phase0b_v08_scope_by_language.csv`
- `reports/phase0b/phase0b_v08_scope_by_primary_genre.csv`
- `reports/phase0b/phase0b_v08_scope_by_identity_state.csv`
- `reports/phase0b/phase0b_v08_scope_by_identity_source.csv`
- `reports/phase0b/phase0b_v08_scope_by_feature_status.csv`
- `reports/phase0b/phase0b_v08_scope_by_tmdb_release_status.csv`
- `reports/phase0b/phase0b_v08_scope_by_tmdb_theatrical_type.csv`
- `reports/phase0b/phase0b_v08_duplicate_working_imdb_ids.csv`
- `reports/phase0b/phase0b_v08_target_summary_by_scope_group.csv`
- `reports/phase0b/phase0b_v08_target_selection_diagnostics.csv`
- `reports/phase0b/phase0b_v08_scope_audit_summary.json`
- `reports/phase0b/phase0b_v08_output_hashes.json`

## Interpretation

A lower provisional-scope rate for a particular decade, language, or genre does not by itself imply that those films are genuinely outside the intended thesis population. It may reflect IMDb linkage difficulty, historical metadata completeness, TMDB release documentation, rerelease behavior, or other external-data coverage mechanisms.

The v0.8 audit is therefore a checkpoint before using the 13,181-film provisional subset for Phase 1A metadata enrichment.
