# Phase 0B v0.8.2 — Audit Corrections, Genre Repair & Identity Override

## Purpose

v0.8.2 is a narrowly scoped correction release following review of the v0.8 diagnostics. It does not reopen broad automatic IMDb matching and does not turn pending films into final exclusions.

It addresses two findings from the v0.8 audit:

1. the primary-genre diagnostic was empty because `genres_raw` was not carried by the v0.7 scope artifact; and
2. the duplicate-working-IMDb-ID audit exposed a demonstrably incorrect historical automatic identity for RT `reset_2017`.

## Historical provenance is preserved

The frozen v0.7 field `phase0b_v07_working_imdb_id` is never overwritten. Corrections are stored in `config/phase0b_identity_overrides_v082.csv`, which requires:

- the RT `film_id`;
- the exact prior IMDb ID expected in v0.7;
- the corrected IMDb ID;
- a written correction reason;
- two evidence URLs;
- reviewer/date/version fields.

v0.8.2 creates a separate `phase0b_v082_effective_imdb_id`. Only rows named in the correction ledger may differ from v0.7. The pipeline fails if the ledger's `prior_working_imdb_id` does not equal the frozen v0.7 value.

The initial correction is:

- RT `reset_2017`: historical v0.7 ID `tt5342650` → effective corrected ID `tt5419742`.

This correction arose from the duplicate-ID audit: `reset_2017` is the Thierry Demaizière/Alban Teurlai French documentary, while the other RT row sharing `tt5342650` is a different Chinese film. The correction ledger contains the documentary's IMDb and Rotten Tomatoes evidence URLs.

## Corrected-ID evidence

The corrected IMDb ID is looked up in the already-downloaded IMDb `title.basics.tsv.gz`. TMDB U.S.-release evidence is retrieved only for corrected IDs into a dedicated v0.8.2 cache; the v0.7 raw cache and v0.7 evidence CSV are not rewritten.

For an overridden row, v0.8.2 reapplies the exact existing provisional rules:

- IMDb title type must be `movie`;
- runtime must exceed 40 minutes, using the same RT fallback only when IMDb runtime is missing;
- TMDB must document a U.S. type 2 (limited theatrical) or type 3 (theatrical) release for provisional in-scope status.

All non-overridden rows must retain their v0.7 scope decision exactly.

## Genre repair

`genres_raw` is attached from the canonical Phase 0 cohort by a strict one-to-one `film_id` join. It is non-target metadata and does not participate in scope classification. The first comma-separated Rotten Tomatoes genre remains the primary-genre diagnostic convention.

## Target leakage safeguards

Critic and audience scores are attached only after the effective v0.8.2 scope has been constructed. They are used solely for the same post-hoc selection diagnostics introduced in v0.8.

Therefore:

- targets used for identity correction: **no**;
- targets used to define provisional scope: **no**;
- targets used after scope for descriptive selection diagnostics: **yes**.

## Run order

```powershell
python -m pytest -q
python scripts/fetch_phase0b_v082_override_tmdb_evidence.py
python scripts/build_phase0b_scope_audit_v082.py
python scripts/verify_phase0b_v082_outputs.py
```

The TMDB step normally retrieves only the corrected IMDb IDs listed in the override ledger, currently one ID.

## Phase 1A handoff

The target-blind provisional Phase 1A input is:

`data/processed/phase0b_provisional_in_scope_v082.parquet`

The full effective scope remains provisional. The unfinished v0.6 manual-review cases can still be adjudicated later and incorporated through a future rerun/version without erasing this audit history.
