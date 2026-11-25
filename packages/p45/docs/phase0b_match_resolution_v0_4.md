# Phase 0B v0.4 — Crew-Assisted IMDb Disambiguation & Residual Recovery

## Purpose

v0.4 operates **only on films still unresolved after v0.3**. Every IMDb ID already accepted through v0.3 is frozen by an executable invariant.

Two mechanisms are deliberately separated:

1. **Crew-assisted disambiguation** — existing v0.3 candidates are enriched with IMDb `title.crew` director/writer IDs and exact RT-name-to-IMDb-name mappings from `name.basics`.
2. **Residual recovery** — films with no v0.3 candidate may retrieve new title IDs through an exact RT director-name → IMDb `nconst` → `title.crew` link. This link creates a candidate only; it never proves identity by itself.

## Leakage control

Record linkage is target blind. `critic_score`, `audience_score`, score-gap fields, polarity fields, reception labels, and `target_*` columns are prohibited from the resolver inputs.

Crew evidence is used only to establish external title identity in Phase 0B. It is not automatically licensed as a later predictive feature merely because it was used for linkage.

## Automatic acceptance

New v0.4 automatic matches require, at minimum:

- exact director support through IMDb person IDs;
- an **unambiguous** exact director-name mapping;
- release-year difference no greater than one year;
- no severe runtime conflict;
- strong title similarity;
- acceptable runtime agreement (or unusually strong title + writer support when runtime is missing);
- sufficiently high identity score; and
- adequate top-vs-second candidate separation for multi-candidate films.

A pre-existing Phase 0 identity-conflict flag blocks automatic acceptance.

## Snapshot semantics

IMDb public non-commercial datasets are dynamic daily snapshots. `title.crew.tsv.gz` and `name.basics.tsv.gz` are retained locally and SHA-256 hashed. Their hashes are recorded together with the already retained `title.basics` and `title.akas` snapshot hashes.

## Expected sequence

```text
python -m pytest -q
python scripts/download_phase0b_imdb_crew_names.py
python scripts/build_phase0b_imdb_crew_residual_candidates.py
python scripts/resolve_phase0b_imdb_crew_residual.py
```

The v0.4 resolver writes a one-row-per-Phase-0-film resolution table, ranked candidates, accepted-ID table, manual-review queue, unmatched residual queue, count table, and JSON audit summary with input/output hashes.
