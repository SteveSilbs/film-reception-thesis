# Phase 0B v0.5 — Cast-Assisted Disambiguation & Manual-Review Triage

## Purpose

v0.5 freezes every IMDb ID accepted through v0.4 and focuses only on the unresolved pool.
Its principal deliverable is a prioritized human-review queue with IMDb principal-cast
context attached to candidate titles.

## Critical source limitation

The pinned 16-column Rotten Tomatoes movie source does **not** contain cast. Consequently,
IMDb `title.principals` cannot be compared against a Rotten Tomatoes cast field and is not
used as automatic cross-source match evidence. Principal cast names are reviewer context
only.

## Automatic identity changes permitted in v0.5

Only previously unmatched titles recovered through an exact RT writer-name -> IMDb
`nconst` -> `title.crew` path can become newly accepted, and only under a strict identity
rule requiring:

- unambiguous exact writer-person mapping;
- very high title similarity;
- same release year;
- close runtime agreement;
- no severe runtime conflict;
- sufficient candidate score and, for multiple candidates, sufficient separation;
- no pre-existing Phase 0 identity-conflict flag.

Writer recovery alone is never enough.

## Manual-review outputs

`phase0b_imdb_manual_review_triage_v05.csv` contains one row per unresolved film, ordered
by review priority, with blank human-decision columns.

`phase0b_imdb_manual_review_candidates_v05.csv` contains up to the top three candidate
IMDb titles per unresolved film, including director/writer evidence, title/year/runtime
agreement, genres, and principal cast names.

## Target blindness

Critic score, audience score, gap direction, polarity, and all reception labels remain
prohibited from identity-resolution inputs.
