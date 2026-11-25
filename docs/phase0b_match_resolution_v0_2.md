# Phase 0B Match Resolution v0.2

## Purpose

Rank the IMDb `title.basics` candidates generated in Phase 0B v0.1, assign transparent confidence tiers, and isolate records requiring human review **without using Rotten Tomatoes critic/audience outcomes**.

This stage resolves identity only. It does not yet decide final U.S.-theatrical eligibility.

## Target-blind rule

The resolver rejects data frames containing outcome/target fields such as `critic_score`, `audience_score`, `score_gap`, polarization fields, or gap-class fields. The matching evidence is limited to title, year, runtime, candidate multiplicity, and pre-existing Phase 0 identity-review flags.

## v0.2 identity score

The score is an interpretable ranking device, not a calibrated probability:

- exact normalized title match to either IMDb primary or original title: +45
- both IMDb primary and original title match: additional +5
- exact year: +25
- one-year offset: +12
- runtime difference <=2 minutes: +20
- runtime difference 3-5 minutes: +15
- runtime difference 6-10 minutes: +8
- runtime difference >20 minutes: -20
- missing runtime: neutral

Candidate ties are broken deterministically by score, year difference, runtime difference, and IMDb ID.

## Resolution statuses

### `high_confidence_auto_match`
Only these rows receive `accepted_imdb_id`.

A singleton candidate can auto-match when it has exact normalized title evidence and either:

- exact year, score >=70, and runtime is missing or within 10 minutes; or
- one-year offset, score >=70, and runtime is within 5 minutes.

A multi-candidate film can auto-match only when the top candidate has:

- exact normalized title evidence;
- exact year;
- runtime within 5 minutes;
- score >=85; and
- score margin >=15 over the second candidate.

Any pre-existing `phase0_manual_review_required=True` flag overrides auto-acceptance.

### `ambiguous_manual_review`
Used for multi-candidate films whose top-two score margin is below 15 points.

### `manual_review`
Used for candidate-bearing films that do not satisfy the high-confidence auto rule and are not classified as the small-margin ambiguous case.

### `unmatched_second_pass`
No `title.basics` candidate was generated. These films go to a second-pass identity search rather than being manually accepted or excluded.

## Critical identifier semantics

- `proposed_imdb_id`: deterministic top-ranked candidate; **not necessarily accepted**.
- `accepted_imdb_id`: populated **only** for `high_confidence_auto_match` rows.

This distinction prevents downstream code from silently treating a merely top-ranked ambiguous candidate as a resolved identity.

## Outputs

Running:

```powershell
python scripts/resolve_phase0b_imdb_matches.py
```

creates:

- `data/interim/phase0b_imdb_ranked_candidates.csv.gz`
- `data/interim/phase0b_imdb_match_resolution.csv.gz`
- `data/interim/phase0b_imdb_accepted_matches.csv.gz`
- `reports/phase0b/phase0b_imdb_manual_review.csv`
- `reports/phase0b/phase0b_imdb_unmatched_second_pass.csv`
- `reports/phase0b/phase0b_imdb_match_resolution_counts.csv`
- `reports/phase0b/phase0b_imdb_match_resolution_summary.json`

The summary records hashes of the two main inputs and the three core deterministic outputs.
