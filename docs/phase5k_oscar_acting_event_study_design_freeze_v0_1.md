# Phase 5K v0.1 — Oscar Acting-Winner Event-Study Enrichment & Design Freeze

## Purpose

Phase 5K v0.1 prepares a later descriptive Oscar career event study without examining Rotten Tomatoes reception outcomes. It freezes the external Academy source, Academy-to-IMDb identities, first-win events, event-film exclusions, pre/post support counts, candidate same-year/category controls, and control-contamination rules before Phase 5K v0.2 is allowed to read critic or audience scores.

This is **not** an Oscar-effect analysis. No causal interpretation is permitted.

## Official external source

The source of record is the official **Academy Awards Database**. Phase 5K stores raw result-page HTML locally under `data/raw/phase5k_academy_v01/` and records a SHA-256 manifest in `reports/phase5k/phase5k_v01_academy_source_page_manifest.csv`.

The local fetch script requests every Academy award show from 1 through 95 twice:

1. all nominees; and
2. winners only.

Winner status is determined by exact record overlap between those two official result sets; CSS or visual winner styling is not used.

Raw Academy HTML is source evidence and remains ignored by Git. The page manifest and derived registries are reproducible reports.

## Acting categories

The parser retains only competitive acting categories and canonicalizes historical labels:

- Actor / Actor in a Leading Role → `actor_leading`
- Actor in a Supporting Role → `actor_supporting`
- Actress / Actress in a Leading Role → `actress_leading`
- Actress in a Supporting Role → `actress_supporting`

Character names are retained when the Academy page provides them.

## Outcome-blind identity resolution

Phase 5K uses the complete frozen Phase 1A person links and metadata backbone, not the recurring-entity eligibility bridge. Automatic resolution requires:

- exact normalized Academy nominee name ↔ IMDb person name;
- exact normalized Academy nominated-film title ↔ RT/IMDb title variants; and
- compatible film year (±1 year across the RT theatrical year / IMDb start year diagnostics).

No critic score, audience score, score gap, Phase 1C outcome table, or text-derived reception feature may be used for identity resolution.

Ambiguous and unresolved records are retained in a manual-review queue. They are never silently fuzzy-matched.

Manual overrides, when required, are recorded in `config/phase5k_identity_overrides_v01.csv` and must identify an existing frozen actor/actress person-film pair.

## Primary event

The primary event is each person's **first competitive acting Academy Award win**.

Primary full-horizon award years are 1974–2016. This preserves the complete planned pre/post calendar windows inside the 1970–2023 thesis universe.

For an event in award year `Y`:

- PRE: `Y-4` through `Y`, excluding the nominated event film;
- WASHOUT: `Y+1`;
- POST: `Y+2` through `Y+6`.

Primary support requires at least three qualifying acting-credit films in PRE and at least three in POST.

The Oscar-nominated event film is excluded from both outcome windows to reduce the obvious regression-to-the-mean artifact that would result from defining the event around an unusually recognized film.

## Comparison nominees

Candidate comparisons are non-winning acting nominees from the same award year and acting category as the focal winner.

A control is mechanically flagged as contaminated if the nominee:

- had already won a competitive acting Oscar before the focal event; or
- wins a competitive acting Oscar after the focal event and no later than the end of the focal post horizon.

Control support uses the same pre/post windows and excludes the control nominee's nominated film.

## v0.1 stopping rule

Phase 5K v0.1 stops after the enrichment/design freeze. It may calculate **film counts only** for pre/post support. It may not read or summarize:

- critic score;
- audience score;
- audience-minus-critic gap;
- polarization outcomes;
- any other reception target.

If focal winner/control identities remain unresolved, the build still produces a valid manual-review queue but marks `design_freeze_ready_for_v02 = false`. Phase 5K v0.2 must not begin until the focal identity queue is closed and the v0.1 outputs are re-frozen.

## Intended v0.2 analysis

Only after v0.1 is frozen may Phase 5K v0.2 merge RT outcomes and calculate descriptive pre/post changes in median critic reception, audience reception, signed disagreement, and absolute disagreement, together with same-year/category nominee comparisons. Those later contrasts remain non-causal.
