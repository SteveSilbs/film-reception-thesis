# Phase 5K v0.1 — Oscar Acting Event-Study Enrichment & Design Freeze

## Purpose

Phase 5K v0.1 prepares a reproducible, outcome-blind event-study registry for an exploratory question often described informally as the “Oscar curse”: whether film reception changes after an actor's first competitive acting Academy Award. **This version does not examine Rotten Tomatoes critic scores, audience scores, score gaps, or any pre/post reception contrast.**

The phase exists to freeze the external award source, Academy→IMDb identity crosswalk, first-win event timing, event-film exclusions, comparison nominees, contamination rules, and pre/post support counts *before* reception outcomes are merged.

## Official award source

The source of record is the Academy of Motion Picture Arts and Sciences' official Awards Database. The local fetcher snapshots award shows 1–95 twice: all nominees and winners-only. Each raw HTML page is retained under `data/raw/academy/phase5k_v01/` and SHA-256 hashed in `reports/phase5k/phase5k_v01_academy_source_manifest.csv`.

The Academy's `Award Year` is treated as the eligible film year, not the following ceremony calendar year.

## Competitive acting categories

The parser retains only:

- Actor / Actor in a Leading Role → `actor_leading`
- Actor in a Supporting Role → `actor_supporting`
- Actress / Actress in a Leading Role → `actress_leading`
- Actress in a Supporting Role → `actress_supporting`

Historical category wording is normalized, but no non-acting award is admitted.

## Outcome-blind identity resolution

The crosswalk uses the complete frozen Phase 1A IMDb person-link table rather than the Phase 5E-R recurring-entity subset. Person identity and nominated-film identity are separate decisions.

1. Academy nominee names are normalized mechanically and compared with frozen Phase 1A IMDb person names.
2. A unique exact person-name match establishes the provisional IMDb `person_id`.
3. For that person, the nominated Academy film title is compared with the frozen RT title, IMDb primary title, and IMDb original title, allowing only ±2 release years to accommodate release-year conventions.
4. Ambiguous or unresolved rows enter a deterministic manual-review queue.
5. RT critic score, audience score, score gap, and all score-derived labels are prohibited from identity resolution.

No fuzzy match is silently accepted.

## Primary event

The primary event is the **first competitive acting Oscar win** for a resolved IMDb person.

The full-horizon primary cohort is restricted to Award Years **1974–2016**. This supplies a complete five-calendar-year pre horizon inside the thesis era and a complete five-calendar-year post horizon before the partial 2023 endpoint.

For event Award Year `t`:

- PRE: `t-4` through `t`, excluding the nominated event film if it is in the Phase 1A backbone.
- WASHOUT: `t+1`.
- POST: `t+2` through `t+6`.

Primary support requires at least three acting-credit films in PRE and at least three in POST.

## Comparison nominees

Candidate controls are non-winning nominees in the same Award Year and acting category as the focal first-time winner. The control's own nominated film is excluded when it is present in the Phase 1A backbone.

A candidate control is contaminated and excluded from the primary comparison if the resolved person:

- had already won a competitive acting Oscar by the focal event year, or
- wins a competitive acting Oscar after the focal event but no later than the focal event's post-horizon endpoint.

The same ≥3 PRE / ≥3 POST support rule applies.

## Interpretation boundary

This is not a randomized treatment design. Even after outcome analysis, a winner-versus-nominee comparison cannot identify the causal effect of winning an Oscar because award assignment, career opportunities, film selection, age, and many other factors are not randomized.

Film-level RT reception is also not an individual acting-performance measure.

## v0.1 stopping rule

Phase 5K v0.1 stops after producing and hashing:

- official Academy acting records;
- 1974–2016 Academy→IMDb crosswalk;
- manual identity-review queue;
- first-win event registry;
- pre/post acting-film support counts;
- same-year/category candidate controls and contamination flags;
- analysis protocol, compliance record, summary, and output hashes.

Phase 5K v0.2 is prohibited until the identity/event registry is frozen and the summary reports `design_freeze_ready_for_v02 = true`.
