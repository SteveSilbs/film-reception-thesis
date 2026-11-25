# Phase 5F v0.1 — Tier 1 Entity Reception Synthesis

## Purpose

Phase 5F v0.1 is a post-freeze descriptive communication layer over the already-completed Phase 5E-R Reception & Divisiveness Atlas. It operationalizes Tier #1 of the follow-on research-question list:

1. critic-vs-audience X–Y maps for actors, writers, directors, genres, and production companies;
2. top-10 divisive entities;
3. highest joint critic-and-audience reception;
4. lowest joint critic-and-audience reception.

It does **not** rebuild the entity-film bridge, recompute bootstrap uncertainty, change support thresholds, or rerank entities from film-level data.

## Frozen inputs

The sole analytical input is the Phase 5E-R principal-support-eligible entity ranking table, protected by the Phase 5E-R output hash manifest. Phase 5E-R summary/compliance records are also checked to preserve the post-Model-V2-freeze boundary.

## X–Y map definition

For every eligible entity:

- x = raw mean Rotten Tomatoes critic score across that entity's films;
- y = raw mean Rotten Tomatoes audience score across that entity's films;
- point size = film count;
- dashed 45-degree line = equal mean critic and audience reception.

Points above the diagonal have higher mean audience reception; points below it have higher mean critic reception. The map is descriptive and does not estimate a causal or predictive effect.

Labels are limited to the union of the Phase 5E-R top five entities in divisiveness, highest joint reception, and lowest joint reception so dense entity types remain readable.

## Ranking tables

The top-10 tables reuse Phase 5E-R ranks exactly:

- **Divisiveness:** `divisiveness_rank`, based on reliability-adjusted mean absolute critic–audience gap.
- **Highest joint reception:** `highest_joint_rank`, based on the Phase 5E-R adjusted joint-min criterion.
- **Lowest joint reception:** `lowest_joint_rank`, based on the Phase 5E-R adjusted joint-reception criterion.

No new ranking formula or bootstrap is introduced in Phase 5F. Each family/entity-type table contains exactly 10 entities; existing Phase 5E-R rank ties are preserved and deterministically ordered by entity name and ID for the display cutoff.

## Interpretation boundary

The Atlas and this synthesis are post-outcome, target-derived descriptive analyses. They may support statements such as “Entity X has a larger historical critic–audience reception gap within this corpus,” but not causal statements about the entity producing that gap, nor prospective claims about future films.

Phase 5F performs zero estimator fits and does not reopen Model V1, Model V2, Phase 5 model development, or Phase 6 qualitative work.
