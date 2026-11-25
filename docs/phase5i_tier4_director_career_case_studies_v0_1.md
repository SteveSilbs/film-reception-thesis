# Phase 5I v0.1 — Tier 4 Director Career-Trajectory Case Studies

## Purpose
Phase 5I is a post-model descriptive case-study analysis of film-level reception across the directing careers of 21 predeclared director cases. It does **not** treat Rotten Tomatoes film scores as measurements of intrinsic directing quality and makes no causal claims.

## Frozen roster
Steven Spielberg; Martin Scorsese; Christopher Nolan; Coen Brothers; Woody Allen; Ridley Scott; Tony Scott; Kevin Smith; Wes Anderson; Paul Thomas Anderson; Paul W.S. Anderson; Paul Verhoeven; David Fincher; Kathryn Bigelow; James Cameron; Sam Raimi; John Carpenter; Wes Craven; Mel Brooks; David Cronenberg; M. Night Shyamalan.

The Coen Brothers case is the union of Joel Coen (`nm0001054`) and Ethan Coen (`nm0001053`) directing credits, deduplicated by `film_id` after unioning.

## Sources
Director-film membership comes from the frozen Phase 5E-R entity-film bridge. Film titles/years come from the frozen Phase 1A metadata backbone and reception outcomes from Phase 1C. All source artifacts are hash-pinned by their existing output manifests.

## Career construction
Films are ordered by release year and stable film ID. Career position is based on ordered directing-film index. Early/middle/late stages are approximately equal thirds, with remainders allocated to earlier stages. Stage-to-stage interpretation is emphasized only when every stage contains at least three films.

## Descriptive outputs
Film-level trajectories include critic score, audience score, signed audience-minus-critic gap, absolute gap, career stage, relative career position, and centered five-film rolling medians. Director summaries include full-career means/medians, volatility, critic/audience-higher shares, Spearman career-position associations, and support-gated early-to-late median changes.

## Guardrails
- zero estimator/model fits;
- no predictive model selection;
- Models V1/V2 unchanged;
- Phase 5 model development remains closed;
- Phase 6 is unchanged;
- no causal interpretation;
- film reception is not synonymous with directing quality.
