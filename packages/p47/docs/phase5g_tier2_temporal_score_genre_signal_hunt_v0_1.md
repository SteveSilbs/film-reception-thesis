# Phase 5G v0.1 — Tier 2 Temporal Score & Genre-Evolution Signal Hunt

## Purpose

Phase 5G is a post-model-freeze descriptive extension of the thesis. It asks how Rotten Tomatoes critic scores, audience scores, critic–audience score gaps, and the composition of the U.S.-theatrical film universe change over time. It also examines the historical trajectories of Western and Musical films and reports Crime as the nearest available RT primary-genre category to the user's proposed Gangster-film question without treating Crime as a Gangster-specific measure.

Phase 5G does **not** reopen Model V1 or Model V2 development, fit estimators, select predictors, alter any frozen benchmark, or make causal claims.

## Frozen population and inputs

The statistical universe remains the 13,180 films in the Phase 1A/1C U.S.-theatrical population, 1970 through the April 12, 2023 source snapshot. Phase 5G verifies the Phase 1A metadata and Phase 1C outcome files against their existing output-hash manifests before analysis. Phase 5F is verified for chain continuity, but Phase 5G does not modify or rerank Phase 5F/5E-R entity results.

The 2023 calendar year and 2020s decade are partial. They are retained descriptively and flagged as incomplete. Complete-decade change calculations stop at the 2010s.

## RQ5G-1 — Reception over time

For each release year, Phase 5G reports film count, mean and median critic score, mean and median audience score, and mean and median audience-minus-critic score gap. It also reports trailing five-year statistics calculated directly across all films in the trailing window. These are film-weighted window aggregates, not averages of annual means.

Decade-level versions of the same statistics are also reported.

## RQ5G-2 — Genre composition over time

Genre composition uses exactly one RT primary genre (`genre_primary_rt`) per film. This makes the genre shares mutually exclusive and collectively exhaustive for each decade: decade genre shares must sum to 1.0.

The primary table reports, for every observed RT primary genre and decade:

- genre film count;
- total decade film count;
- genre share of all films in that decade;
- mean and median critic score;
- mean and median audience score;
- mean and median audience-minus-critic gap.

A chart-only consolidation retains the ten largest genres overall and groups the remainder into `Other`; the underlying tables retain every observed primary genre.

## RQ5G-3 — Long-run genre change

For each primary genre, Phase 5G reports:

- film counts in the 1970s and 2010s;
- market share in the 1970s and 2010s;
- percentage-point share change from the 1970s to 2010s;
- linear share slope across the complete decades 1970s, 1980s, 1990s, 2000s, and 2010s;
- peak-share decade;
- critic, audience, and score-gap median changes from the 1970s to 2010s where both periods exist;
- partial 2020–2023 count/share, explicitly separated from complete-decade change.

The slope is descriptive and is not a forecasting model or causal trend estimate.

## Western, Musical, and Gangster/Crime taxonomy rule

The frozen RT primary-genre taxonomy contains Western, Musical, and Crime but no standalone Gangster category. Accordingly:

- Western is measured directly;
- Musical is measured directly;
- Crime is reported as an available neighboring RT category;
- Crime must not be described as a Gangster-specific estimate;
- no external or post hoc film relabeling is introduced in v0.1.

A true Gangster-film case study would require a separately frozen enrichment or manual classification protocol.

## Figures

Phase 5G registers seven descriptive figures:

1. annual/trailing-five-year mean critic and audience reception;
2. annual/trailing-five-year median critic and audience reception;
3. annual/trailing-five-year median audience-minus-critic score gap;
4. stacked primary-genre composition by decade;
5. Western/Musical/Crime primary-genre share by decade;
6. Western/Musical/Crime median critic and audience reception by decade;
7. primary-genre share change, 1970s to 2010s.

All figures are post-freeze, target-derived descriptive outputs. They cannot influence model selection.

## Interpretation boundary

Phase 5G can identify descriptive longitudinal signals, such as rising or falling genre share or changes in observed RT score distributions. It cannot establish that time, genre, awards, industry practices, or any other factor caused those changes. Source-platform coverage, release-market composition, rating practices, and the incomplete 2023 snapshot remain relevant limitations.
