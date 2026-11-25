# Phase 5E-R v0.1 — Reception & Divisiveness Atlas

## Purpose

Phase 5E-R is a **post-Model-V2-freeze descriptive analysis**. It uses Rotten Tomatoes critic and audience outcomes to rank recurring actors, genres, writers, directors, and production companies by critic–audience divisiveness and joint reception. Because the analysis is target-derived, it is executed only after Phase 5D has consumed the previously exposed 2019–2023 historical benchmark and the Phase 5C V2 specifications are irrevocably locked.

Phase 5E-R cannot influence predictors, interaction families, hyperparameters, model family, candidate selection, thresholds, calibration, or any other Model V2 choice.

## Production-company source

The frozen RT source does not contain production-company credits; `production_companies` was explicitly listed as future enrichment in the project data dictionary. Phase 5E-R therefore captures production-company credits from the TMDb movie-details endpoint `/3/movie/{movie_id}` using the already-resolved Phase 1A TMDb movie IDs.

This source capture occurs **after Model V2 is frozen**. The raw JSONL cache is retained and hashed. The private TMDb bearer token is never persisted. Distributor is never relabeled or substituted as production company.

## Entity definitions

- **Actor:** IMDb Phase 1A `principal_cast` person links only; not every credited performer.
- **Repeated IMDb person-credit rows:** Phase 1A may contain repeated `film_id` / `person_id` / `credit_role` rows. Phase 5E-R canonicalizes these before constructing the entity-film bridge using the same rule already established in Phase 1B: `drop_duplicates(["film_id", "person_id", "credit_role"], keep="first")`. The raw count, unique count, and number removed are reported in the Phase 5E-R protocol/summary. Duplicate source rows therefore neither abort the Atlas nor inflate film counts.
- **Writer:** IMDb Phase 1A writer links.
- **Director:** IMDb Phase 1A director links.
- **Genre:** Rotten Tomatoes genre labels carried into Phase 1A; films may belong to multiple genres.
- **Production company:** TMDb production-company credits captured in this post-freeze enrichment.

Each film contributes at most once to a given entity. Entity groups overlap and are not experimental treatment groups.

## Frozen minimum support

The principal ranking thresholds are frozen before ranking outputs are inspected:

| Entity | Minimum qualifying films |
|---|---:|
| Actor | 5 |
| Genre | 25 |
| Writer | 4 |
| Director | 4 |
| Production company | 5 |

Sensitivity analyses are also generated at broader/narrower predeclared thresholds. The principal ranking is never chosen after seeing which threshold produces an interesting result.

## Divisiveness

For film *i*:

`score_gap_i = audience_score_i - critic_score_i`

`absolute_gap_i = abs(score_gap_i)`

The principal entity-level divisiveness statistic is a reliability-adjusted mean absolute gap. Raw mean absolute gap, median absolute gap, signed mean gap, critic/audience means, standard deviation, and audience-higher/critic-higher shares are also retained.

The reliability adjustment uses a fixed prior strength of 10 film-equivalents and shrinks an entity's raw mean absolute gap toward the complete-corpus mean absolute gap. This prevents very small qualifying filmographies from dominating the ranking through sampling noise.

## Highest joint reception

Both mean critic and mean audience scores are reported. The principal ranking uses the reliability-adjusted **minimum** of the two constituency means. This favors entities whose films are well rated by both critics and audiences rather than exceptional with only one group. Reliability-adjusted joint mean is retained as a secondary statistic.

## Lowest joint reception

The principal low-reception ranking uses the reliability-adjusted joint mean of critic and audience scores. Reliability-adjusted joint maximum is retained as a stringent "both low" diagnostic.

## Uncertainty and ranking stability

The Atlas uses 1,000 film-level bootstrap replicates within each entity. It reports:

- critic-score 95% bootstrap interval;
- audience-score 95% bootstrap interval;
- raw and reliability-adjusted absolute-gap 95% bootstrap intervals;
- reliability-adjusted joint-min and joint-mean 95% bootstrap intervals;
- probability of appearing in the divisiveness Top 10;
- probability of appearing in the joint-high Top 10;
- probability of appearing in the joint-low Bottom 10.

Ordinal ranks should not be overinterpreted when neighboring entities have overlapping intervals or low rank-stability probabilities.

## Era adjustment

To provide descriptive context for the 1970–2023 time span, Phase 5E-R also calculates era-adjusted film scores by subtracting the corresponding era mean and adding the complete-corpus mean. The frozen eras are 1970–1989, 1990–1999, 2000–2009, 2010–2018, and 2019–2023. This is a descriptive standardization, not a causal adjustment.

## Figures

Four figures are produced for each of the five entity classes:

1. a Top-15 divisiveness critic-vs-audience dumbbell plot;
2. a Top-15 highest-joint-reception critic-vs-audience dumbbell plot;
3. a Top-15 lowest-joint-reception critic-vs-audience dumbbell plot;
4. a critic–audience reception plane showing the full support-eligible entity distribution and labeled high/low/divisive examples.

Thus Phase 5E-R registers 20 figures total. The direct ranked figures ensure that all three requested ranking families are plotted explicitly; the reception plane supplies distributional context.

## Interpretation boundary

Atlas language must describe **films associated with an entity in this corpus**. It must not claim that an actor, writer, director, genre, or production company causes ratings, causes divisiveness, or is objectively best/worst.
