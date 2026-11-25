# Phase 5J v0.1 — Tier 5 Actor-to-Director Role-Transition Case Studies

## Purpose
Phase 5J is a post-model, descriptive case-study analysis of film reception for a predeclared set of 14 people who have both acting and directing credits in the frozen Phase 5E-R person-film bridge. It does not measure acting performance or directing quality, and it does not make causal claims about becoming a director.

## Frozen case-study roster
Regina King; Ben Affleck; Clint Eastwood; Jordan Peele; Ron Howard; Sylvester Stallone; Bradley Cooper; Greta Gerwig; John Krasinski; Elizabeth Banks; Angelina Jolie; Penny Marshall; Jodie Foster; Ben Stiller.

Identity resolution uses exact frozen IMDb IDs only. No fuzzy name matching is allowed.

## Mutually exclusive role groups
For each person-film pair, the frozen actor and director links are converted into exactly one group:

- `actor_only`
- `director_only`
- `actor_and_director`

A film can never appear in more than one role group for the same person. This prevents actor/director overlap from being double-counted.

## Primary role-pure comparison
The emphasized actor-only versus director-only contrast is allowed only when a person has at least 3 films in each pure role group. The pre-analysis support audit identified four such cases: Clint Eastwood, Jordan Peele, Ron Howard, and Elizabeth Banks. Unsupported contrasts remain missing rather than being calculated from thin samples.

## Directing-onset analysis
The first directing year is the first calendar release year containing any frozen directing credit for that person. Actor-only films are classified as before, transition-year, or after that year. Same-year films remain a separate transition-year category rather than being arbitrarily ordered by film ID. Actor-only pre/post contrasts require at least 3 actor-only films before and 3 after.

This career-period analysis is distinct from the role comparison: it compares actor-only films with actor-only films and therefore does not mechanically substitute a directing-role difference for a temporal difference.

## Outcomes
All outcomes are film-level Rotten Tomatoes reception measures already frozen in Phase 1C: critic score, audience score, audience-minus-critic gap, and absolute disagreement. Tables additionally report support counts, volatility, and critic-higher/audience-higher proportions.

## Interpretation boundary
The phase is descriptive. Film-level reception cannot be interpreted as an individual's acting quality, directing quality, or the causal effect of becoming a director. No estimator fitting, model selection, V1/V2 modification, or Phase 5 model-development reopening is permitted.
