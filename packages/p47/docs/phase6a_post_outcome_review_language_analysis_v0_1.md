# Phase 6A v0.1 — Post-Outcome Critic-Review Language Analysis

## Purpose

Phase 6A begins only after Phase 5 model development is closed. Its research question is:

> If pre-release structural metadata does not adequately explain disagreement, what does post-release critical discourse reveal about the nature of that disagreement?

This is a **post-outcome explanatory/descriptive critical-discourse analysis**. It is not Model V3, does not reopen Model V1 or V2, and cannot support a pre-release prediction claim.

## Why this phase exists

The frozen V2 experiment found only modest task-specific improvements over V1, and the paired 2019–2023 historical-benchmark confidence intervals included zero. That creates a substantively different follow-up question: rather than asking whether structural metadata can predict disagreement, Phase 6A asks how professional critical language differs after films have acquired their critic/audience reception relationship.

The phase revives the strongest idea from the earlier April exploratory notebook—large-scale critic-review language analysis—while correcting the notebook-era problems: no movie synopsis is mixed into the review corpus; no text classifier is presented as pre-release prediction; n-gram vocabulary discovery is separated temporally from replication; persistent reports do not export raw review text; and all statistical tests operate at the film level.

## Corpus and unit of analysis

The film universe is the frozen 13,180-film provisional U.S.-theatrical corpus used by the thesis. The critic-review source is the pinned Rotten Tomatoes review archive with SHA-256:

`fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f`

Review rows are deduplicated by `reviewId`. If repeated IDs disagree on film, review text, Top Critic status, critic, or publication, the build stops.

Only `reviewText` supplies linguistic content. Plot descriptions, movie synopses, critics consensus, `reviewState`, `originalScore`, and `scoreSentiment` are not language features.

Reviews are aggregated to one document per film so review-rich films do not become hundreds of statistically independent observations. The principal analysis requires at least five nonempty reviews per film, with sensitivity thresholds of 1, 5, 10, 20, and 40. A Top Critic sensitivity analysis requires at least three nonempty Top Critic reviews.

## Prespecified interpretable language features

The quantitative language layer includes evaluative valence, uncertainty/hedging, intensification, audience-oriented and prestige-oriented vocabulary, word and sentence characteristics, punctuation rates, and Guiraud lexical diversity.

The twelve thematic dictionaries inherited from the April notebook are retained as **legacy prespecified exploratory dictionaries**, not as independently preregistered hypotheses:

1. prestige / awards
2. blockbuster / spectacle
3. acting / performance
4. writing / story
5. emotion / heart
6. humor / fun
7. pacing / structure
8. visual style
9. music / sound
10. violence / darkness
11. family / accessibility
12. fandom / IP / nostalgia

Word/phrase-boundary matching replaces naïve substring matching.

## Statistical comparisons

The existing ±10 reception-direction outcome remains the principal grouping:

- `critic_higher`
- `similar_reception`
- `audience_higher`

Continuous features use Kruskal–Wallis omnibus tests with epsilon-squared effect sizes and Benjamini–Hochberg FDR correction. Pairwise follow-ups use Mann–Whitney tests with Holm correction. Associations with continuous `score_gap = audience_score - critic_score` use Spearman correlation with FDR correction.

Theme presence uses chi-square tests with Cramér's V and FDR correction. Effect size, not merely p-value, is central to interpretation.

## N-gram discovery and temporal replication

Unigrams and bigrams are learned only from films released through 2014. Discovery uses binary film-level term presence, minimum document frequency 25 films, maximum document frequency 80%, and at most 25,000 terms. Candidate terms must meet discovery FDR q ≤ .01 and at least a 3-percentage-point prevalence difference across the three reception groups.

Those candidate terms are then carried unchanged into 2015–2023. The replication period cannot add vocabulary. A term is called temporally replicated only when it retains the same reception-group direction and has replication FDR q ≤ .05.

This is a **held-out temporal replication of post-outcome text associations**, not a new independent Model V2 test.

## TF-IDF

TF-IDF group distinctiveness is retained as an exploratory descriptive layer only. It does not receive inferential status and is not used to define the replicated term set.

## Close-reading handoff

Phase 6A deterministically selects six candidate films per reception group: three nearest the group median score gap and three additional high-review-support cases. No raw review quotes are exported. A later optional Phase 6B can conduct structured qualitative close reading under a separate quotation/attribution protocol.

## Claims allowed and prohibited

Allowed:

- archived critic language differs descriptively across reception relationships;
- specified differences have measurable effect sizes;
- some terms or themes replicate temporally;
- Top Critic sensitivity is similar to or different from the full critic archive.

Prohibited:

- critic-review language predicts disagreement before release;
- the text analysis changes Model V1 or Model V2;
- linguistic differences caused critic–audience disagreement;
- 2019–2023 becomes a new untouched test set;
- review text, synopsis, critic scores, audience scores, or review-state metadata become new predictors in the frozen model.

## Output philosophy

Persistent reports contain derived film-level features, statistics, term summaries, figure registries, and close-reading film IDs/titles. Raw aggregated critic-review text is deliberately excluded from report outputs.
