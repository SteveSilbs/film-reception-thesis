# Phase 6B v0.1 — Matched Structured Close-Reading Design Freeze

## Purpose

Phase 6B v0.1 freezes the qualitative close-reading design before any selected critic-review wording or quotation is examined. It follows the frozen Phase 6A post-outcome language analysis and Phase 6A-R robustness extension.

The central qualitative question is:

> Among critic-higher and audience-higher films that are made approximately comparable on critic score and broad film composition, what does close reading of archived critic discourse reveal about the robust language patterns identified in Phase 6A-R?

Phase 6B v0.1 does **not** perform close reading. It freezes:

- the matched film-pair sample;
- the exact review IDs that may later be read or quoted;
- the blinded film identifiers used in the first coding pass;
- the qualitative codebook;
- the hypothesis/question registry;
- the reliability-recode subset.

The first stage permitted to read `reviewText` is Phase 6B v0.2.

## Upstream evidence and status

Phase 6B requires the verified Phase 6A-R v0.1 handoff and retains all earlier model-development boundaries. Phase 6A-R must report zero estimator fits, no replacement of Phase 6A, no reopening of Phase 5, and no modification of Model V1 or Model V2.

Phase 6B remains a **post-outcome qualitative analysis**. It cannot support pre-release prediction or causal claims.

## Film-level matched sampling

The sample is frozen at:

- **10 matched critic-higher / audience-higher pairs**;
- **20 films total**;
- **2 pairs from each historical era** where the strict matching design is feasible.

The five frozen historical eras are:

- 1970–1989;
- 1990–1999;
- 2000–2009;
- 2010–2018;
- 2019–2023.

Only `critic_higher` and `audience_higher` films are eligible for Phase 6B matching. A film must contain at least **10 nonempty archived critic reviews**.

### Strict matching keys

Every pair is selected from a stratum defined by:

1. 10-point critic-score bin;
2. historical release era;
3. archived-review-support bin;
4. primary Rotten Tomatoes genre;
5. MPA rating group;
6. TMDb U.S. theatrical release pattern.

No critic-review linguistic feature or review wording is allowed to enter the matching key or pair-selection cost.

### Pair-selection cost

Within an eligible strict stratum, the candidate critic-higher / audience-higher pair minimizing the following deterministic cost is retained as that stratum's candidate:

`absolute critic-score difference + 0.25 × absolute release-year difference + 2 × absolute log2(review-support ratio)`

The purpose is to prefer films with similar critic evaluation, historical placement, and review support while preserving the exact-matching constraints above.

### Era balance and genre diversity

Two pairs are selected from each historical era. Within each era candidates are ordered deterministically by pair cost, then review support, then stratum identifier.

A soft cap of three selected pairs per primary genre is applied across the complete sample. If that cap prevents an era from meeting its frozen two-pair quota, the cap may be relaxed only enough to complete that era. Every such relaxation is recorded in the pair-selection audit.

## Blinding

Each selected film is assigned an anonymous identifier of the form:

- `P6B_PAIR_01_A`
- `P6B_PAIR_01_B`

The A/B side is assigned by deterministic hashing rather than by reception class.

The Phase 6B v0.1 coding-form template intentionally excludes:

- film title;
- canonical film ID;
- critic score;
- audience score;
- score gap;
- reception-direction class.

This provides procedural blinding to the known quantitative outcome during the first coding pass. Complete substantive blinding cannot be guaranteed because review prose may itself identify the film or contain recognizable contextual details.

## Frozen review-ID pool

Phase 6B v0.1 freezes **6 review IDs per selected film**, producing an expected pool of:

- 20 films × 6 reviews = **120 reviews**.

The design targets **3 Top Critic reviews per film** when at least that many are available.

Review selection is based only on review metadata:

- review ID;
- film ID;
- critic identity;
- Top Critic status;
- publication identity.

The `reviewText` column is not loaded during design freeze.

Selection uses stable SHA-256-derived ordering and favors publication diversity. If insufficient non-Top-Critic reviews remain after the Top Critic target is filled, unused reviews from the full metadata pool may fill the remaining slots.

Only review IDs included in this frozen table may later supply Phase 6B close-reading evidence or quotations.

## Reliability-recode subset

A deterministic **20% subset** of the frozen 120-review pool is selected before review wording is examined. With 120 selected reviews, the expected subset is **24 reviews**.

This subset supports either:

- a second blinded coding pass by the same coder for intra-coder stability; or
- independent coding by another coder for inter-coder comparison.

Reliability statistics and their interpretation belong to Phase 6B v0.2 or a later execution stage, not the design freeze.

## Frozen qualitative codebook

The codebook contains 12 codes.

### Primary robust codes

These correspond to Phase 6A-R findings that were stable across the conditioning specifications:

- **C01 acting/performance** — expected critic-higher more;
- **C02 emotion/heart** — expected audience-higher more;
- **C03 humor/fun** — expected critic-higher more;
- **C04 fan/IP/nostalgia** — expected audience-higher more;
- **C05 uncertainty/hedging** — expected critic-higher more.

Each is coded:

- 0 = absent;
- 1 = present;
- 2 = central.

### Secondary robust codes

- **C06 audience orientation** — expected audience-higher more;
- **C07 family/accessibility** — expected audience-higher more.

### Secondary mixed codes

- **C08 writing/story** — tentative audience-higher-more expectation;
- **C09 blockbuster/spectacle** — tentative audience-higher-more expectation.

These cannot be promoted to primary findings solely because selected examples appear persuasive.

### Contextual codes

- **C10 prestige/awards** — no frozen directional claim because Phase 6A-R prestige measures disagreed after conditioning;
- **C11 evaluative valence** — contextual only because pooled valence largely disappeared after critic-score conditioning;
- **C12 emergent other** — exploratory memo-only category.

Emergent qualitative observations cannot become confirmatory Phase 6B findings without separate explicit labeling and later analysis.

## Frozen qualitative questions

Ten questions are registered before close reading. They test the five primary robust patterns, two secondary robust patterns, two mixed secondary patterns, and the Phase 6A-R conclusion that pooled evaluative valence is largely critic-score-dependent rather than an independent explanation of disagreement.

The wording and status of these questions are frozen in `phase6b_v01_hypothesis_registry.csv`.

## Phase 6B v0.1 output restrictions

The design-freeze stage may write:

- identifiers;
- film metadata and quantitative outcomes needed to document matching;
- selected review metadata;
- codebook/hypothesis records;
- empty blinded coding templates;
- design-compliance records.

It may **not** write:

- review text;
- review quotations;
- qualitative coding judgments;
- qualitative findings.

## Model and causal boundaries

Estimator model fits in Phase 6B v0.1: **0**.

Phase 6B cannot:

- modify Model V1;
- modify Model V2;
- replace Phase 6A or Phase 6A-R results;
- reopen Phase 5 model development;
- make a pre-release prediction claim from critic-review text;
- make a causal claim about discourse causing critic–audience disagreement.

## Principal outputs

- `phase6b_v01_matched_pair_sample.csv`
- `phase6b_v01_pair_selection_audit.csv`
- `phase6b_v01_strict_pair_candidates.csv`
- `phase6b_v01_selected_review_ids.csv`
- `phase6b_v01_reliability_recode_subset.csv`
- `phase6b_v01_coding_codebook.csv`
- `phase6b_v01_coding_form_template.csv`
- `phase6b_v01_hypothesis_registry.csv`
- `phase6b_v01_analysis_protocol.json`
- `phase6b_v01_design_compliance.json`
- `phase6b_v01_summary.json`
- `phase6b_v01_output_hashes.json`
- `phase6b_reports_complete.txt`

## Next stage

Only after the Phase 6B v0.1 builder and verifier pass may Phase 6B v0.2 load the review text for the **frozen 120 review IDs** and begin the blinded structured close-reading process.
