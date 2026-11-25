# Phase 6A-R v0.1 — Review-Language Robustness Extension

## Purpose

Phase 6A-R is a post-outcome robustness extension to the frozen Phase 6A v0.1 critic-review language analysis. It does **not** reopen Model V1 or Model V2 development and does not replace any Phase 6A result.

The extension addresses two interpretive risks identified after Phase 6A:

1. some n-gram results reflected archive/markup artifacts rather than substantive critic discourse; and
2. the unadjusted critic-higher versus audience-higher language contrasts were partly confounded by large differences in critics' own scores and by film composition.

The extension therefore asks two narrower questions:

- Do the main lexical replication findings survive an outcome-blind mechanical text-cleaning sensitivity?
- Which film-level language differences persist when critic-higher and audience-higher films are compared within coarse strata of critic score and film composition?

These are descriptive robustness questions. They are not causal estimates and they are not pre-release predictive models.

## Frozen upstream evidence

Phase 6A-R requires the verified Phase 6A v0.1 outputs and Phase 1A metadata backbone. The builder hash-verifies the Phase 6A summary, compliance record, film-level language features, discovery terms, replication terms, and the Phase 1A metadata input against their frozen manifests before analysis.

The original Phase 6A results remain the reference analysis. Phase 6A-R writes to a separate `reports/phase6ar/` namespace.

## Robustness component 1: outcome-blind mechanical text cleaning

The cleaned lexical sensitivity operates only on archived `reviewText` already used by Phase 6A. The transformations are frozen independently of reception class and include:

- HTML entity decoding;
- URL removal;
- HTML-tag removal;
- removal of explicit full-review / review-language archive markers such as `[Full Review in Spanish]`;
- removal of `Content Review:` boilerplate;
- normalization of `PG-13` to `pg13` before numeric suppression;
- removal of otherwise standalone numeric tokens;
- preservation of alphanumeric semantic tokens such as `70s`.

No term is removed because it is associated with an inconvenient reception outcome. Outcome-dependent term blacklisting is prohibited.

After cleaning, Phase 6A-R reruns the frozen Phase 6A lexical design:

- vocabulary fit on 1970–2014 only;
- unigram + bigram CountVectorizer with English stop words;
- the same minimum/maximum document-frequency rules;
- the same 25,000-term vocabulary cap;
- the same discovery FDR and prevalence-difference gate;
- the same 2015–2023 fixed-vocabulary temporal replication rule;
- the same descriptive TF-IDF ranking.

An explicit original-versus-cleaned persistence table records whether each discovery/replication term appears in the original analysis, the cleaned sensitivity, both, or neither. The cleaned pass does not overwrite the frozen Phase 6A term tables.

## Robustness component 2: conditioned discourse contrasts

The principal comparison remains `audience_higher` versus `critic_higher`. `similar_reception` is not used in this conditioned contrast because the immediate robustness question is whether the strongest opposing reception relationships retain language differences among more comparable films.

The analysis uses coarsened-exact-matching-style descriptive strata. Every retained stratum must contain at least one critic-higher and one audience-higher film.

### Critic-score bins

The primary critic-score bin width is 10 points, with a 5-point-bin sensitivity. Scores at the upper boundary are grouped into `90–100` or `95–100` respectively.

### Conditioning tiers

Three nested tiers are frozen:

1. **critic_score_era_support**  
   critic-score bin + release era + archived-review-support bin

2. **plus_primary_genre** — principal conditioned analysis  
   tier 1 + primary Rotten Tomatoes genre

3. **plus_genre_mpa_release_pattern** — stricter composition sensitivity  
   tier 2 + MPA rating + TMDb U.S. theatrical release pattern

Primary genre is used only as a coarse film-composition control; it is not a claim that multi-label genre complexity has been fully controlled.

### Stratum weighting

For each matched stratum, the language contrast is:

`mean(audience_higher) - mean(critic_higher)`

The stratum weight is the smaller of the two reception-group film counts in that stratum. This prevents a highly unbalanced stratum from dominating simply because one reception class is much more numerous.

### Uncertainty

The bootstrap resamples complete films within matched stratum × reception-group cells. The same sampled films are used across all language features within a replicate. The frozen production analysis uses 1,000 bootstrap replicates.

For each language feature Phase 6A-R reports:

- conditioned mean difference;
- 95% bootstrap interval;
- matched strata represented;
- critic-higher and audience-higher observations;
- balanced effective stratum weight;
- whether the interval excludes zero;
- whether the conditioned result keeps the same direction as the unconditioned mean difference;
- absolute attenuation ratio relative to the unconditioned difference.

The conditioned feature set excludes raw document-volume quantities (`review_word_count`, `unique_word_count`, `sentence_count`) because review support is a conditioning variable rather than a substantive discourse outcome. Rate, style, valence, lexical-diversity, and normalized theme features remain eligible.

## Interpretation

Phase 6A-R can support statements such as:

- a Phase 6A term remains temporally replicated after mechanical archive cleanup;
- a language/theme contrast retains its direction after critic-score and film-composition conditioning;
- an original language contrast attenuates substantially after conditioning.

It cannot support:

- a claim that review language caused critic–audience disagreement;
- a claim that the conditioned contrast is a causal treatment effect;
- a pre-release prediction claim from post-release critic text;
- retrospective alteration of V1/V2 or Phase 6A;
- a new independent V2 test claim from 2019–2023.

## Principal outputs

- `phase6ar_v01_cleaned_ngram_discovery_terms.csv`
- `phase6ar_v01_cleaned_ngram_temporal_replication.csv`
- `phase6ar_v01_cleaned_tfidf_distinctive_terms_discovery.csv`
- `phase6ar_v01_original_vs_cleaned_term_persistence.csv`
- `phase6ar_v01_conditioning_coverage.csv`
- `phase6ar_v01_conditioned_language_feature_contrasts.csv`
- `phase6ar_v01_unconditioned_pairwise_mean_differences.csv`
- `phase6ar_v01_cleaning_source_audit.json`
- `phase6ar_v01_analysis_protocol.json`
- `phase6ar_v01_design_compliance.json`
- `phase6ar_v01_figure_registry.csv`
- `phase6ar_v01_summary.json`
- `phase6ar_v01_output_hashes.json`
- `phase6ar_reports_complete.txt`

Two figures are registered:

- **P6AR_F01** — original versus mechanically cleaned temporal term-replication persistence;
- **P6AR_F02** — critic-score / film-composition conditioned theme contrasts.

## Model-development status

Estimator model fits performed in Phase 6A-R: **0**.

Model V1 changed: **NO**.  
Model V2 changed: **NO**.  
Frozen Phase 6A results replaced: **NO**.  
Phase 5 model development reopened: **NO**.
