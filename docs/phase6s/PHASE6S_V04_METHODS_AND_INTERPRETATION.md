# DMC Phase 6S v0.4 — Film-Level Sentiment Analysis

**Type:** Post-outcome descriptive/observational analyses. **Version:** v0.4. **Design date:** 2026-10-22.  
**Inputs:** The frozen 13,180-film canonical Parquet, v0.2 scored review and film Parquets, passing v0.2 and v0.3 reports, unchanged v0.1/v0.2/v0.3 configurations and v0.3 frozen sample registry.  
**Human sentiment validation:** Optional/deferred, *not* asserted. The v0.3.1 annotation sheets, their codebook, and the reversible v0.3.1a event ledger remain untouched.

## Research questions, measures, and observation units

**S3 — Within-film dispersion and critic–audience discrepancy.** Outcome: `abs(audience_score - critic_score)`, in score points. Separate ordinary-least-squares (OLS) film-level regressions use the sample SD of TextBlob polarity or the sample SD of VADER compound sentiment as the focal explanatory variable. Each regression also includes that algorithm's **mean** sentiment and the frozen shared controls. Main effects are reported in outcome-score points per one observed SD of the focal dispersion across films. A positive coefficient implies more lexical disagreement among the review excerpts corresponds to a larger absolute reception gap, *conditional on controls*, not a causal relationship or verified reviewer polarization.

**S4 — Conditional audience-score reception.** Outcome: `audience_score` (0–100). Separate film-level OLS models add the *mean* TextBlob polarity or mean VADER compound to the same shared covariate model. Report the mean-sentiment coefficient and 95% interval per one observed SD of that mean, plus the **in-sample** difference in R² between the frozen baseline model and the model including sentiment. The R² increment is **not** a pre-release forecast improvement or held-out predictive metric; criticism and outcomes share post-release sources. The critic score itself is a control, reducing—but not eliminating—mechanical and conceptual overlap.

**S5 — Top Critic vs other-critic lexical sentiment.** In films with ≥3 eligible Top Critic excerpts **and** ≥3 eligible other-critic excerpts, calculate the within-film difference between group means. Analyze the unweighted average of film-level differences separately for TextBlob polarity, VADER compound and TextBlob subjectivity. A positive estimate means Top Critics' reviewed excerpts have higher *algorithm-estimated* scores; it does not establish differences in psychological attitudes. Equal weighting treats films as units rather than letting heavily reviewed releases dominate.

## Frozen covariates and split

- Population and primary S3/S4 support: canonical films with ≥5 nonempty archived critic excerpts; S5 support: ≥3 in each critic category.
- Discovery: films with U.S. theatrical release years **1970–2014**. Temporal replication: **2015–2023**. Splits use the canonical film **release year**, never an archived review's posting date.
- Frozen shared regression controls: critic score centered at 50, its square, `log1p(review_count)`, release-era dummies for 1970–89 / 1990–2004 / 2005–14 / 2015–23 (the 1970–89 era as omitted reference when it is represented), and eight prespecified binary genre indicators: action, comedy, drama, horror, documentary, animation, romance, mystery/thriller. Nonidentified or constant era/genre columns are dropped in a deterministic, outcome-independent fashion and logged. Focal sentiment terms are never silently dropped.
- Each model is estimated **separately** within discovery and replication. Replication does not retrospectively change discovery findings, choose modeling methods, or reopen the existing thesis's predictive test.

## Inferential procedure

- Primary effects: **499** ordinary nonparametric **film-level bootstrap** samples, with replacement, from the current period's eligible films; OLS is refitted for each sample. Seed 6202601 plus a deterministic (question, period, method) SHA-256-derived offset. The percentile 2.5th and 97.5th quantiles form 95% intervals. The reported two-sided sign p-value uses +1 correction and is capped at 1. These finite-iteration p-values have discrete granularity; borderline significance should not be overinterpreted. The bootstrap uses one row per film, not independent-review resampling.
- Multiplicity: Benjamini–Hochberg separately within each (`question`,`period`) family. Two hypotheses for S3, two for S4, three for S5. Discovery and replication results are **not pooled** for the principal reported q-values.
- Exploratory robustness: additional S3/S4 regressions on ≥10 and ≥20 review support, plus a strictly **≥10-word excerpt subset** (requiring ≥5 remaining excerpts). The longer-excerpt means and dispersion statistics are recomputed from scored review records, not inferred from the original full-text aggregates. Sensitivity regressions use **HC3 heteroskedasticity-consistent covariance** for efficiency, are clearly marked as sensitivity, and have no discovery-driven claim to calibrated familywise error.
- Pairing: S5 uses group means calculated afresh from numeric v0.2 review scores. No review text, review ID, publication or critic names are read to produce outputs.

## Data integrity and operational restrictions

- The code checks the original v0.1/v0.2/v0.3 specifications against frozen SHA-256 hashes, validates the v0.2 review/film files and v0.3 sample registry hashes, and verifies both status reports. The canonical master hash at runtime is placed in the v0.4 report and verified subsequently.
- Canonical film IDs are exact, unique and complete. Both sentiment methods share the same canonical population. Films with no review support retain `null` sentiment and are omitted from primary regression samples, **not** assigned zero sentiment.
- The build refuses to overwrite any existing v0.4 output. Earlier Phase 6A/6A-R, 6S v0.1–v0.3.1a, and V1/V2 files are only read (or ignored) and are not modified. The optional annotation status is recorded as a metadata snapshot; its absence is not interpreted as completed validation.
- **No human annotation is used or imputed.** No semantic ground-truth accuracy, causal effects, or pre-release predictive improvement may be claimed.
- Results are numerical CSV tables, a restricted film-level analytical Parquet, an SVG effect-interval chart, JSON report and a concise text summary. No raw review excerpts or identifying review rows are exported. Film IDs remain for traceable joins.

## Interpreting outputs and when to revisit conclusions

1. Inspect S3/S4 effect sizes and intervals **separately for TextBlob and VADER** and for both time windows. A conclusion supported by only one method or one era is **method-dependent or temporally unstable**.
2. Check support and length sensitivities. If associations reverse or attenuate, disclose this; do not reselect the best-looking variant.
3. Treat S5 lexical Top Critic differences as *within-film* descriptive evidence, not a measure of critic expertise or intention.
4. Any eventual human-annotation findings must be added in a **separately versioned supplement** that states how conclusions do or do not change, without overwriting this package or revising original v0.4 hashes. Existing 400/80 frozen sampling, optional annotation QA, and annotation-resume decisions remain authoritative.

## Important remaining limitations

The archive contains excerpts, not complete review essays; sentiment measures can conflate movie topic with the critic's stance. The RT critic score and the critics' own comments overlap in source and substance; association with audience score does not identify novel independent causes. Restricting to films with enough reviews induces selection; review quantity and review length correlate with popularity, year and prominence. Genre indicators do not eliminate all confounding. Temporal replication is separated by **film release year** even though the review-text archive is an April 2023 snapshot. Neither two-model agreement nor editorial Fresh/Rotten concordance constitutes human validation of intended reviewer sentiment.
