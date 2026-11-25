# Phase 6S v0.5 — Methodology, decisions, and interpretation limits

**Classification:** Frozen-v0.4 post-outcome observational robustness extension. There is no new hypothesis discovery, human sentiment annotation, or predictive-model refit.

## Population and inputs

The canonical master contains 13,180 US theatrical films. For v0.4's principal regressions, films need at least five scored critic excerpts (8,501 for discovery 1970–2014; 4,146 for replication 2015–2023). The v0.4 Parquet is a derived analytical frame; v0.5 does not read the 949,675 individual excerpts. The analysis frame, v0.4 methods configuration, and previously published numerical results are hash-pinned. No source results may be silently replaced.

## S4 temporal heterogeneity

The v0.4 model is re-estimated unchanged, separately by period:

`audience_score ~ intercept + (critic_score - 50) + (critic_score - 50)^2 + log1p(review_count) + era dummies + eight binary genres + mean_[TextBlob/VADER]`

Nonvarying/rank-dependent control columns are omitted in the same deterministic order as v0.4. Failure to reproduce the previously reported four coefficients is a fatal error. An S4 comparison estimates `beta_replication - beta_discovery` in the **original score units**, not a comparison of independently rescaled coefficients. Draws resample entire films, independently within each era; the same draws are shared between TextBlob and VADER. The two interaction-equivalent slope-difference tests use bootstrap percentile 95% CIs and plus-one corrected two-sided p-values, with Benjamini–Hochberg adjustment across those two method-level tests.

Report per-era 1-SD-scaled effects and their differences as a descriptive sensitivity. The raw-unit difference is the primary comparable-parameter heterogeneity estimand; a 1-SD difference also captures historical changes in predictor variability. Separate-period estimates are algebraically equivalent to a fully interacted pooled model under a block-diagonal design.

**Key risk:** This is a historical association test. Differences may reflect corpus composition, archival practices, platform changes, genre mix, reviewer selection, or unobserved confounders; they cannot establish the reasons for temporal variation.

## S4 retrospective held-out information test

Within each historical period, sort films by SHA-256 of a frozen salt and film ID, then assign five balanced folds. Use the **same folds for all four model specifications**. Train on four folds; score only the fifth. Base controls match v0.4; augmented specifications add TextBlob, VADER, or both. Derive control-column rank exclusions from *training* films only, then predict held-out films. Aggregate out-of-fold R² and MAE. The delta is augmented minus baseline; a negative MAE delta indicates lower error.

This provides a stronger check on in-sample overfitting than v0.4's in-sample incremental R². It is **not** pre-release forecasting, nor independent validation of the lexical sentiment construct. It is a post-outcome retrospective held-out fit on the same archive. There is no claim of causality or out-of-domain generalization.

## S5 Top Critic differences

Compute `mean(Top Critic polarity within film) - mean(other critic polarity within same film)`, equally weighting each film. Repeat with paired support thresholds of ≥3 (frozen primary), ≥5, and ≥10 reviews **per critic type**, for TextBlob polarity, VADER compound, and TextBlob subjectivity in each period. Report equal-film mean, film-level normal-approximation standard error and approximate 95% CI for exploratory threshold comparisons. Do **not** treat the exploratory normal intervals as replacements for v0.4's primary paired film-bootstrap inferences.

The frame lacks per-critic-type long-excerpt means, so v0.5 deliberately does not invent an S5 long-excerpt robustness result. Further critic- or publication-matched analysis would require separately specified use of review-level data and appropriate dependence controls.

## S3 conclusion

Use the four **unchanged** v0.4 BH-adjusted results and the original sensitivity table. For a robust affirmative finding, both methods in both periods must have BH q < 0.05 and the same sign. That condition was not met. No S3 outcome-driven refitting is authorized in this phase. The null is *not* proof that no relationship exists; the conclusion is that existing results do not establish a stable association.

## Human annotation and research ethics

Human validation remains deferred via v0.3.1a; the original 400 distinct review sample/80 double-coded assignments remain frozen. Lexical sentiment and reviewer intent are different constructs. No automated results are called human-verified, no textual excerpts are written, and no previous results are overwritten. Future annotations may qualify interpretation in a separate version, not erase the computational baseline.

## Execution, provenance, failure semantics

`build_phase6s_robustness_v05.py` halts on missing/mutated frozen inputs, malformed film coverage, inability to reproduce v0.4 S4/S5 primary estimates, numeric instability, or pre-existing output files. It stages its six outputs in a temporary folder before moving them into a new versioned report folder. `verify_phase6s_v05_outputs.py` independently checks hashes, numerical identities, method counts, and historical support thresholds. Full corpus success must be confirmed locally; synthetic unit tests do not imply empirical completion.
