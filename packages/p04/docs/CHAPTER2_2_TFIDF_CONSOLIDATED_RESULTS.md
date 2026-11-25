# Chapter 2.2 — Retrospective Plot-Text TF-IDF Modeling: Consolidated Results and Closeout

**Package:** DMC Chapter 2.2 v0.8 · **Analysis covered:** v0.2–v0.7 · **Prepared:** 2026-10-29  
**Status:** `TRAIN_ONLY_REFERENCE_FREEZE_NO_NEW_MODEL`  
**Research design:** Retrospective use of cached plot descriptions; **not** an historically certified pre-release forecasting study.  
**Scope:** All 13,180 canonical US-theatrical films (1970–April 12, 2023); split: train 9,002, validation 2,297, final test 1,881.

## Executive summary

The plot-text TF-IDF analysis establishes a **modest association with reception scores** and **no convincing generalization for critic–audience gap outcomes**. A training-only, prespecified >=1% replacement rule was not met by alternative sparse-text models. The reference specification is therefore **character-boundary 3–5-gram TF-IDF (max 25,000 features) + Ridge regression, alpha=10** for all four targets. The original final-test cohort was **not vectorized or scored** in this line of work; it is not globally pristine given earlier thesis branches. The v0.4 validation partition was previously examined in v0.3 and is not an independent confirmatory holdout.

## Research design and cohort

- Corpus assembly v0.2: 13,169 films with usable cached plot text; 11 missing/held. Source selection: 13,161 TMDb, 8 OMDb. The 23 text-source conflict flags were handled by target-blind deterministic source priority; no same-priority holds.
- Four outcomes: `critic_score`, `audience_score`, `signed_gap_audience_minus_critic = audience_score - critic_score`, `absolute_gap = abs(signed_gap)`.
- One film per row, frozen film identifiers and Phase 1C temporal splits. All four target scores present for all 13,180 films. Missing descriptions mapped to empty TF-IDF vectors, not filled using targets.
- TF-IDF fitting occurred inside training folds, and frozen train-only model selection was distinguished from descriptive validation results. v0.6 and v0.7 did **not** evaluate validation or test.

## Consolidated validation performance

Metrics in score points; lower MAE is better, higher R² is better. Each result uses 2,297 validation films.

| Outcome | v0.3 dummy MAE | v0.3 word-Ridge MAE | v0.4 selected char-Ridge MAE | v0.4 R² |
|---|---:|---:|---:|---:|
| Critic score | 25.408 | 24.124 | **23.832** | +0.0851 |
| Audience score | 17.720 | 16.778 | **16.578** | +0.0812 |
| Signed gap | 19.416 | 18.961 | **18.859** | -0.0447 |
| Absolute gap | 10.700 | 10.690 | **10.727** | -0.0335 |

**Critic score:** 23.832 MAE, R²=+0.0851; vs v0.3 word-Ridge, MAE improves by ~1.21%.  
**Audience score:** 16.578 MAE, R²=+0.0812; vs v0.3 word-Ridge, MAE improves by ~1.19%.  
**Signed gap:** 18.859 MAE, R²=−0.0447; small MAE gain, but weaker than the validation-mean squared-error reference.  
**Absolute gap:** 10.727 MAE, R²=−0.0335; worse than v0.3 word-Ridge (10.690) and v0.3 dummy (10.700) in MAE.  

![Validation R2](../figures/fig01_validation_r2.png)

### Training cross-validation selection (v0.4)

The v0.4 experiment tested three TF-IDF forms (word unigram; word unigram/bigram; `char_wb` 3–5) crossed with Ridge alphas 1, 10, 100, in 3-fold grouped training-only CV. **`char_wb` 3–5 and alpha=10** had the lowest pooled training out-of-fold MAE for each target. Exact matching normalized descriptions were grouped within training; no exact nonempty train–validation plot-text hashes overlapped.

### Signed and absolute gaps require different interpretation

For models using the same features and Ridge alpha, subtracting the separate critic-score and audience-score predictions is nearly identical to fitting a direct signed-gap Ridge model. **However**, taking the absolute difference of score predictions is not equivalent to predicting the conditional expected absolute disagreement. The directly fitted absolute-gap model achieved 10.727 MAE versus 15.080 for the derived absolute-difference approach in v0.4 validation. These outcomes are algebraically related and must not be treated as independent confirmation.

## Temporal distribution and model-error diagnostics (v0.5)

| Outcome | Train mean | Validation mean | Change | Standardized mean difference |
|---|---:|---:|---:|---:|
| Critic score | 57.627 | 60.974 | +3.347 | +0.118 |
| Audience score | 61.442 | 58.008 | -3.434 | -0.168 |
| Signed gap | 3.815 | -2.966 | -6.781 | -0.313 |
| Absolute gap | 15.982 | 18.341 | +2.360 | +0.173 |

![Shift](../figures/fig02_target_shift.png)

The signed-gap average reversed from +3.815 in training to −2.966 in validation (−6.781 points). The v0.4 signed-gap prediction bias on validation was +6.400 points (predicted minus observed). These patterns are consistent with meaningful cross-cohort shift, but the diagnostic **does not causally isolate** that shift as the source of all gap error. Validation character n-gram occurrence coverage was 91.97% versus 91.84% in training; poor coverage alone is not a sufficient explanation. Prediction dispersion was severely compressed: actual/predicted validation SD 23.00/3.60 for signed gap and 14.19/1.98 for absolute gap.

## Train-only alternative-model assessment and uncertainty (v0.6–v0.7)

Models tested: fixed Ridge reference; LinearSVR C=0.1 and C=1; `SGDRegressor` elastic-net penalty with alpha 0.0001 and 0.001. Each was assessed using the same training-only grouped three folds, without any new validation or test scoring.

| Outcome | SVR C=0.1 gain vs Ridge (MAE) | Exploratory percentile 95% interval | Positive folds | Model promoted |
|---|---:|---:|---:|---:|
| Critic score | +0.896% | [+0.726%, +1.068%] | 3/3 | No |
| Audience score | +0.760% | [+0.577%, +0.930%] | 3/3 | No |
| Signed gap | +0.065% | [-0.099%, +0.234%] | 3/3 | No |
| Absolute gap | -0.439% | [-0.600%, -0.278%] | 0/3 | No |

![Bootstrap](../figures/fig03_svr_bootstrap.png)

The >=1% **pooled point-estimate** MAE improvement rule was set before v0.6 and remains controlling; **no target meets it**. Even for critic scores, where the upper exploratory bootstrap bound exceeds 1%, the observed point gain is only 0.896%, so the frozen decision remains **no promotion**. The paired bootstrap (2,000 plot-cluster replicates, seed 5307) is descriptive and post-selection; it provides no confirmatory statistical claim. SGD settings yielded severe errors and convergence warnings for the smaller alpha, and cannot support a general claim against all elastic-net methods.

## Decisions for each target

1. **Critic score:** RETAIN `char_wb` TF-IDF + Ridge alpha=10. Modest, repeatable retrospective signal (positive CV and validation R²); additional comparisons within this study are closed.
2. **Audience score:** RETAIN the same Ridge reference. Modest retrospective score prediction; current incremental alternative gain is beneath the threshold.
3. **Signed critic–audience gap:** RETAIN reference for documentation; no positive validation R², strong temporal mean shift and compressed prediction range. **Predictive utility not established**.
4. **Absolute critic–audience gap:** RETAIN direct Ridge reference for documentation, but it does **not** beat the dummy baseline in validation. Do not present as a useful standalone predictor.

## Thesis interpretation

A defensible results statement is: *“Retrospectively cached film plot descriptions produced limited predictive information for critic and audience reception (validation R²≈0.08), but did not demonstrate robust out-of-period prediction of signed or absolute critic–audience disagreement (both validation R²<0). Alternative sparse regression formulations did not satisfy the prespecified training-CV improvement criterion. These findings describe the tested text corpus and design; they are not evidence of contemporaneous pre-release forecasting accuracy.”*

Do **not** claim that all sentiment/language models fail, that TF-IDF conveys causal effects, that negative validation R² implies an absence of all text-based signal, or that original final-test films are pristine for the whole thesis.

## Future-work governance

**Close v0.3–v0.7 plot-only algorithm search.** No additional validation-driven hyperparameter tuning in this branch. Any subsequent prospective claim requires historically timestamped pre-release text; any confirmatory external evaluation requires independently documented cohort provenance, a locked plan, and a separate governance decision. The 1,881 original final-test films remain unscored **in this TF-IDF branch** and should not be automatically evaluated.

## Reproducibility and artifacts

All values are derived from the uploaded v0.2–v0.7 reports and summary CSVs preserved under `sources/` with SHA-256 checks. No raw plot text or film-level outcome predictions are included. `tables/` contains machine-readable metrics, methodological registry, limitations, research-question evidence matrix, temporal diagnostics, and uncertainty tables. `figures/` contains three PNG figures. `manifest.json` and `scripts/verify_chapter2_2_tfidf_closeout_v08.py` verify package integrity. This is a reporting synthesis only; **it does not rerun training or create a new scientific validation**.
