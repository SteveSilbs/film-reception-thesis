# Phase 5B v0.1 — Development-only statistical and structural diagnostics

## Status and boundary

Phase 5B is the first outcome-aware stage of the separately versioned Diagnostic-Driven Model V2 program. It operates under the frozen Phase 5A design and is **not** the Model V2 candidate-model competition.

The analysis population is restricted to the existing frozen 1970–2018 development population (11,299 films). The previously exposed 2019–2023 period remains unavailable to Phase 5B. The build script verifies the full canonical Phase 1B/1C files by SHA-256, but analytically materializes only rows whose release year is at most 2018 and only the corresponding outcome rows.

Phase 5B does not fit M1, M2, M3, or M4 and does not select a Model V2 winner. It performs exactly 15 predictive estimator fits: the three already-frozen Phase 2B V1 HGB specifications are cross-fit over the five Phase 5A temporal folds as the non-selection-eligible M0 diagnostic reference.

The Reception & Divisiveness Atlas is not executed here. It remains reserved for Phase 5E-R after Model V2 is frozen and cannot influence Model V2 selection.

## Input integrity

Before any diagnostic calculation, the builder verifies:

- the complete Phase 5A output manifest;
- `data/processed/phase1b_feature_candidates_v01.parquet` against the frozen Phase 1B manifest;
- `data/processed/phase1c_outcomes_v01.parquet` against the frozen Phase 1C manifest;
- the Phase 1B predictor-eligibility registry;
- the frozen Phase 2B final model specifications used only for M0 diagnostic cross-fitting.

The Git archive intentionally excludes the processed Parquet handoffs, so the Phase 5B builder must be run in the local thesis checkout containing the validated Phase 1 processed artifacts.

## D01 — Predictor redundancy and association structure

All 64 frozen Phase 1B base predictors are analyzed without using outcomes. Pairwise association is chosen by data type:

- numeric/binary pairs: Spearman absolute association, or phi for binary/binary pairs;
- categorical/categorical pairs: bias-corrected Cramér's V;
- categorical/numeric pairs: correlation ratio eta.

The frozen redundancy threshold is `|association| >= 0.90`. Connected components of thresholded associations define redundancy clusters. Representative selection is deterministic and target blind:

1. core predictor before secondary predictor;
2. lower missingness;
3. lexicographic feature name.

The same unsupervised calculation is repeated separately inside each of the five Phase 5A training windows to quantify fold-local selection stability. These diagnostics inform the mechanics of P3 in Phase 5C, but no outcome is used in pruning.

## D02 — Explicit interaction analysis and temporal stability

All seven Phase 5A interaction families are analyzed as declared; none is added or removed based on Phase 5B results:

1. MPA rating × genre;
2. release pattern × genre;
3. release pattern × language;
4. MPA rating × release pattern;
5. runtime × genre;
6. release year × release pattern;
7. documentary × language.

The formal diagnostic outcome is continuous audience-minus-critic score gap. Within each temporal training window, both reduced and full models share a common core37 covariate baseline. The reduced model additionally contains the applicable interaction-family main effects required by strong hierarchy; the full model adds the complete predeclared interaction block. A partial F test therefore evaluates the interaction block incrementally above the common core37-adjusted baseline. Category vocabularies, standardization, and rare-level grouping are learned from that training window only.

Temporal utility is measured separately on the held-out temporal block:

`delta_MAE = main_effects_MAE - interaction_model_MAE`

Positive delta therefore indicates lower held-out MAE when the interaction block is present.

Multiplicity control is frozen as:

- Benjamini-Hochberg FDR across fold-local interaction tests;
- Holm adjustment across the seven full-development descriptive follow-up tests.

These interaction diagnostics do not select M2. M2 remains a predeclared candidate to be compared against the other Model V2 candidates only in Phase 5C.

## D03 — Feature-space rarity versus cross-fitted error

Rarity is estimated separately in each temporal fold using only the corresponding fit rows. The representation is target free:

- numeric/binary features are median-imputed and standardized on fit rows;
- categorical levels are mapped to training-frequency rarity, with levels below 20 fit rows pooled into a rare/unseen category;
- five-nearest-neighbor Euclidean distance from each evaluation film to the fit population defines the principal rarity score.

Rarity is joined to M0/V1 cross-fitted errors for all three tasks. Phase 5B reports Spearman associations with error, bootstrap uncertainty, and rarity-decile summaries. This is a diagnostic of support/extrapolation, not a causal finding and not a Model V2 selection criterion.

## Diagnostic M0/V1 temporal cross-fitting

To obtain development-only residuals without beginning the Model V2 candidate competition, Phase 5B reuses the exact task-specific HGB specifications frozen in Phase 2B:

- primary ±10 gap-direction classifier;
- continuous score-gap regressor;
- binary polarization classifier.

Each is fit once in each of the five Phase 5A training windows and evaluated only on the immediately following temporal block. Hyperparameters are not retuned. Total predictive estimator fits: `3 tasks × 5 folds = 15`.

The cross-fitted predictions are explicitly marked `diagnostic_only` and `selection_eligible = false`.

## D04 — Parametric influence, leverage, and Cook's D

Classical influence diagnostics are computed only for an OLS companion model using the frozen 37 core predictors. Continuous variables are standardized, categorical variables are one-hot encoded, and binary indicators are retained directly.

The output includes:

- residuals;
- standardized residuals;
- leverage;
- Cook's D;
- `4/n` Cook's D flag;
- `2p/n` leverage flag.

These quantities are explicitly labeled as **classical OLS companion diagnostics**. They are never presented as influence measures for HistGradientBoosting.

## D05 — Formal subgroup error comparisons

M0/V1 cross-fitted errors are compared across predeclared development-era subgroup dimensions:

- TMDB release pattern;
- MPA rating group;
- base language after deterministic support grouping;
- temporal evaluation fold.

Minimum support is 50 evaluation rows per level; language additionally requires at least 100 rows before retaining a named level.

For regression absolute error, the omnibus comparison is Kruskal-Wallis and pairwise follow-ups use Mann-Whitney U. For classification correctness, omnibus and pairwise comparisons use contingency-table chi-square tests. Omnibus p-values receive Benjamini-Hochberg FDR adjustment; pairwise follow-ups receive Holm adjustment within task and subgroup dimension. Effect sizes and raw error differences are retained alongside p-values.

## D06 — Robust and nonparametric regression-error analysis

The continuous score-gap task receives a robust error audit over all cross-fitted evaluation rows and separately by temporal fold. Reported quantities include:

- MAE and 95% bootstrap interval;
- median absolute error and 95% bootstrap interval;
- 10% trimmed mean absolute error;
- RMSE;
- mean and median signed residual;
- 90th and 95th percentiles of absolute error;
- Wilcoxon signed-residual test with Holm correction across scopes.

Bootstrap replicate count is frozen at 1,000 with seed 750.

## D07 — Covariate-adjusted explanatory companion

The same core37 OLS companion is used for covariate-adjusted association estimates with HC3 heteroskedasticity-robust standard errors. Genre indicators, MPA contrasts, release-pattern contrasts, and English-language status are flagged as focal interpretive terms. Focal p-values receive Holm adjustment.

Numeric coefficients are on a one-standard-deviation scale; indicator/category terms are contrast coefficients in score-gap points. All interpretation is explicitly **associational and noncausal**.

The companion summary also records R², AIC, and BIC for the full core37 main-effects specification. Phase 5B does not perform AIC/BIC variable selection; the predeclared AIC/BIC companion candidates remain Phase 5C work.

## D08 — Mixed-effects eligibility and limited random-intercept analysis

Distributor is used only as the predeclared grouping factor for this Phase 5B exploratory analysis. A group is eligible at five or more films. The limited analysis proceeds only if at least 20 eligible groups and 500 eligible films are available.

To avoid introducing an unpinned dependency, Phase 5B uses a documented one-way random-intercept method-of-moments variance-component estimate rather than adding a new statistical package. It is applied to:

1. raw score gap;
2. residual score gap after the core37 OLS companion.

The resulting distributor-level intraclass correlation is exploratory, noncausal, and not a primary predictive claim.

## Figures

Phase 5B produces five diagnostic figures:

- `P5B_F01`: clustered 64-predictor target-free association heatmap;
- `P5B_F02`: temporal interaction-stability heatmap;
- `P5B_F03`: feature-space rarity versus cross-fitted V1 regression error;
- `P5B_F04`: regression error by release pattern;
- `P5B_F05`: classical OLS leverage versus Cook's D.

The figure registry marks the interaction, rarity, and release-pattern figures as main-text candidates; the association and classical influence figures are appendix candidates.

## Principal outputs

Phase 5B writes:

- predictor association, redundancy-cluster, and fold-stability tables;
- interaction formal-test and temporal-stability tables;
- deterministic gzip cross-fitted M0/V1 predictions and fold metrics;
- feature-space rarity and rarity/error summaries;
- classical influence diagnostics;
- HC3 covariate-adjusted coefficients and parametric companion summary;
- subgroup summaries, omnibus tests, and Holm-adjusted pairwise tests;
- robust regression-error audit;
- mixed-effects eligibility and variance-component tables;
- figure registry and five figures;
- machine-readable protocol, compliance, summary, and output hash manifest.

## Execution

From the repository root in the validated Python 3.13.7 environment:

```powershell
python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase5a_v01_outputs.py
python scripts/build_phase5b_v2_diagnostics_v01.py
python scripts/verify_phase5b_v01_outputs.py
```

The Phase 5B builder is expected to take materially longer than Phase 5A because it performs fold-local association calculations, 15 HGB diagnostic fits, interaction regressions, bootstrap diagnostics, and figure generation.

## Phase transition

Phase 5C is not authorized by the builder itself. Phase 5B should first be reviewed for integrity, support, and diagnostic interpretation. Only then should the predeclared M1–M4 candidate-model competition begin.
