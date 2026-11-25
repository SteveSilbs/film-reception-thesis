# Phase 5C v0.1 — Frozen Temporal Model V2 Candidate Competition

## Purpose

Phase 5C executes the predictive candidate competition frozen in Phase 5A, after Phase 5B completed development-only diagnostics. It is the first Phase 5 stage permitted to fit **selection-eligible** Model V2 candidates.

Phase 5C uses only the 11,299 development films released from 1970 through 2018. The already-consumed 2019–2023 period remains completely inaccessible for candidate selection and is still classified as a **previously exposed post-primary historical benchmark**. It may be evaluated only in Phase 5D after the Model V2 specification has been frozen here.

## Temporal selection protocol

Every task is evaluated over the five expanding-window folds frozen in Phase 5A:

1. fit 1970–1999; evaluate 2000–2004;
2. fit 1970–2004; evaluate 2005–2008;
3. fit 1970–2008; evaluate 2009–2011;
4. fit 1970–2011; evaluate 2012–2014;
5. fit 1970–2014; evaluate 2015–2018.

No random K-fold cross-validation is permitted.

## Candidate models

### M0 — exact Model V1 reference

M0 reuses the task-specific HGB hyperparameters frozen in Phase 2B. It is fitted once per task per temporal fold, for 15 reference fits total. M0 is not selection-eligible.

### M1 — Expanded64 HGB

M1 adds all 27 Phase 1B secondary predictors to the original 37 core predictors. It tests whether additional target-free information improves temporal generalization.

### M2 — Expanded64 + predeclared interactions HGB

M2 uses the Expanded64 base plus all seven interaction families frozen in Phase 5A. Interaction construction is training-fold-only. Categorical interaction vocabularies are derived only from the current fit fold. No interaction family is retained or removed based on Phase 5B p-values or performance.

### M3 — redundancy-controlled HGB

M3 uses the M2 structure but applies the target-blind redundancy rule frozen in Phase 5A. For the 64 base predictors, Phase 5C reuses the already-computed Phase 5B fold-local selections rather than recomputing a target-free diagnostic after target-bearing Phase 5C execution begins. Engineered interaction terms remain lower-priority than core/secondary predictors and are pruned within the current fit fold only at the absolute 0.90 redundancy threshold.

### M4 — release-regime expert HGB

M4 fits a pooled Expanded64 HGB plus release-pattern-specific experts when the current training fold meets the predeclared support rules:

- at least 500 training rows in the regime;
- for classification, at least 50 rows in every required outcome class.

Unsupported or unseen regimes use the pooled prediction. Expert eligibility is therefore determined entirely by support, never by evaluation performance.

## HGB grid

M1–M4 use exactly the frozen Phase 5A grid:

- learning rate: 0.05, 0.10;
- maximum leaf nodes: 15, 31;
- L2 regularization: 0, 1;
- maximum iterations: 150;
- early stopping: disabled.

This creates eight configurations per task/candidate. Across four selection-eligible candidates, three tasks, and five folds, Phase 5C performs exactly **480 pooled selection-eligible fits**, plus any M4 expert fits authorized by the frozen support rules.

## Fold-local preprocessing

All fitted preprocessing remains training-fold-only. In particular:

- high-cardinality `distributor` and `language_base` levels with fewer than 20 fit-fold rows are grouped to `<rare_or_unseen>`;
- unseen evaluation levels map to the same token;
- interaction level vocabularies come only from the fit fold;
- M3 redundancy pruning is target-blind;
- no target encoding is used.

The exact M0 reference retains the original Phase 2 HGB preprocessing so that its results are a faithful Model V1 temporal reference.

## Selection rule

For each task, every candidate/configuration is summarized by the mean primary metric over the five temporal folds:

- primary direction task: maximize macro F1;
- score-gap regression: minimize MAE;
- polarization task: maximize balanced accuracy.

Within each candidate, the best HGB configuration is selected using the mean primary metric. Exact ties at 12 decimal places are resolved by lower temporal-fold standard deviation and then config ID.

The four candidate winners are then compared. Exact candidate ties use the frozen simplicity order:

> M1 → M3 → M2 → M4

Secondary metrics do not override the task's primary selection metric.

## Paired Model V1–V2 development comparison

After each task-specific V2 winner is selected, Phase 5C keeps only the M0 and selected-V2 cross-fitted predictions and computes paired comparisons on exactly the same evaluation films. A 1,000-replicate film-level bootstrap estimates a 95% interval for the improvement statistic.

The improvement statistic is signed so that **positive always means V2 is better**:

- classification: V2 metric − M0 metric;
- regression: M0 MAE − V2 MAE.

These paired development comparisons characterize the selected V2 model but do not create a new independent test claim.

## Parametric/robust companions

The Phase 5A AIC/BIC and robust-regression models are explicitly non-selection companions. Phase 5B already generated the relevant parametric, robust-error, influence, and adjusted diagnostics. They cannot override the HGB competition in Phase 5C. Their interpretive results may be consolidated later in the definitive Phase 5E package.

## Reception & Divisiveness Atlas

The actor/genre/writer/director/production-company rankings remain unexecuted in Phase 5C. They are target-derived descriptive analyses reserved for Phase 5E-R after V2 has been frozen and therefore cannot influence the candidate competition.

## Outputs

Phase 5C produces:

- the frozen candidate grid;
- all 495 fold-level metric rows (15 M0 + 480 pooled selection-candidate rows);
- aggregate temporal metrics;
- one selected configuration for every task/candidate;
- one final V2 candidate/configuration for each task;
- selected M0/V2 cross-fitted predictions;
- paired pooled and fold-level V1/V2 comparisons;
- M4 expert-support audit records;
- captured training warnings;
- six candidate/temporal comparison figures;
- a machine-readable frozen V2 specification;
- design-compliance and hash manifests.

## Evidentiary freeze after Phase 5C

Once Phase 5C has selected and written the task-specific V2 specifications, those specifications are frozen. Phase 5D may then evaluate them against the previously exposed 2019–2023 historical benchmark, but **no feature, interaction, preprocessing, hyperparameter, candidate-family, threshold, or calibration change is permitted after that benchmark is viewed**.

A genuinely new independent Model V2 test claim still requires future data unavailable during V2 development.
