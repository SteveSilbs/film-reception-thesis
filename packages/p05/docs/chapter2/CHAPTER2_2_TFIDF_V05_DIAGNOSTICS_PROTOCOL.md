# Chapter 2.2 v0.5 — Retrospective TF-IDF diagnostics and model-readiness decision

## Objective

Explain the weak signed/absolute-gap generalization observed in the **frozen** v0.4 character-`char_wb` 3–5 gram, Ridge `alpha=10` models. Do not search for better hyperparameters here. The v0.3 mean/Ridge and v0.4 3-fold grouped-CV baselines remain authoritative and unchanged.

## Population / data policy

- Exactly 13,180 canonical US theatrical films; 9,002 train / 2,297 validation / 1,881 final test.
- Use only the **9,002 frozen train out-of-fold** and **2,297 frozen validation** predictions from v0.4.
- All four target variables: critic score, audience score, signed audience-minus-critic gap, and absolute gap.
- The final-test partition is never vectorized, modeled, predicted, scored, or used to select features; its membership count is the only reported fact.
- The text is from retrospectively cached TMDb/OMDb plot descriptions, **not certified pre-release**. Results are retrospective exploratory associations, not historical pre-release forecasting.
- Freeze SHA-256 for the v0.2 corpus/target files, v0.4 config/report, and six v0.4 analysis artifacts. Any change triggers HOLD before analysis.
- Existing v0.2–v0.4 source, datasets, scores, and reports are read-only. Outputs go only under a new v0.5 directory and refuse overwrite.

## Prespecified diagnostics

**D1 — Target distribution shift.** For each of four targets, compare training and validation means, standard deviations, median, 10th/90th percentiles, standardized mean differences (pooled cohort SD), and empirical Kolmogorov–Smirnov distance. These are *descriptive* and do not identify whether shift caused prediction degradation.

**D2 — Residual diagnostics.** For each target and split, compute MAE, RMSE, R², mean signed error (prediction minus truth), and SD of predictions and outcomes. Training estimates come from the frozen three-fold grouped out-of-fold (OOF) predictions, whereas validation comes from a model fit on all training records. OOF/validation differences must **not** be treated as paired causal evidence of drift, nor as directly matched estimates because the model training sample size differs.

**D3 — Gap-error decomposition.** On both cohorts, compute critic residual `e_c = pred_critic - critic` and audience residual `e_a = pred_audience - audience`. The derived signed-gap error is exactly `e_a - e_c`, and therefore

`MSE(derived_gap) = mean(e_a²) + mean(e_c²) - 2*mean(e_a*e_c)`.

This separates the effect of errors in the two score regressions and their covariance. Direct signed-gap predictions are also compared with derived-gap predictions (they are nearly identical with the same linear features and alpha). Report empirical SD of true and predicted gaps to identify shrinkage towards the mean. The identity involves errors of the *derived* signed gap; it is not automatically an identity for a separately fitted nonlinear predictor.

**D4 — Large-gap performance.** Partition by the **observed** absolute gap: 0–9, 10–19, 20–39, ≥40. Tabulate direct signed and absolute-gap errors in each bin, separately by split. This segmentation is diagnostic only and must never be used as a predictor in the model under evaluation; subgroup labels depend on the outcome itself. Do not choose a new model by inspecting validation-bin errors.

**D5 — Text length and feature coverage.** Partition film descriptions into no text, 1–9, 10–24, 25–49, ≥50 whitespace words. Tabulate errors by target and split. Reconstruct the **same frozen character TF-IDF representation** on training descriptions only, then transform validation descriptions (not final test). Summarize vocabulary size, nonzero features, zero feature rows, per-film n-gram coverage and n-gram occurrence coverage, text length, source conflict, and missingness. Training-vocabulary reconstruction is a **feature diagnostic**, not fitting an outcome model or selecting features based on outcomes.

## Interpretation and next decision

- **Descriptive diagnostics only**: no p-values for shifts, no speculative mechanism, no new model family, no validation-driven model selection.
- If critic and audience score models show positive validation R² and gap models remain negative, this motivates an additional **separately pre-registered, train-only** model comparison such as LinearSVR/Elastic Net or a null-result closeout. These are options, not automatically authorized or selected by v0.5.
- If very large critic–audience gaps have systematically larger errors, describe that as an error distribution pattern, not proof of a particular cause.
- Compare model performance with an appropriate reference to practical utility, not p-values alone.
- Any later change to text provenance or film eligibility requires a new version and rerun; never rewrite v0.5 output in place.

## Outputs

`reports/chapter2/tfidf_diagnostics_v05/`:

- `target_shift.csv` (4 rows)
- `prediction_error_summary.csv` (8 rows)
- `gap_error_decomposition.csv` (2 rows)
- `gap_magnitude_errors.csv` (observed gap bands by split and target)
- `text_feature_coverage.csv` (2 rows)
- `text_length_error_bands.csv` (text length bands by split and target)
- `diagnostic_decisions.json` (method-readiness decision; not a model choice)
- `report.json`, `summary.txt` (aggregate reports and hashes)

No raw third-party text, no per-film results, and no film IDs are exported by v0.5. The incoming v0.4 per-film prediction files remain local.
