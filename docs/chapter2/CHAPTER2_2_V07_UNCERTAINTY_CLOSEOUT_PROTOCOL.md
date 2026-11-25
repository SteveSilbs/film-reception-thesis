# Chapter 2.2 v0.7 protocol — Exploratory paired train-OOF uncertainty

## Objective and frozen decision

Follow the verified v0.6 alternative sparse-regression comparison without performing any further model selection or scoring held-out data. The v0.6 gate required at least 1.00% relative decrease in grouped training-OOF MAE to replace the v0.4 char_wb 3–5, Ridge alpha 10. No target cleared the gate. All four references remain frozen at v0.4 Ridge.

## Population and source

Canonical 13,180 US theatrical film records, frozen train/validation/test 9002/2297/1881. Only 9002 TRAIN records are loaded in this phase. Plot descriptions are third-party cached data not certified available before historical release. No training text is re-exported. Models use the original fixed corpus; this diagnostic reads no validation or test rows.

## Comparison

Ridge and LinearSVR C=0.1 each produce one grouped training out-of-fold prediction per film for each target. Align by canonical film IDs. Compare *paired*, not independent, absolute errors of the same films. The grouped cluster bootstrap resamples exactly normalized, nonblank description strings as indivisible groups; empty descriptions are film-unique. Two thousand resamples at seed 5307. Report the point improvement percentage and percentile 95% interval. Report descriptive bootstrap frequencies as exploratory, without inferential p-values or claims of significance.

The comparison is explicitly post-selection: the C=0.1 alternative was chosen after inspecting v0.6 model rankings. Bootstrap intervals are conditional on the fixed observed OOF model outputs and do not account for model fitting uncertainty, repeated model search, or shifts across cohorts. They cannot overturn the v0.6 decision threshold.

## Reconstructed grouped folds

Using identical normalized plot groups and `GroupKFold(n_splits=3)`, report the same-fold Ridge-versus-SVR MAE changes. These train-only grouped folds protect against exact repeated plot texts across folds. They **do not** simulate future chronological deployment, and the original validation/test must not be described as untouched across the thesis history.

## Integrity

Require pinned SHA-256 checks for v0.2 corpus and targets, frozen v0.4 OOF CSV, v0.6 OOF/CV/selection/report. Confirm correct OOF train film ID parity and reconcile point MAEs to reported v0.6 CV rows. Independent verifier rechecks bootstrap and fold calculations. Fail closed on mismatch. Do not silently overwrite any report artifacts.

## Exit criterion

Document train-only paired uncertainty, freeze Ridge as the reference for all four targets, and produce a methodology/limitations closeout. Further model-search phases should require a distinct, predeclared scientific question and separate validation-governance rationale.
