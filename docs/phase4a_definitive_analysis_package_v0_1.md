# Phase 4A v0.1.1 — Definitive Analysis Package & Reporting Freeze

## Purpose
Phase 4A is the reporting freeze after predictive model development closed in Phase 3C. It introduces no new estimator fitting, probability transformation, threshold search, feature selection, or model-family comparison.


## v0.1.1 reporting-clarity hotfix

This revision changes reporting metadata only. It (1) describes RQ1 as using target-free film and release metadata rather than the stronger “pre-release” label, (2) carries already-computed Phase 2C secondary metrics into the canonical locked-performance table and machine-readable registry, (3) distinguishes the official 0.50 polarization threshold result from the post-primary validation-selected 0.31 transport sensitivity, and (4) marks the Phase 4A reporting freeze as closed. No estimator, prediction, probability transformation, threshold search, or upstream result is changed.

Its purpose is to turn the already-verified Phase 2C/3A/3B/3C evidence into one canonical technical package suitable for final thesis preparation and defense preparation.

## Authority hierarchy
1. Phase 2C locked final-test results remain the primary results.
2. Phase 3A supplies post-primary uncertainty, error, subgroup, and drift diagnostics.
3. Phase 3B supplies post-primary robustness, review-support sensitivity, and permutation-importance interpretation.
4. Phase 3C supplies post-primary probability-calibration and decision-threshold transport sensitivity.
5. Phase 4A consolidates and freezes reporting roles only.

## Canonical tables
Phase 4A produces eight canonical tables:
1. Population and temporal design.
2. Locked final performance.
3. Primary class performance/error profile.
4. Key temporal drift.
5. Target-definition robustness (±5/±10/±15).
6. Critic-review-support reliability sensitivity.
7. Stable predictive characteristics.
8. Probability/decision closeout.

## Figure freeze
All 17 Phase 3B/3C figures are accounted for exactly once. Eight are assigned to the main text and nine to the appendix. Phase 4A copies both PNG and SVG versions into canonical `reports/phase4a/figures/main_text` and `reports/phase4a/figures/appendix` directories without regenerating them.

### Main-text figures
- Primary performance timeline.
- Primary confusion matrix.
- Outcome-class shift.
- Release-pattern shift.
- Regression MAE by year.
- Primary permutation importance.
- Primary final-test reliability after calibration transport.
- Polarization threshold transport.

### Appendix figures
- Primary per-class metrics.
- Regression bias by year.
- Primary confidence/accuracy diagnostic.
- Polarization probability diagnostic.
- ±5/±10/±15 gap-threshold sensitivity.
- Regression permutation importance.
- Polarization permutation importance.
- Polarization reliability after recalibration.
- Validation-only polarization threshold curve.

## Additional technical registries
Phase 4A produces:
- a long-form CSV and nested JSON machine-readable results registry;
- a methods/analysis audit covering Phase 0 through Phase 4A;
- a limitations registry;
- a five-row research-question-to-evidence matrix;
- an interpretation guide that distinguishes supported claims from overclaims.

## AI-writing boundary
The statistical-results interpretation guide is an analytical scaffold, not submission-ready thesis prose. The final thesis narrative should be independently drafted by the student unless the thesis committee has explicitly authorized generative-AI writing within a defined scope.

## Modeling status
Predictive model development remains CLOSED. Any future completed Phase 0B scope adjudication may support only a separate versioned population-reproducibility analysis and may not silently overwrite the frozen 13,180-film primary experiment.
