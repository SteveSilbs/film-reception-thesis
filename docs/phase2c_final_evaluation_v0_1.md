# Phase 2C v0.1 — One-Time Final Evaluation on 2019–2023

## Purpose

Phase 2C is the primary final-test evaluation defined by the Phase 1C experimental-design freeze and the Phase 2B model-family freeze. It does not perform model development or selection.

## Frozen inputs

Before the 2019–2023 test set is opened, the build verifies the Phase 1B predictor handoff, the Phase 1C split/outcome/design artifacts, the full Phase 2A output manifest, the full Phase 2B output manifest, and the Phase 2B final model specification.

The Phase 2B specification must state that the final test has not previously been evaluated and that hyperparameter retuning, feature changes, threshold tuning, and probability calibration are prohibited before the primary final test.

## Refit and evaluation protocol

Each of the three Phase-2B-frozen specifications is refit on the combined 1970–2018 development period:

- Phase 1C training period: 1970–2014, 9,002 films.
- Phase 1C validation period: 2015–2018, 2,297 films.
- Combined Phase 2C refit period: 1970–2018, 11,299 films.

Each refitted specification is then evaluated on the frozen 2019–2023 final-test period of 1,881 films. There is exactly one primary analytic final-test evaluation per frozen specification in this release.

A deterministic rerun of the identical frozen code for reproducibility is allowed; such a rerun is not a new model-selection opportunity and must reproduce the hashed outputs.

## Frozen tasks and metrics

The release retains the Phase 1C metrics without alteration:

- Primary ±10 critic/audience direction classification: macro F1.
- Secondary continuous score-gap regression: MAE.
- Secondary polarization classification: balanced accuracy.

Secondary metrics and per-class results are recorded descriptively. They cannot change the model specification after the test is observed.

## Prohibited changes

Phase 2C performs no hyperparameter search, model-family selection, feature selection, class-weight changes, threshold tuning, probability calibration, target encoding, secondary-predictor expansion, or Phase 0B scope reclassification.

After Phase 2C, the primary test is consumed. Test results cannot justify replacing or retuning the primary models. Any later alternate model, predictor set, calibration procedure, threshold analysis, population revision, or robustness exercise must be labeled as a sensitivity, robustness, or exploratory analysis rather than a second primary final test.

## Outputs

Phase 2C records:

- the exact frozen specifications used;
- final-test task metrics;
- per-class metrics for classification tasks;
- classification confusion-matrix counts;
- row-level final-test predictions;
- validation-to-test primary-metric changes;
- training warnings;
- a machine-readable final-test consumption record;
- a machine-readable design-compliance record;
- deterministic SHA-256 hashes for all Phase 2C outputs.

The release does not claim that the provisional 13,180-film corpus has become the final adjudicated thesis population.
