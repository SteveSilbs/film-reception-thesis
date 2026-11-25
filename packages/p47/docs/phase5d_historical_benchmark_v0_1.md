# Phase 5D v0.1 — Frozen Model V2 paired 2019–2023 historical benchmark

## Status and purpose

Phase 5D is the **post-selection historical transport check** for Model V2. It occurs only after Phase 5C has selected and frozen one task-specific Model V2 specification for each of the three canonical outcomes.

The 2019–2023 films are **not a new untouched test set**. They were already consumed in Phase 2C for Model V1 and examined in later post-primary analyses. Phase 5D therefore labels them throughout as a:

> `previously_exposed_post_primary_historical_benchmark`

The purpose is narrow: determine whether the fully frozen V2 specifications, when refit on all authorized pre-2019 development data, improve on the immutable Model V1 predictions for the same 1,881 films.

No result in Phase 5D may change the frozen V2 specification.

## Immutable inputs

Phase 5D verifies SHA-256/size records before analysis for:

- Phase 5C summary, compliance record, frozen V2 specifications, and paired development comparison;
- Phase 5B full-development target-blind redundancy selection;
- Phase 2C canonical final-test scores, predictions, per-class metrics, summary, and compliance record;
- Phase 1B full feature-candidate matrix and predictor registry;
- Phase 1C frozen temporal split assignments and outcomes.

The Phase 5C frozen specification is the immediate authority for Model V2. The Phase 2C prediction artifact is the immediate authority for Model V1's historical benchmark performance.

## Why Model V1 is not refit

Phase 5D performs **zero Model V1 estimator refits**.

Instead it reads the canonical Phase 2C predictions already produced when the official 2019–2023 final test was consumed. It then recomputes each primary metric from those predictions and requires agreement with the official Phase 2C score table within numerical serialization tolerance.

This prevents a reconstructed or slightly altered Model V1 from becoming the benchmark reference.

## Frozen Model V2 refit policy

For each of the three tasks, Phase 5D:

1. reads the exact task-specific winner frozen by Phase 5C;
2. applies its frozen predictor/preprocessing rule using only 1970–2018 rows;
3. fits the frozen HGB configuration once on all 11,299 development films;
4. predicts the 1,881 2019–2023 historical-benchmark films;
5. records all task metrics, per-class metrics, predictions, preprocessing realization, and warnings.

Exactly three pooled V2 fits are required. If Phase 5C had selected M4 for a task, release-regime expert fits are permitted only under the already-frozen support rules; no benchmark performance can influence whether an expert is eligible.

### P3 / M3 realization

If an M3 redundancy-controlled model is selected, its base-feature pruning is not recomputed from benchmark outcomes. Phase 5D reuses the Phase 5B **full 1970–2018 target-blind redundancy selection**. Any interaction-term pruning is computed only from the full 1970–2018 training predictors under the frozen 0.90 redundancy rule.

### High-cardinality and interaction preprocessing

Rare-category grouping and interaction vocabularies remain training-only. Levels absent or insufficiently supported in 1970–2018 are mapped by the frozen Phase 5C policy when 2019–2023 is transformed.

## Paired historical comparison

The V1 and V2 predictions are joined one-to-one by film for each task. Each task must contain exactly 1,881 paired films.

Primary comparisons are:

- reception direction: macro F1;
- continuous score gap: MAE;
- polarization: balanced accuracy.

A positive `improvement_positive_delta` always means V2 is better:

- classification: `V2 metric − V1 metric`;
- regression: `V1 MAE − V2 MAE`.

Each comparison receives a 1,000-replicate film-level paired bootstrap 95% interval.

The benchmark is also summarized separately for release years 2019, 2020, 2021, 2022, and 2023.

## Development-to-benchmark transport audit

Phase 5D places the Phase 5C development improvement next to the Phase 5D historical-benchmark improvement for every task. This identifies whether the sign and magnitude of the V2 gain transported to the already-exposed later period.

This table is interpretive only. A negative or disappointing benchmark result **cannot** reopen Phase 5C candidate selection.

## Paired prediction changes

For classification tasks Phase 5D counts:

- both models correct;
- V1 only correct;
- V2 only correct;
- both models wrong;
- net correctness gain/loss.

For regression it records film-level absolute-error wins/losses, the share of films improved by V2, and mean/median per-film error improvement.

## Figures

Six benchmark figures are generated:

- overall V1 versus V2 primary metric for each of the three tasks;
- annual 2019–2023 V1 versus V2 primary metric for each task.

Every figure is explicitly registered as using the previously exposed historical benchmark and as ineligible to influence model selection.

## Post-benchmark lock

After results are generated, Phase 5D writes a lock record containing the exact SHA-256 of the Phase 5C frozen specification and an unchanged copy of the selected task specifications.

The following are prohibited after benchmark viewing:

- candidate reselection;
- hyperparameter retuning;
- predictor-family changes;
- interaction-family changes;
- threshold tuning;
- calibration changes intended to redefine V2;
- reinterpreting 2019–2023 as a new independent test.

A genuinely new independent V2 test claim still requires prospective data unavailable to the V2 development process.

## Reception & Divisiveness Atlas

The actor/genre/writer/director/production-company Reception & Divisiveness Atlas remains unexecuted in Phase 5D. It is reserved for Phase 5E-R after the predictive model is frozen and benchmarked.

## Canonical commands

```powershell
python -m pytest -q
python scripts/verify_phase5a_v01_outputs.py
python scripts/verify_phase5b_v01_outputs.py
python scripts/verify_phase5c_v01_outputs.py
python scripts/build_phase5d_historical_benchmark_v01.py
python scripts/verify_phase5d_v01_outputs.py
```

A successful Phase 5D run authorizes the definitive Phase 5E reporting package and Phase 5E-R Reception & Divisiveness Atlas. It does **not** authorize another round of predictive tuning.
