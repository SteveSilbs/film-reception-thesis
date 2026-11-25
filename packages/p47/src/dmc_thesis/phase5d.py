from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error

from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import (
    TASK_SPECS,
    ModelConfig,
    _evaluate_predictions,
    _pipeline_for_config,
    _transformed_feature_count,
)
from .phase5a import PHASE5A_EXPECTED_DEVELOPMENT_ROWS
from .phase5b import feature_lists_v01
from .phase5c import (
    PHASE5C_EXPERT_MIN_ROWS_PER_CLASS,
    PHASE5C_EXPERT_MIN_TRAINING_ROWS,
    SELECTION_CANDIDATES,
    _clean_category,
    _eligible_release_experts,
    _prediction_records,
    _predict_and_score,
    _task_targets,
    prepare_candidate_frames_v01,
)

PHASE5D_V01_VERSION = "paired_previously_exposed_historical_benchmark_v0.1"
PHASE5D_EXPECTED_TOTAL_ROWS = 13_180
PHASE5D_EXPECTED_DEVELOPMENT_ROWS = 11_299
PHASE5D_EXPECTED_BENCHMARK_ROWS = 1_881
PHASE5D_BOOTSTRAP_REPLICATES = 1000
PHASE5D_RANDOM_SEED = 751
HISTORICAL_BENCHMARK_LABEL = "previously_exposed_post_primary_historical_benchmark"


@dataclass(frozen=True)
class FrozenV2Config:
    task_id: str
    candidate_id: str
    predictor_set_id: str
    config: ModelConfig


def _parse_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.casefold()
    invalid = ~normalized.isin({"true", "false", "1", "0", "yes", "no"})
    if invalid.any():
        bad = sorted(set(normalized.loc[invalid]))[:10]
        raise ValueError(f"Cannot coerce boolean values: {bad}")
    return normalized.isin({"true", "1", "yes"})


def validate_phase5d_handoff_v01(
    *,
    phase5c_summary: dict,
    phase5c_compliance: dict,
    frozen_v2: dict,
    phase2c_summary: dict,
    phase2c_compliance: dict,
) -> None:
    """Enforce the post-selection, no-retuning boundary before opening 2019-2023."""
    if int(phase5c_summary.get("historical_benchmark_2019_2023_rows_materialized", -1)) != 0:
        raise ValueError("Phase 5D requires Phase 5C to have materialized zero 2019-2023 rows")
    if bool(phase5c_summary.get("historical_benchmark_2019_2023_used_for_selection")):
        raise ValueError("Phase 5D cannot proceed if 2019-2023 influenced V2 selection")
    if not bool(phase5c_summary.get("model_v2_candidate_selection_performed")):
        raise ValueError("Phase 5D requires completed Phase 5C candidate selection")
    if not bool(phase5c_summary.get("v2_specification_frozen")):
        raise ValueError("Phase 5D requires a frozen Model V2 specification")
    if bool(phase5c_summary.get("retuning_after_phase5d_historical_benchmark_allowed")):
        raise ValueError("Phase 5D handoff improperly allows post-benchmark retuning")
    if not bool(phase5c_compliance.get("v2_specification_frozen_before_phase5d")):
        raise ValueError("Phase 5C compliance does not certify a pre-Phase5D V2 freeze")
    if not bool(phase5c_compliance.get("candidate_selection_uses_only_1970_2018")):
        raise ValueError("Phase 5C compliance does not certify development-only selection")
    if bool(phase5c_compliance.get("reception_atlas_executed")):
        raise ValueError("Reception Atlas must not have influenced V2 selection")

    if frozen_v2.get("status") != "model_v2_task_specific_specifications_frozen_before_historical_benchmark":
        raise ValueError("Phase 5D requires the canonical frozen Phase 5C V2 specification")
    if bool(frozen_v2.get("historical_benchmark_viewed_for_phase5c_selection")):
        raise ValueError("Frozen V2 specification reports forbidden benchmark viewing")
    if bool(frozen_v2.get("retuning_after_phase5d_historical_benchmark_allowed")):
        raise ValueError("Frozen V2 specification improperly allows retuning after Phase 5D")
    specs = frozen_v2.get("selected_specifications")
    if not isinstance(specs, dict) or set(specs) != set(TASK_SPECS):
        raise ValueError("Phase 5D requires exactly one frozen V2 specification for each task")
    for task_id, spec in specs.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Malformed frozen V2 specification for {task_id}")
        if str(spec.get("candidate_id")) not in SELECTION_CANDIDATES:
            raise ValueError(f"Frozen V2 candidate is not selection-eligible: {task_id}")
        if str(spec.get("model_id")) != "hist_gradient_boosting":
            raise ValueError(f"Phase 5D expected frozen HGB V2 specification for {task_id}")
        if bool(spec.get("historical_2019_2023_benchmark_viewed")):
            raise ValueError(f"Frozen V2 task specification already reports benchmark viewing: {task_id}")

    if not bool(phase2c_summary.get("primary_test_consumed")):
        raise ValueError("Phase 5D requires the already-consumed canonical Phase 2C historical reference")
    if int(phase2c_summary.get("final_test_rows_used", -1)) != PHASE5D_EXPECTED_BENCHMARK_ROWS:
        raise ValueError("Phase 2C historical reference does not contain the expected 1,881 benchmark films")
    if int(phase2c_summary.get("development_rows_used_for_refit", -1)) != PHASE5D_EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError("Phase 2C historical reference does not use the expected 11,299 development films")
    if not bool(phase2c_compliance.get("primary_test_consumed")):
        raise ValueError("Phase 2C compliance does not certify primary-test consumption")


def frozen_v2_configs_v01(frozen_v2: dict) -> dict[str, FrozenV2Config]:
    specs = frozen_v2.get("selected_specifications", {})
    if set(specs) != set(TASK_SPECS):
        raise ValueError("Frozen V2 specification must contain exactly the three canonical tasks")
    out: dict[str, FrozenV2Config] = {}
    for task_id in TASK_SPECS:
        spec = specs[task_id]
        candidate_id = str(spec["candidate_id"])
        if candidate_id not in SELECTION_CANDIDATES:
            raise ValueError(f"Unknown frozen V2 candidate: {candidate_id}")
        params = dict(spec.get("params", {}))
        out[task_id] = FrozenV2Config(
            task_id=task_id,
            candidate_id=candidate_id,
            predictor_set_id=str(spec.get("predictor_set_id", "")),
            config=ModelConfig(
                task_id=task_id,
                model_id="hist_gradient_boosting",
                config_id=str(spec["config_id"]),
                params=params,
            ),
        )
    return out


def build_phase5d_development_benchmark_frames_v01(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct the frozen 1970-2018 refit and 2019-2023 historical benchmark frames."""
    core, secondary, expanded = feature_lists_v01(registry)
    if (len(core), len(secondary), len(expanded)) != (37, 27, 64):
        raise ValueError("Phase 5D requires exactly 37 core + 27 secondary predictors")
    required_features = {"film_id", "imdb_id", "release_year_us", *expanded}
    required_assignments = {"film_id", "split", "release_year_us"}
    required_outcomes = {
        "film_id", "critic_score", "audience_score", "score_gap",
        "gap_direction_class", "is_polarized",
    }
    for frame, required, label in [
        (features, required_features, "feature candidates"),
        (assignments, required_assignments, "split assignments"),
        (outcomes, required_outcomes, "outcomes"),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Phase 5D {label} missing columns: {sorted(missing)}")
        if frame["film_id"].duplicated().any():
            raise ValueError(f"Phase 5D {label} contains duplicate film_id rows")

    if len(features) != PHASE5D_EXPECTED_TOTAL_ROWS or len(assignments) != PHASE5D_EXPECTED_TOTAL_ROWS or len(outcomes) != PHASE5D_EXPECTED_TOTAL_ROWS:
        raise ValueError(
            "Phase 5D requires the canonical 13,180-row corpus handoffs; "
            f"features={len(features)}, assignments={len(assignments)}, outcomes={len(outcomes)}"
        )
    split_counts = assignments["split"].astype(str).value_counts().to_dict()
    if split_counts != {"train": 9002, "validation": 2297, "test": 1881}:
        raise ValueError(f"Phase 5D frozen split counts changed: {split_counts}")

    split = assignments[["film_id", "split", "release_year_us"]].rename(
        columns={"release_year_us": "assignment_release_year_us"}
    )
    merged = features.merge(split, on="film_id", how="inner", validate="one_to_one")
    merged = merged.merge(outcomes[list(required_outcomes)], on="film_id", how="inner", validate="one_to_one")
    if len(merged) != PHASE5D_EXPECTED_TOTAL_ROWS:
        raise ValueError("Phase 5D full-corpus joins did not preserve all films")

    feature_year = pd.to_numeric(merged["release_year_us"], errors="raise")
    split_year = pd.to_numeric(merged["assignment_release_year_us"], errors="raise")
    if not feature_year.eq(split_year).all():
        raise ValueError("Phase 5D feature and assignment release years disagree")
    merged = merged.drop(columns=["assignment_release_year_us"])
    if merged[["critic_score", "audience_score", "score_gap", "gap_direction_class", "is_polarized"]].isna().any().any():
        raise ValueError("Phase 5D benchmark handoff contains missing outcomes")

    development = merged.loc[merged["split"].isin(["train", "validation"])].copy()
    benchmark = merged.loc[merged["split"].eq("test")].copy()
    if len(development) != PHASE5D_EXPECTED_DEVELOPMENT_ROWS or len(benchmark) != PHASE5D_EXPECTED_BENCHMARK_ROWS:
        raise ValueError("Phase 5D development/benchmark row counts differ from the frozen split")
    dev_year = pd.to_numeric(development["release_year_us"], errors="raise")
    bench_year = pd.to_numeric(benchmark["release_year_us"], errors="raise")
    if not dev_year.between(1970, 2018, inclusive="both").all() or dev_year.max() != 2018:
        raise ValueError("Phase 5D development frame escaped 1970-2018")
    if not bench_year.between(2019, 2023, inclusive="both").all() or set(bench_year.unique()) != {2019, 2020, 2021, 2022, 2023}:
        raise ValueError("Phase 5D historical benchmark escaped 2019-2023")
    if development["film_id"].isin(benchmark["film_id"]).any():
        raise AssertionError("Phase 5D development/benchmark overlap")
    if set(development["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 5D development frame lacks a primary class")
    if set(benchmark["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 5D benchmark frame lacks a primary class")
    return (
        development.sort_values(["release_year_us", "film_id"], kind="stable").reset_index(drop=True),
        benchmark.sort_values(["release_year_us", "film_id"], kind="stable").reset_index(drop=True),
    )


def full_development_p3_base_selection_v01(selection: pd.DataFrame) -> list[str]:
    required = {"feature", "selected"}
    if required - set(selection.columns):
        raise ValueError("Phase 5B full-development redundancy selection lacks feature/selected")
    if len(selection) != 64 or selection["feature"].astype(str).nunique() != 64:
        raise ValueError("Phase 5D expected exactly 64 rows in the Phase 5B full-development redundancy selection")
    selected = _parse_bool_series(selection["selected"])
    retained = selection.loc[selected, "feature"].astype(str).tolist()
    if not retained:
        raise ValueError("Phase 5D full-development P3 redundancy selection retained zero predictors")
    return retained


def run_frozen_v2_historical_benchmark_v01(
    development: pd.DataFrame,
    benchmark: pd.DataFrame,
    registry: pd.DataFrame,
    frozen_v2: dict,
    *,
    p3_base_retained: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Fit each frozen V2 task specification once on 1970-2018 and score 2019-2023."""
    configs = frozen_v2_configs_v01(frozen_v2)
    dev_year = pd.to_numeric(development["release_year_us"], errors="raise")
    bench_year = pd.to_numeric(benchmark["release_year_us"], errors="raise")
    if dev_year.max() > 2018 or bench_year.min() < 2019 or bench_year.max() > 2023:
        raise ValueError("Phase 5D benchmark runner received rows outside the frozen chronology")

    score_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    counts = {"v2_pooled_fits": 0, "v2_m4_expert_fits": 0, "v1_refits": 0}

    for task_id in TASK_SPECS:
        frozen = configs[task_id]
        candidate_id = frozen.candidate_id
        if candidate_id == "M3_redundancy_controlled_hgb" and p3_base_retained is None:
            raise ValueError("Phase 5D selected M3 but no frozen Phase 5B full-development base selection was supplied")
        prepared = prepare_candidate_frames_v01(
            development,
            benchmark,
            registry,
            candidate_id,
            p3_base_retained=p3_base_retained if candidate_id == "M3_redundancy_controlled_hgb" else None,
        )
        y_fit = _task_targets(development, task_id)
        y_eval = _task_targets(benchmark, task_id)
        model = _pipeline_for_config(frozen.config, prepared.roles)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(prepared.x_fit, y_fit)
        counts["v2_pooled_fits"] += 1
        for w in caught:
            warning_rows.append({
                "candidate_id": candidate_id,
                "task_id": task_id,
                "config_id": frozen.config.config_id,
                "fit_scope": "pooled_1970_2018",
                "warning_category": w.category.__name__,
                "warning_message": str(w.message),
                "is_convergence_warning": issubclass(w.category, ConvergenceWarning),
            })

        pred, probability, _ = _predict_and_score(model, task_id, prepared.x_eval, y_eval)
        pred = np.asarray(pred).copy()
        if probability is not None:
            probability = np.asarray(probability).copy()
        expert_fit_count = 0

        if candidate_id == "M4_release_regime_experts_hgb":
            eligibility = _eligible_release_experts(development, task_id)
            fit_regime = _clean_category(development["tmdb_release_pattern"])
            eval_regime = _clean_category(benchmark["tmdb_release_pattern"])
            for regime, eligible in eligibility.items():
                train_rows = int(fit_regime.eq(regime).sum())
                eval_rows = int(eval_regime.eq(regime).sum())
                expert_performed = bool(eligible and eval_rows > 0)
                support_rows.append({
                    "task_id": task_id,
                    "candidate_id": candidate_id,
                    "config_id": frozen.config.config_id,
                    "release_regime": regime,
                    "training_rows": train_rows,
                    "benchmark_rows": eval_rows,
                    "expert_eligible": bool(eligible),
                    "expert_fit_performed": expert_performed,
                    "minimum_training_rows_rule": PHASE5C_EXPERT_MIN_TRAINING_ROWS,
                    "classification_min_rows_per_class_rule": PHASE5C_EXPERT_MIN_ROWS_PER_CLASS,
                })
                if not expert_performed:
                    continue
                tr_sub = development.loc[fit_regime.eq(regime)].copy()
                ev_sub = benchmark.loc[eval_regime.eq(regime)].copy()
                expert_prepared = prepare_candidate_frames_v01(tr_sub, ev_sub, registry, candidate_id)
                expert_model = _pipeline_for_config(frozen.config, expert_prepared.roles)
                y_tr_sub = _task_targets(tr_sub, task_id)
                y_ev_sub = _task_targets(ev_sub, task_id)
                with warnings.catch_warnings(record=True) as caught_expert:
                    warnings.simplefilter("always")
                    expert_model.fit(expert_prepared.x_fit, y_tr_sub)
                counts["v2_m4_expert_fits"] += 1
                expert_fit_count += 1
                for w in caught_expert:
                    warning_rows.append({
                        "candidate_id": candidate_id,
                        "task_id": task_id,
                        "config_id": frozen.config.config_id,
                        "fit_scope": f"release_regime_expert:{regime}",
                        "warning_category": w.category.__name__,
                        "warning_message": str(w.message),
                        "is_convergence_warning": issubclass(w.category, ConvergenceWarning),
                    })
                ex_pred, ex_prob, _ = _predict_and_score(expert_model, task_id, expert_prepared.x_eval, y_ev_sub)
                positions = np.flatnonzero(eval_regime.eq(regime).to_numpy())
                pred[positions] = ex_pred
                if probability is not None and ex_prob is not None:
                    probability[positions] = ex_prob

        metrics, per_class = _evaluate_predictions(task_id, y_eval, pred, probability)
        primary = str(TASK_SPECS[task_id]["primary_metric"])
        score_rows.append({
            "task_id": task_id,
            "candidate_id": candidate_id,
            "predictor_set_id": frozen.predictor_set_id,
            "model_id": "hist_gradient_boosting",
            "config_id": frozen.config.config_id,
            "params_json": json.dumps(frozen.config.params, sort_keys=True, separators=(",", ":")),
            "fit_years": "1970-2018",
            "evaluation_years": "2019-2023",
            "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
            "fit_rows": int(len(development)),
            "evaluation_rows": int(len(benchmark)),
            "primary_metric_name": primary,
            "primary_metric_value": float(metrics[primary]),
            "retained_feature_count": int(len(prepared.retained_features)),
            "interaction_feature_count": int(len(prepared.interaction_features)),
            "transformed_feature_count": _transformed_feature_count(model),
            "m4_expert_fits_used": int(expert_fit_count),
            **{k: float(v) for k, v in metrics.items()},
        })
        for row in per_class:
            class_rows.append({
                "task_id": task_id,
                "candidate_id": candidate_id,
                "config_id": frozen.config.config_id,
                "evaluation_years": "2019-2023",
                "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
                **row,
            })
        prediction_rows.extend(_prediction_records(
            benchmark,
            benchmark.index,
            task_id=task_id,
            candidate_id=candidate_id,
            config_id=frozen.config.config_id,
            fold_id="historical_benchmark_2019_2023",
            y_eval=y_eval,
            pred=pred,
            probability=probability,
        ))

    scores = pd.DataFrame(score_rows).sort_values("task_id", kind="stable").reset_index(drop=True)
    classes = pd.DataFrame(class_rows).sort_values(["task_id", "class_label"], kind="stable").reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows).sort_values(["task_id", "release_year_us", "film_id"], kind="stable").reset_index(drop=True)
    warn = pd.DataFrame(warning_rows, columns=[
        "candidate_id", "task_id", "config_id", "fit_scope",
        "warning_category", "warning_message", "is_convergence_warning",
    ])
    support = pd.DataFrame(support_rows, columns=[
        "task_id", "candidate_id", "config_id", "release_regime", "training_rows", "benchmark_rows",
        "expert_eligible", "expert_fit_performed", "minimum_training_rows_rule",
        "classification_min_rows_per_class_rule",
    ])
    retained_rows = []
    for task_id in TASK_SPECS:
        frozen = configs[task_id]
        prepared = prepare_candidate_frames_v01(
            development, benchmark, registry, frozen.candidate_id,
            p3_base_retained=p3_base_retained if frozen.candidate_id == "M3_redundancy_controlled_hgb" else None,
        )
        retained_rows.append({
            "task_id": task_id,
            "candidate_id": frozen.candidate_id,
            "config_id": frozen.config.config_id,
            "retained_feature_count": len(prepared.retained_features),
            "interaction_feature_count": len(prepared.interaction_features),
            "retained_features": "|".join(prepared.retained_features),
            "dropped_features": "|".join(prepared.dropped_features),
        })
    retained = pd.DataFrame(retained_rows).sort_values("task_id", kind="stable").reset_index(drop=True)
    return scores, classes, predictions, warn, support, retained, counts


def canonical_phase2c_v1_predictions_v01(phase2c_predictions: pd.DataFrame) -> pd.DataFrame:
    """Normalize the immutable official Phase 2C V1 predictions to the Phase 5D schema."""
    required = {
        "film_id", "imdb_id", "release_year_us", "task_id", "model_id", "config_id",
        "actual_gap_direction", "predicted_gap_direction", "actual_score_gap", "predicted_score_gap",
        "actual_is_polarized", "predicted_is_polarized", "prob_critic_higher",
        "prob_similar_reception", "prob_audience_higher", "prob_polarized",
    }
    missing = required - set(phase2c_predictions.columns)
    if missing:
        raise ValueError(f"Phase 2C canonical predictions missing columns: {sorted(missing)}")
    if len(phase2c_predictions) != PHASE5D_EXPECTED_BENCHMARK_ROWS * len(TASK_SPECS):
        raise ValueError("Phase 5D expected exactly 3 x 1,881 canonical Phase 2C prediction rows")
    rows: list[dict[str, object]] = []
    for row in phase2c_predictions.itertuples(index=False):
        task_id = str(row.task_id)
        if task_id not in TASK_SPECS:
            raise ValueError(f"Unexpected Phase 2C task: {task_id}")
        rec: dict[str, object] = {
            "film_id": str(row.film_id),
            "imdb_id": str(row.imdb_id),
            "release_year_us": int(row.release_year_us),
            "fold_id": "historical_benchmark_2019_2023",
            "task_id": task_id,
            "candidate_id": "M0_v1_exact_reference",
            "config_id": str(row.config_id),
        }
        if task_id == "primary_gap_direction_t10":
            rec["actual"] = str(row.actual_gap_direction)
            rec["predicted"] = str(row.predicted_gap_direction)
            rec["correct"] = str(row.actual_gap_direction) == str(row.predicted_gap_direction)
            for label in sorted(PRIMARY_GAP_CLASSES):
                rec[f"prob_{label}"] = float(getattr(row, f"prob_{label}"))
        elif task_id == "secondary_polarization_binary":
            actual = str(row.actual_is_polarized).strip().casefold() == "true"
            predicted = str(row.predicted_is_polarized).strip().casefold() == "true"
            rec["actual"] = str(actual)
            rec["predicted"] = str(predicted)
            rec["correct"] = bool(actual == predicted)
            rec["positive_probability"] = float(row.prob_polarized)
        else:
            actual = float(row.actual_score_gap)
            predicted = float(row.predicted_score_gap)
            rec["actual"] = actual
            rec["predicted"] = predicted
            rec["signed_error"] = predicted - actual
            rec["absolute_error"] = abs(predicted - actual)
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(["task_id", "release_year_us", "film_id"], kind="stable").reset_index(drop=True)
    if out.groupby("task_id")["film_id"].nunique().ne(PHASE5D_EXPECTED_BENCHMARK_ROWS).any():
        raise ValueError("Canonical Phase 2C V1 prediction normalization lost benchmark films")
    years = pd.to_numeric(out["release_year_us"], errors="raise")
    if not years.between(2019, 2023, inclusive="both").all():
        raise ValueError("Canonical Phase 2C V1 predictions escaped 2019-2023")
    return out


def _metric_from_generic_predictions(task_id: str, frame: pd.DataFrame) -> float:
    if task_id == "secondary_score_gap_regression":
        return float(mean_absolute_error(pd.to_numeric(frame["actual"]), pd.to_numeric(frame["predicted"])))
    if task_id == "primary_gap_direction_t10":
        return float(f1_score(
            frame["actual"].astype(str), frame["predicted"].astype(str),
            labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0,
        ))
    actual = _parse_bool_series(frame["actual"])
    predicted = _parse_bool_series(frame["predicted"])
    return float(balanced_accuracy_score(actual, predicted))


def validate_canonical_v1_reference_v01(
    canonical_v1_predictions: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Verify V1 benchmark metrics/actuals reproduce the immutable Phase 2C outputs."""
    if len(phase2c_scores) != 3 or phase2c_scores["task_id"].nunique() != 3:
        raise ValueError("Phase 5D expected exactly three canonical Phase 2C score rows")
    bench_ids = set(benchmark["film_id"].astype(str))
    rows: list[dict[str, object]] = []
    for task_id in TASK_SPECS:
        pred = canonical_v1_predictions.loc[canonical_v1_predictions["task_id"].eq(task_id)].copy()
        if set(pred["film_id"].astype(str)) != bench_ids:
            raise ValueError(f"Phase 2C V1 prediction IDs do not match Phase 5D benchmark for {task_id}")
        target = str(TASK_SPECS[task_id]["target"])
        expected = benchmark[["film_id", target]].copy()
        expected["film_id"] = expected["film_id"].astype(str)
        actuals = pred[["film_id", "actual"]].copy()
        actuals["film_id"] = actuals["film_id"].astype(str)
        merged = expected.merge(actuals, on="film_id", validate="one_to_one")
        if task_id == "secondary_score_gap_regression":
            if not np.allclose(pd.to_numeric(merged[target]), pd.to_numeric(merged["actual"]), rtol=0, atol=tolerance):
                raise ValueError("Phase 2C regression actuals differ from Phase 5D benchmark outcomes")
        elif task_id == "secondary_polarization_binary":
            if not _parse_bool_series(merged[target]).reset_index(drop=True).equals(_parse_bool_series(merged["actual"]).reset_index(drop=True)):
                raise ValueError("Phase 2C polarization actuals differ from Phase 5D benchmark outcomes")
        else:
            if not merged[target].astype(str).reset_index(drop=True).equals(merged["actual"].astype(str).reset_index(drop=True)):
                raise ValueError("Phase 2C primary actuals differ from Phase 5D benchmark outcomes")
        recomputed = _metric_from_generic_predictions(task_id, pred)
        official_row = phase2c_scores.loc[phase2c_scores["task_id"].eq(task_id)]
        if len(official_row) != 1:
            raise ValueError(f"Missing canonical Phase 2C score row for {task_id}")
        official = float(official_row.iloc[0]["primary_metric_value"])
        if not np.isclose(recomputed, official, rtol=0, atol=tolerance):
            raise ValueError(
                f"Canonical Phase 2C V1 metric replay mismatch for {task_id}: "
                f"official={official}, recomputed={recomputed}"
            )
        rows.append({
            "task_id": task_id,
            "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
            "official_phase2c_primary_metric": official,
            "recomputed_from_phase2c_predictions": recomputed,
            "absolute_difference": abs(official - recomputed),
            "benchmark_rows": len(pred),
            "v1_refit_performed_in_phase5d": False,
        })
    return pd.DataFrame(rows).sort_values("task_id", kind="stable").reset_index(drop=True)


def paired_historical_comparison_v01(
    canonical_v1_predictions: pd.DataFrame,
    v2_predictions: pd.DataFrame,
    frozen_v2: dict,
    *,
    bootstrap_replicates: int = PHASE5D_BOOTSTRAP_REPLICATES,
    seed: int = PHASE5D_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Paired film-level V1/V2 benchmark comparison; positive deltas always favor V2."""
    rng = np.random.default_rng(seed)
    specs = frozen_v2_configs_v01(frozen_v2)
    overall_rows: list[dict[str, object]] = []
    annual_rows: list[dict[str, object]] = []
    change_rows: list[dict[str, object]] = []

    for task_id in TASK_SPECS:
        v1 = canonical_v1_predictions.loc[canonical_v1_predictions["task_id"].eq(task_id)].copy()
        v2 = v2_predictions.loc[v2_predictions["task_id"].eq(task_id)].copy()
        key = ["film_id", "release_year_us"]
        merged = v1.merge(v2, on=key, suffixes=("_v1", "_v2"), validate="one_to_one")
        if len(merged) != PHASE5D_EXPECTED_BENCHMARK_ROWS or len(merged) != len(v1) or len(merged) != len(v2):
            raise ValueError(f"Phase 5D paired benchmark mismatch for {task_id}")
        if task_id == "secondary_score_gap_regression":
            if not np.allclose(pd.to_numeric(merged["actual_v1"]), pd.to_numeric(merged["actual_v2"]), rtol=0, atol=1e-10):
                raise ValueError("V1/V2 regression actuals differ on the benchmark")
        elif task_id == "secondary_polarization_binary":
            if not _parse_bool_series(merged["actual_v1"]).reset_index(drop=True).equals(_parse_bool_series(merged["actual_v2"]).reset_index(drop=True)):
                raise ValueError("V1/V2 polarization actuals differ on the benchmark")
        else:
            if not merged["actual_v1"].astype(str).reset_index(drop=True).equals(merged["actual_v2"].astype(str).reset_index(drop=True)):
                raise ValueError("V1/V2 primary actuals differ on the benchmark")

        def metric(suffix: str, rows: pd.DataFrame) -> float:
            compact = pd.DataFrame({"actual": rows[f"actual_{suffix}"], "predicted": rows[f"predicted_{suffix}"]})
            return _metric_from_generic_predictions(task_id, compact)

        v1_metric = metric("v1", merged)
        v2_metric = metric("v2", merged)
        raw_delta = v2_metric - v1_metric
        improvement = (v1_metric - v2_metric) if task_id == "secondary_score_gap_regression" else raw_delta
        boot: list[float] = []
        n = len(merged)
        for _ in range(int(bootstrap_replicates)):
            idx = rng.integers(0, n, size=n)
            sample = merged.iloc[idx]
            b1 = metric("v1", sample)
            b2 = metric("v2", sample)
            boot.append((b1 - b2) if task_id == "secondary_score_gap_regression" else (b2 - b1))
        low, high = np.quantile(np.asarray(boot, dtype=float), [0.025, 0.975]) if boot else (np.nan, np.nan)
        overall_rows.append({
            "task_id": task_id,
            "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
            "selected_candidate_id": specs[task_id].candidate_id,
            "selected_config_id": specs[task_id].config.config_id,
            "paired_rows": int(n),
            "v1_primary_metric": float(v1_metric),
            "v2_primary_metric": float(v2_metric),
            "raw_v2_minus_v1_metric": float(raw_delta),
            "improvement_positive_delta": float(improvement),
            "bootstrap_replicates": int(bootstrap_replicates),
            "improvement_ci95_low": float(low),
            "improvement_ci95_high": float(high),
            "ci_excludes_zero": bool(low > 0 or high < 0),
            "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        })

        for year, group in merged.groupby("release_year_us", sort=True):
            m1 = metric("v1", group)
            m2 = metric("v2", group)
            imp = (m1 - m2) if task_id == "secondary_score_gap_regression" else (m2 - m1)
            annual_rows.append({
                "task_id": task_id,
                "release_year_us": int(year),
                "rows": int(len(group)),
                "v1_primary_metric": float(m1),
                "v2_primary_metric": float(m2),
                "improvement_positive_delta": float(imp),
                "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
            })

        if task_id == "secondary_score_gap_regression":
            ae1 = (pd.to_numeric(merged["predicted_v1"]) - pd.to_numeric(merged["actual_v1"])).abs()
            ae2 = (pd.to_numeric(merged["predicted_v2"]) - pd.to_numeric(merged["actual_v2"])).abs()
            delta = ae1 - ae2
            change_rows.append({
                "task_id": task_id,
                "comparison_type": "paired_absolute_error",
                "v2_better_rows": int((delta > 0).sum()),
                "v1_better_rows": int((delta < 0).sum()),
                "tied_rows": int((delta == 0).sum()),
                "v2_better_share": float((delta > 0).mean()),
                "mean_per_film_improvement": float(delta.mean()),
                "median_per_film_improvement": float(delta.median()),
            })
        else:
            c1 = _parse_bool_series(merged["correct_v1"])
            c2 = _parse_bool_series(merged["correct_v2"])
            change_rows.append({
                "task_id": task_id,
                "comparison_type": "paired_correctness_transition",
                "both_correct": int((c1 & c2).sum()),
                "v1_only_correct": int((c1 & ~c2).sum()),
                "v2_only_correct": int((~c1 & c2).sum()),
                "both_wrong": int((~c1 & ~c2).sum()),
                "net_correctness_gain_rows": int((~c1 & c2).sum() - (c1 & ~c2).sum()),
            })

    return (
        pd.DataFrame(overall_rows).sort_values("task_id", kind="stable").reset_index(drop=True),
        pd.DataFrame(annual_rows).sort_values(["task_id", "release_year_us"], kind="stable").reset_index(drop=True),
        pd.DataFrame(change_rows).sort_values("task_id", kind="stable").reset_index(drop=True),
    )


def classification_confusion_comparison_v01(
    canonical_v1_predictions: pd.DataFrame,
    v2_predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_id, labels in [
        ("primary_gap_direction_t10", list(PRIMARY_GAP_CLASSES)),
        ("secondary_polarization_binary", ["False", "True"]),
    ]:
        for model_label, frame in [
            ("Model_V1_Phase2C_canonical", canonical_v1_predictions),
            ("Model_V2_Phase5D_frozen", v2_predictions),
        ]:
            work = frame.loc[frame["task_id"].eq(task_id)].copy()
            actual = work["actual"].astype(str)
            predicted = work["predicted"].astype(str)
            if task_id == "secondary_polarization_binary":
                actual = _parse_bool_series(work["actual"]).astype(str)
                predicted = _parse_bool_series(work["predicted"]).astype(str)
            for a in labels:
                for p in labels:
                    rows.append({
                        "task_id": task_id,
                        "model_reference": model_label,
                        "actual_class": a,
                        "predicted_class": p,
                        "count": int((actual.eq(a) & predicted.eq(p)).sum()),
                    })
    return pd.DataFrame(rows)


def phase5d_protocol_v01() -> dict:
    return {
        "phase": PHASE5D_V01_VERSION,
        "analysis_status": "one_time_paired_historical_benchmark_after_model_v2_freeze",
        "development_period": "1970-2018",
        "development_rows": PHASE5D_EXPECTED_DEVELOPMENT_ROWS,
        "historical_benchmark_period": "2019-2023",
        "historical_benchmark_rows": PHASE5D_EXPECTED_BENCHMARK_ROWS,
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "v1_reference": "immutable_canonical_Phase2C_predictions_no_Phase5D_refit",
        "v1_refits_in_phase5d": 0,
        "v2_refit_policy": "fit_each_frozen_task_specific_Phase5C_specification_on_1970_2018_once_then_score_2019_2023",
        "v2_pooled_fits_expected": 3,
        "m4_expert_fit_policy": "only_if_selected_and_frozen_Phase5C_support_rules_are_met_on_1970_2018",
        "paired_bootstrap_replicates": PHASE5D_BOOTSTRAP_REPLICATES,
        "paired_bootstrap_unit": "film",
        "improvement_sign": "positive_always_means_frozen_Model_V2_better_than_canonical_Model_V1",
        "hyperparameter_search_performed": False,
        "candidate_selection_performed": False,
        "feature_family_selection_performed": False,
        "classification_threshold_tuning_performed": False,
        "probability_calibration_performed": False,
        "post_benchmark_retuning_allowed": False,
        "benchmark_result_may_reopen_phase5c_selection": False,
        "reception_atlas_executed": False,
        "reception_atlas_reserved_phase": "Phase_5E_R",
        "new_independent_test_claim_allowed_from_2019_2023": False,
        "new_independent_test_claim_requires_prospective_data": True,
        "next_stage": "Phase_5E_definitive_analysis_package_and_Phase_5E_R_reception_atlas",
    }
