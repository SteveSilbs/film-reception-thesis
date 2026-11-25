from __future__ import annotations

import json
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import (
    ModelConfig,
    TASK_SPECS,
    _binary_positive_probability,
    _coerce_predictors,
    _evaluate_predictions,
    _json_params,
    _multiclass_probability_matrix,
    _pipeline_for_config,
    _require_unique_film_ids,
    _transformed_feature_count,
    core_feature_roles_v01,
)

PHASE2C_V01_VERSION = "one_time_final_evaluation_2019_2023_v0.1"
PHASE2C_V01_EXPECTED_ROWS = 13_180
PHASE2C_V01_EXPECTED_DEVELOPMENT_ROWS = 11_299
PHASE2C_V01_EXPECTED_TEST_ROWS = 1_881
PHASE2C_V01_CORE_FEATURE_COUNT = 37

EXPECTED_TASKS = tuple(sorted(TASK_SPECS))


def _parse_params(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return dict(value)
    payload = json.loads(str(value))
    if not isinstance(payload, dict):
        raise ValueError("Phase 2C model parameters must decode to a JSON object")
    return payload


def frozen_phase2b_final_configs_v01(final_specs: dict[str, object]) -> list[ModelConfig]:
    """Reconstruct the three model specifications frozen by Phase 2B.

    This function intentionally refuses a Phase 2B specification that claims the
    final test was already evaluated or permits post-validation retuning.
    """
    if final_specs.get("status") != "final_model_families_frozen_before_final_test":
        raise ValueError("Phase 2C requires Phase 2B final specifications frozen before the final test")
    if bool(final_specs.get("final_test_evaluated")):
        raise ValueError("Phase 2C found evidence that the final test was already evaluated")
    expected_policy = "refit_each_selected_specification_on_1970_2018_then_evaluate_2019_2023_once"
    if final_specs.get("phase2c_refit_policy") != expected_policy:
        raise ValueError("Phase 2C refit policy differs from the Phase 2B freeze")

    forbidden_permissions = {
        "hyperparameter_retuning_after_validation_allowed": final_specs.get(
            "hyperparameter_retuning_after_validation_allowed"
        ),
        "feature_changes_after_validation_allowed": final_specs.get("feature_changes_after_validation_allowed"),
        "threshold_tuning_after_validation_allowed": final_specs.get("threshold_tuning_after_validation_allowed"),
        "probability_calibration_after_validation_allowed_before_primary_test": final_specs.get(
            "probability_calibration_after_validation_allowed_before_primary_test"
        ),
    }
    if any(bool(v) for v in forbidden_permissions.values()):
        raise ValueError(f"Phase 2C found forbidden pre-test permissions: {forbidden_permissions}")

    specs = final_specs.get("selected_specifications")
    if not isinstance(specs, dict) or set(specs) != set(EXPECTED_TASKS):
        observed = [] if not isinstance(specs, dict) else sorted(specs)
        raise ValueError(f"Phase 2C requires exactly the three frozen tasks; observed={observed}")

    configs: list[ModelConfig] = []
    for task_id in EXPECTED_TASKS:
        spec = specs[task_id]
        if not isinstance(spec, dict):
            raise ValueError(f"Phase 2C malformed frozen specification for {task_id}")
        model_id = str(spec.get("model_id", ""))
        config_id = str(spec.get("config_id", ""))
        if not model_id or not config_id:
            raise ValueError(f"Phase 2C missing model/config ID for {task_id}")
        primary_metric = str(spec.get("primary_metric", ""))
        if primary_metric != str(TASK_SPECS[task_id]["primary_metric"]):
            raise ValueError(f"Phase 2C primary metric for {task_id} differs from the frozen task definition")
        configs.append(
            ModelConfig(
                task_id=task_id,
                model_id=model_id,
                config_id=config_id,
                params=_parse_params(spec.get("params", {})),
            )
        )
    return configs


def frozen_final_spec_table_v01(final_specs: dict[str, object]) -> pd.DataFrame:
    configs = frozen_phase2b_final_configs_v01(final_specs)
    specs = final_specs["selected_specifications"]
    rows = []
    for config in configs:
        upstream = specs[config.task_id]
        rows.append({
            "task_id": config.task_id,
            "model_id": config.model_id,
            "config_id": config.config_id,
            "params_json": _json_params(config.params),
            "primary_metric_name": TASK_SPECS[config.task_id]["primary_metric"],
            "phase2b_validation_primary_metric": float(upstream["validation_2015_2018_primary_metric"]),
            "source": "Phase_2B_v0.1_final_model_specifications",
            "specification_changed_in_phase2c": False,
        })
    return pd.DataFrame(rows).sort_values("task_id", kind="stable").reset_index(drop=True)


def build_phase2c_development_test_frames_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 1970-2018 refit frame and sealed 2019-2023 final-test frame."""
    for frame, label in [
        (core, "Phase 1B core matrix"),
        (assignments, "Phase 1C split assignments"),
        (outcomes, "Phase 1C outcomes"),
    ]:
        _require_unique_film_ids(frame, label)

    required_assignment = {"film_id", "split", "release_year_us", "release_date_us"}
    missing_assignment = required_assignment - set(assignments.columns)
    if missing_assignment:
        raise ValueError(f"Phase 2C assignments missing columns: {sorted(missing_assignment)}")
    required_outcomes = {"film_id", "gap_direction_class", "score_gap", "is_polarized"}
    missing_outcomes = required_outcomes - set(outcomes.columns)
    if missing_outcomes:
        raise ValueError(f"Phase 2C outcomes missing columns: {sorted(missing_outcomes)}")
    if "imdb_id" not in core.columns:
        raise ValueError("Phase 2C core matrix missing imdb_id")

    split_labels = set(assignments["split"].astype(str).unique())
    if split_labels != {"train", "validation", "test"}:
        raise ValueError(f"Phase 2C requires exactly train/validation/test split labels; observed {sorted(split_labels)}")

    split_info = assignments[["film_id", "split", "release_year_us", "release_date_us"]].copy()
    split_info = split_info.rename(columns={"release_year_us": "phase1c_release_year_us"})
    target_info = outcomes[["film_id", "gap_direction_class", "score_gap", "is_polarized"]].copy()

    merged = core.merge(split_info, on="film_id", how="inner", validate="one_to_one")
    merged = merged.merge(target_info, on="film_id", how="inner", validate="one_to_one")
    if len(merged) != len(core):
        raise ValueError("Phase 2C join did not preserve every frozen corpus film")

    core_year = pd.to_numeric(merged["release_year_us"], errors="coerce")
    split_year = pd.to_numeric(merged["phase1c_release_year_us"], errors="coerce")
    if core_year.isna().any() or split_year.isna().any() or not core_year.eq(split_year).all():
        raise ValueError("Phase 2C core release years disagree with frozen Phase 1C chronology")
    merged = merged.drop(columns=["phase1c_release_year_us"])

    if merged[["gap_direction_class", "score_gap", "is_polarized"]].isna().any().any():
        raise ValueError("Phase 2C outcomes contain missing values")

    development = merged.loc[merged["split"].isin(["train", "validation"])].copy()
    test = merged.loc[merged["split"].eq("test")].copy()
    development_years = pd.to_numeric(development["release_year_us"], errors="raise")
    test_years = pd.to_numeric(test["release_year_us"], errors="raise")

    if not development_years.between(1970, 2018, inclusive="both").all():
        raise ValueError("Phase 2C development rows escaped 1970-2018")
    if not test_years.between(2019, 2023, inclusive="both").all():
        raise ValueError("Phase 2C final-test rows escaped 2019-2023")
    if development["film_id"].isin(test["film_id"]).any():
        raise AssertionError("Phase 2C development/final-test overlap")
    if development_years.max() >= test_years.min():
        raise ValueError("Phase 2C chronology is not strictly forward")

    for frame, label in [(development, "development"), (test, "final-test")]:
        if set(frame["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
            raise ValueError(f"Phase 2C {label} period lacks a primary reception class")
        if set(frame["is_polarized"].astype(bool).unique()) != {False, True}:
            raise ValueError(f"Phase 2C {label} period lacks a polarization class")

    sort_cols = ["release_date_us", "film_id"]
    return (
        development.sort_values(sort_cols, kind="stable").reset_index(drop=True),
        test.sort_values(sort_cols, kind="stable").reset_index(drop=True),
    )


def run_one_time_final_test_v01(
    development: pd.DataFrame,
    test: pd.DataFrame,
    core_columns: Iterable[str],
    configs: Iterable[ModelConfig],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Refit each frozen final specification on 1970-2018 and score 2019-2023 once."""
    configs = list(configs)
    if len(configs) != 3 or {c.task_id for c in configs} != set(EXPECTED_TASKS):
        raise ValueError("Phase 2C requires exactly one frozen final specification per task")

    roles = core_feature_roles_v01(core_columns)
    x_development = _coerce_predictors(development, roles)
    x_test = _coerce_predictors(test, roles)

    score_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []

    for config in configs:
        spec = TASK_SPECS[config.task_id]
        target = str(spec["target"])
        y_development = development[target]
        y_test = test[target]
        if spec["problem_type"] == "binary_classification":
            y_development = y_development.astype(bool)
            y_test = y_test.astype(bool)
        elif spec["problem_type"] == "multiclass_classification":
            y_development = y_development.astype(str)
            y_test = y_test.astype(str)

        model = _pipeline_for_config(config, roles)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_development, y_development)
        for warning in caught:
            warning_rows.append({
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "warning_category": warning.category.__name__,
                "warning_message": str(warning.message),
                "is_convergence_warning": issubclass(warning.category, ConvergenceWarning),
            })

        pred = model.predict(x_test)
        probability = None
        if spec["problem_type"] == "multiclass_classification":
            probability = _multiclass_probability_matrix(model, x_test)
        elif spec["problem_type"] == "binary_classification":
            probability = _binary_positive_probability(model, x_test)

        metrics, per_class = _evaluate_predictions(config.task_id, y_test, pred, probability)
        primary_name = str(spec["primary_metric"])
        score = {
            "task_id": config.task_id,
            "model_id": config.model_id,
            "config_id": config.config_id,
            "params_json": _json_params(config.params),
            "fit_years": "1970-2018",
            "evaluation_years": "2019-2023",
            "fit_rows": int(len(development)),
            "evaluation_rows": int(len(test)),
            "primary_metric_name": primary_name,
            "primary_metric_value": float(metrics[primary_name]),
            "transformed_feature_count": _transformed_feature_count(model),
        }
        score.update(metrics)
        score_rows.append(score)

        for row in per_class:
            class_rows.append({
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "evaluation_years": "2019-2023",
                **row,
            })

        y_test_reset = y_test.reset_index(drop=True)
        test_reset = test.reset_index(drop=True)
        for i, film in test_reset.iterrows():
            rec: dict[str, object] = {
                "film_id": film["film_id"],
                "imdb_id": film["imdb_id"],
                "release_year_us": int(film["release_year_us"]),
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "actual_gap_direction": "",
                "predicted_gap_direction": "",
                "actual_score_gap": np.nan,
                "predicted_score_gap": np.nan,
                "actual_is_polarized": "",
                "predicted_is_polarized": "",
                "prob_critic_higher": np.nan,
                "prob_similar_reception": np.nan,
                "prob_audience_higher": np.nan,
                "prob_polarized": np.nan,
            }
            if spec["problem_type"] == "multiclass_classification":
                rec["actual_gap_direction"] = str(y_test_reset.iloc[i])
                rec["predicted_gap_direction"] = str(pred[i])
                for j, label in enumerate(sorted(PRIMARY_GAP_CLASSES)):
                    rec[f"prob_{label}"] = float(probability[i, j])
            elif spec["problem_type"] == "binary_classification":
                rec["actual_is_polarized"] = str(bool(y_test_reset.iloc[i])).lower()
                rec["predicted_is_polarized"] = str(bool(pred[i])).lower()
                rec["prob_polarized"] = float(probability[i])
            else:
                rec["actual_score_gap"] = float(y_test_reset.iloc[i])
                rec["predicted_score_gap"] = float(pred[i])
            prediction_rows.append(rec)

    scores = pd.DataFrame(score_rows).sort_values("task_id", kind="stable").reset_index(drop=True)
    classes = pd.DataFrame(class_rows).sort_values(["task_id", "class_label"], kind="stable").reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["task_id", "release_year_us", "film_id"], kind="stable"
    ).reset_index(drop=True)
    warn = pd.DataFrame(warning_rows)
    if warn.empty:
        warn = pd.DataFrame(columns=[
            "task_id", "model_id", "config_id",
            "warning_category", "warning_message", "is_convergence_warning",
        ])
    return scores, classes, predictions, warn


def final_test_confusion_matrices_v01(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return deterministic confusion-matrix counts for the two classification tasks."""
    rows: list[dict[str, object]] = []
    primary = predictions.loc[predictions["task_id"].eq("primary_gap_direction_t10")]
    for actual in PRIMARY_GAP_CLASSES:
        for predicted in PRIMARY_GAP_CLASSES:
            count = int(
                primary["actual_gap_direction"].astype(str).eq(actual)
                .mul(primary["predicted_gap_direction"].astype(str).eq(predicted))
                .sum()
            )
            rows.append({
                "task_id": "primary_gap_direction_t10",
                "actual_class": actual,
                "predicted_class": predicted,
                "count": count,
            })

    binary = predictions.loc[predictions["task_id"].eq("secondary_polarization_binary")]
    for actual in ["false", "true"]:
        for predicted in ["false", "true"]:
            count = int(
                binary["actual_is_polarized"].astype(str).str.casefold().eq(actual)
                .mul(binary["predicted_is_polarized"].astype(str).str.casefold().eq(predicted))
                .sum()
            )
            rows.append({
                "task_id": "secondary_polarization_binary",
                "actual_class": actual,
                "predicted_class": predicted,
                "count": count,
            })
    return pd.DataFrame(rows)


def validation_to_test_comparison_v01(
    final_specs: dict[str, object],
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Descriptively compare frozen Phase 2B validation metrics with Phase 2C final-test metrics."""
    specs = final_specs["selected_specifications"]
    rows: list[dict[str, object]] = []
    if len(scores) != 3 or scores["task_id"].nunique() != 3:
        raise ValueError("Phase 2C comparison requires exactly three final-test score rows")
    for row in scores.itertuples(index=False):
        task_id = str(row.task_id)
        validation = float(specs[task_id]["validation_2015_2018_primary_metric"])
        test = float(row.primary_metric_value)
        direction = str(TASK_SPECS[task_id]["primary_metric_direction"])
        favorable_change = test - validation if direction == "maximize" else validation - test
        rows.append({
            "task_id": task_id,
            "model_id": row.model_id,
            "config_id": row.config_id,
            "primary_metric_name": row.primary_metric_name,
            "selection_direction": direction,
            "validation_2015_2018_primary_metric": validation,
            "final_test_2019_2023_primary_metric": test,
            "test_minus_validation": test - validation,
            "change_positive_is_better": favorable_change,
            "model_change_permitted_from_this_comparison": False,
        })
    return pd.DataFrame(rows).sort_values("task_id", kind="stable").reset_index(drop=True)


def primary_test_consumption_record_v01(
    *,
    development_rows: int,
    test_rows: int,
    scores: pd.DataFrame,
) -> dict[str, object]:
    return {
        "phase": PHASE2C_V01_VERSION,
        "status": "primary_final_test_consumed_and_model_specifications_locked",
        "development_refit_period": "1970-2018",
        "development_refit_rows": int(development_rows),
        "final_test_period": "2019-2023",
        "final_test_rows": int(test_rows),
        "frozen_specifications_evaluated": int(len(scores)),
        "final_test_opened_for_primary_evaluation": True,
        "final_test_evaluations_per_frozen_specification": 1,
        "primary_test_results_may_change_model_specification": False,
        "hyperparameter_retuning_after_primary_test_allowed": False,
        "feature_changes_to_redefine_primary_model_after_test_allowed": False,
        "threshold_tuning_to_redefine_primary_test_after_test_allowed": False,
        "probability_calibration_to_redefine_primary_test_after_test_allowed": False,
        "alternate_model_family_selection_after_test_allowed": False,
        "deterministic_rebuild_for_reproducibility_allowed": True,
        "post_primary_analyses_must_be_labeled_sensitivity_or_exploratory": True,
    }


def phase2c_design_compliance_v01(
    *,
    development_rows: int,
    test_rows: int,
    scores: pd.DataFrame,
    warnings_table: pd.DataFrame,
) -> dict[str, object]:
    return {
        "phase": PHASE2C_V01_VERSION,
        "experimental_design_source": "Phase_1C_v0.1.1_frozen_design",
        "final_model_specification_source": "Phase_2B_v0.1_frozen_final_model_specifications",
        "development_refit_rows": int(development_rows),
        "development_refit_period": "1970-2018",
        "final_test_rows": int(test_rows),
        "final_test_period": "2019-2023",
        "frozen_final_model_fits_completed": int(len(scores)),
        "expected_frozen_final_model_fits": 3,
        "final_test_evaluations_per_frozen_specification": 1,
        "hyperparameter_search_performed": False,
        "feature_selection_performed": False,
        "secondary_predictor_set_used": False,
        "target_aware_encoding_used": False,
        "class_weighting_changed": False,
        "classification_threshold_tuned": False,
        "probability_calibration_performed": False,
        "model_family_selection_performed": False,
        "phase0b_scope_rows_reclassified": 0,
        "experimental_design_changed_after_phase2b": False,
        "final_test_2019_2023_model_performance_computed": True,
        "final_test_2019_2023_predictions_generated": True,
        "training_warning_rows": int(len(warnings_table)),
        "convergence_warning_rows": int(
            warnings_table.get("is_convergence_warning", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
        "primary_test_consumed": True,
        "primary_model_specifications_remain_locked_after_test": True,
        "post_primary_model_changes_can_only_be_sensitivity_or_exploratory": True,
    }
