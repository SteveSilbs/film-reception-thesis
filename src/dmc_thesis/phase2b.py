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

PHASE2B_V01_VERSION = "frozen_family_validation_checkpoint_2015_2018_v0.1"
PHASE2B_V01_EXPECTED_ROWS = 13_180
PHASE2B_V01_EXPECTED_TRAIN_ROWS = 9_002
PHASE2B_V01_EXPECTED_VALIDATION_ROWS = 2_297
PHASE2B_V01_EXPECTED_TEST_ROWS = 1_881
PHASE2B_V01_CORE_FEATURE_COUNT = 37

EXPECTED_FAMILIES: dict[str, tuple[str, ...]] = {
    "primary_gap_direction_t10": (
        "dummy_prior",
        "multinomial_logistic_l2",
        "hist_gradient_boosting",
    ),
    "secondary_score_gap_regression": (
        "dummy_median",
        "ridge",
        "hist_gradient_boosting",
    ),
    "secondary_polarization_binary": (
        "dummy_prior",
        "logistic_l2",
        "hist_gradient_boosting",
    ),
}

# Used only if two families have exactly equal primary validation metrics at report precision.
# The simpler family wins the exact tie; this is frozen before Phase 2B sees validation results.
FAMILY_COMPLEXITY_RANK = {
    "dummy_prior": 0,
    "dummy_median": 0,
    "multinomial_logistic_l2": 1,
    "logistic_l2": 1,
    "ridge": 1,
    "hist_gradient_boosting": 2,
}


def _parse_params(text: object) -> dict[str, object]:
    if isinstance(text, dict):
        return dict(text)
    if pd.isna(text):
        return {}
    payload = json.loads(str(text))
    if not isinstance(payload, dict):
        raise ValueError("Phase 2B selected_params_json must decode to an object")
    return payload


def frozen_phase2a_configs_v01(selected: pd.DataFrame) -> list[ModelConfig]:
    """Reconstruct exactly the nine within-family configurations frozen by Phase 2A."""
    required = {
        "task_id",
        "model_id",
        "selected_config_id",
        "selected_params_json",
        "model_family_selected_as_final",
        "validation_2015_2018_used",
        "test_2019_2023_used",
    }
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"Phase 2B Phase 2A selected-config table missing: {sorted(missing)}")
    if len(selected) != 9:
        raise ValueError(f"Phase 2B requires exactly 9 frozen Phase 2A configurations; observed {len(selected)}")
    if selected[["task_id", "model_id"]].duplicated().any():
        raise ValueError("Phase 2B requires one frozen configuration per task/model family")
    if selected["selected_config_id"].isna().any():
        raise ValueError("Phase 2B found a missing selected_config_id")
    if selected["model_family_selected_as_final"].astype(str).str.casefold().isin({"true", "1"}).any():
        raise ValueError("Phase 2B expected Phase 2A to leave model-family selection unresolved")
    if selected["validation_2015_2018_used"].astype(str).str.casefold().isin({"true", "1"}).any():
        raise ValueError("Phase 2B found evidence that Phase 2A already used 2015-2018 validation")
    if selected["test_2019_2023_used"].astype(str).str.casefold().isin({"true", "1"}).any():
        raise ValueError("Phase 2B found evidence that Phase 2A used the final test period")

    observed = {
        str(task): set(group["model_id"].astype(str))
        for task, group in selected.groupby("task_id", sort=True)
    }
    if set(observed) != set(EXPECTED_FAMILIES):
        raise ValueError(f"Phase 2B task set differs from frozen design: {sorted(observed)}")
    for task, expected in EXPECTED_FAMILIES.items():
        if observed[task] != set(expected):
            raise ValueError(
                f"Phase 2B model families for {task} differ from frozen design: "
                f"expected={sorted(expected)} observed={sorted(observed[task])}"
            )

    configs = [
        ModelConfig(
            task_id=str(row.task_id),
            model_id=str(row.model_id),
            config_id=str(row.selected_config_id),
            params=_parse_params(row.selected_params_json),
        )
        for row in selected.itertuples(index=False)
    ]
    return sorted(configs, key=lambda c: (c.task_id, c.model_id, c.config_id))


def frozen_config_table_v01(configs: Iterable[ModelConfig]) -> pd.DataFrame:
    rows = [{
        "task_id": c.task_id,
        "model_id": c.model_id,
        "config_id": c.config_id,
        "params_json": _json_params(c.params),
        "source": "Phase_2A_v0.1_selected_hyperparameters_within_family",
        "hyperparameter_search_in_phase2b": False,
    } for c in configs]
    return pd.DataFrame(rows).sort_values(["task_id", "model_id"], kind="stable").reset_index(drop=True)


def build_phase2b_train_validation_frames_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return only frozen train (1970-2014) and validation (2015-2018) rows.

    Test rows are explicitly excluded from the returned modeling frames.
    """
    for frame, label in [
        (core, "Phase 1B core matrix"),
        (assignments, "Phase 1C split assignments"),
        (outcomes, "Phase 1C outcomes"),
    ]:
        _require_unique_film_ids(frame, label)

    required_assignment = {"film_id", "split", "release_year_us", "release_date_us"}
    missing_assignment = required_assignment - set(assignments.columns)
    if missing_assignment:
        raise ValueError(f"Phase 2B assignments missing columns: {sorted(missing_assignment)}")
    required_outcomes = {"film_id", "gap_direction_class", "score_gap", "is_polarized"}
    missing_outcomes = required_outcomes - set(outcomes.columns)
    if missing_outcomes:
        raise ValueError(f"Phase 2B outcomes missing columns: {sorted(missing_outcomes)}")
    if "imdb_id" not in core.columns:
        raise ValueError("Phase 2B core matrix missing imdb_id")

    split_labels = set(assignments["split"].astype(str).unique())
    if split_labels != {"train", "validation", "test"}:
        raise ValueError(f"Phase 2B requires exactly train/validation/test split labels; observed {sorted(split_labels)}")

    modeling_ids = assignments.loc[assignments["split"].isin(["train", "validation"]), "film_id"]
    split_info = assignments.loc[
        assignments["film_id"].isin(modeling_ids),
        ["film_id", "split", "release_year_us", "release_date_us"],
    ].copy()
    split_info = split_info.rename(columns={"release_year_us": "phase1c_release_year_us"})
    target_info = outcomes.loc[
        outcomes["film_id"].isin(modeling_ids),
        ["film_id", "gap_direction_class", "score_gap", "is_polarized"],
    ].copy()
    core_info = core.loc[core["film_id"].isin(modeling_ids)].copy()

    merged = core_info.merge(split_info, on="film_id", how="inner", validate="one_to_one")
    merged = merged.merge(target_info, on="film_id", how="inner", validate="one_to_one")
    if len(merged) != len(modeling_ids):
        raise ValueError("Phase 2B train/validation join did not preserve every frozen modeling ID")

    core_year = pd.to_numeric(merged["release_year_us"], errors="coerce")
    split_year = pd.to_numeric(merged["phase1c_release_year_us"], errors="coerce")
    if core_year.isna().any() or split_year.isna().any() or not core_year.eq(split_year).all():
        raise ValueError("Phase 2B core release years disagree with frozen Phase 1C chronology")
    merged = merged.drop(columns=["phase1c_release_year_us"])

    if merged[["gap_direction_class", "score_gap", "is_polarized"]].isna().any().any():
        raise ValueError("Phase 2B train/validation outcomes contain missing values")

    train = merged.loc[merged["split"].eq("train")].copy()
    validation = merged.loc[merged["split"].eq("validation")].copy()
    train_years = pd.to_numeric(train["release_year_us"], errors="raise")
    validation_years = pd.to_numeric(validation["release_year_us"], errors="raise")
    if not train_years.between(1970, 2014, inclusive="both").all():
        raise ValueError("Phase 2B training rows escaped 1970-2014")
    if not validation_years.between(2015, 2018, inclusive="both").all():
        raise ValueError("Phase 2B validation rows escaped 2015-2018")
    if train["film_id"].isin(validation["film_id"]).any():
        raise AssertionError("Phase 2B train/validation overlap")
    if train_years.max() >= validation_years.min():
        raise ValueError("Phase 2B train/validation chronology is not forward")
    if set(train["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 2B training era lacks a primary class")
    if set(validation["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 2B validation era lacks a primary class")
    if set(validation["is_polarized"].astype(bool).unique()) != {False, True}:
        raise ValueError("Phase 2B validation era lacks a polarization class")

    sort_cols = ["release_date_us", "film_id"]
    return (
        train.sort_values(sort_cols, kind="stable").reset_index(drop=True),
        validation.sort_values(sort_cols, kind="stable").reset_index(drop=True),
    )


def run_frozen_family_validation_v01(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    core_columns: Iterable[str],
    configs: Iterable[ModelConfig],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit each Phase-2A-frozen family once on 1970-2014 and score 2015-2018 once."""
    configs = list(configs)
    if len(configs) != 9:
        raise ValueError("Phase 2B requires exactly nine frozen configurations")

    roles = core_feature_roles_v01(core_columns)
    x_train = _coerce_predictors(train, roles)
    x_validation = _coerce_predictors(validation, roles)

    score_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []

    for config in configs:
        spec = TASK_SPECS[config.task_id]
        target = str(spec["target"])
        y_train = train[target]
        y_validation = validation[target]
        if spec["problem_type"] == "binary_classification":
            y_train = y_train.astype(bool)
            y_validation = y_validation.astype(bool)
        elif spec["problem_type"] == "multiclass_classification":
            y_train = y_train.astype(str)
            y_validation = y_validation.astype(str)

        model = _pipeline_for_config(config, roles)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        for w in caught:
            warning_rows.append({
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "warning_category": w.category.__name__,
                "warning_message": str(w.message),
                "is_convergence_warning": issubclass(w.category, ConvergenceWarning),
            })

        pred = model.predict(x_validation)
        probability = None
        if spec["problem_type"] == "multiclass_classification":
            probability = _multiclass_probability_matrix(model, x_validation)
        elif spec["problem_type"] == "binary_classification":
            probability = _binary_positive_probability(model, x_validation)

        metrics, per_class = _evaluate_predictions(config.task_id, y_validation, pred, probability)
        primary_name = str(spec["primary_metric"])
        score = {
            "task_id": config.task_id,
            "model_id": config.model_id,
            "config_id": config.config_id,
            "params_json": _json_params(config.params),
            "fit_years": "1970-2014",
            "evaluation_years": "2015-2018",
            "fit_rows": int(len(train)),
            "evaluation_rows": int(len(validation)),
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
                "evaluation_years": "2015-2018",
                **row,
            })

        for i, film in validation.reset_index(drop=True).iterrows():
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
                rec["actual_gap_direction"] = str(y_validation.reset_index(drop=True).iloc[i])
                rec["predicted_gap_direction"] = str(pred[i])
                for j, label in enumerate(sorted(PRIMARY_GAP_CLASSES)):
                    rec[f"prob_{label}"] = float(probability[i, j])
            elif spec["problem_type"] == "binary_classification":
                rec["actual_is_polarized"] = str(bool(y_validation.reset_index(drop=True).iloc[i])).lower()
                rec["predicted_is_polarized"] = str(bool(pred[i])).lower()
                rec["prob_polarized"] = float(probability[i])
            else:
                rec["actual_score_gap"] = float(y_validation.reset_index(drop=True).iloc[i])
                rec["predicted_score_gap"] = float(pred[i])
            prediction_rows.append(rec)

    scores = pd.DataFrame(score_rows).sort_values(["task_id", "model_id"], kind="stable").reset_index(drop=True)
    classes = pd.DataFrame(class_rows).sort_values(["task_id", "model_id", "class_label"], kind="stable").reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["task_id", "model_id", "release_year_us", "film_id"], kind="stable"
    ).reset_index(drop=True)
    warn = pd.DataFrame(warning_rows)
    if warn.empty:
        warn = pd.DataFrame(columns=[
            "task_id", "model_id", "config_id",
            "warning_category", "warning_message", "is_convergence_warning",
        ])
    return scores, classes, predictions, warn


def validation_family_summary_v01(scores: pd.DataFrame) -> pd.DataFrame:
    """Add validation improvement versus the task's dummy family; descriptive only."""
    baseline_model = {
        "primary_gap_direction_t10": "dummy_prior",
        "secondary_score_gap_regression": "dummy_median",
        "secondary_polarization_binary": "dummy_prior",
    }
    rows: list[dict[str, object]] = []
    for task_id, group in scores.groupby("task_id", sort=True):
        base = group.loc[group["model_id"].eq(baseline_model[str(task_id)])]
        if len(base) != 1:
            raise ValueError(f"Phase 2B missing unique validation baseline for {task_id}")
        base_val = float(base.iloc[0]["primary_metric_value"])
        direction = str(TASK_SPECS[str(task_id)]["primary_metric_direction"])
        for _, row in group.iterrows():
            value = float(row["primary_metric_value"])
            improvement = (base_val - value) if direction == "minimize" else (value - base_val)
            rows.append({
                "task_id": task_id,
                "model_id": row["model_id"],
                "config_id": row["config_id"],
                "primary_metric_name": row["primary_metric_name"],
                "validation_primary_metric": value,
                "dummy_validation_primary_metric": base_val,
                "improvement_over_dummy_positive_is_better": float(improvement),
                "evaluation_period": "2015-2018",
            })
    return pd.DataFrame(rows).sort_values(["task_id", "model_id"], kind="stable").reset_index(drop=True)


def select_final_family_on_validation_v01(scores: pd.DataFrame) -> pd.DataFrame:
    """Select one final family per task using only the frozen primary validation metric."""
    required = {"task_id", "model_id", "config_id", "params_json", "primary_metric_name", "primary_metric_value"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Phase 2B validation score table missing: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    for task_id, group in scores.groupby("task_id", sort=True):
        task_id = str(task_id)
        expected = set(EXPECTED_FAMILIES[task_id])
        if set(group["model_id"].astype(str)) != expected or len(group) != 3:
            raise ValueError(f"Phase 2B requires exactly the three frozen families for {task_id}")
        direction = str(TASK_SPECS[task_id]["primary_metric_direction"])
        work = group.copy()
        work["family_complexity_rank"] = work["model_id"].map(FAMILY_COMPLEXITY_RANK).astype(int)
        # Report precision is the frozen comparison precision. Exact ties at 12 decimals
        # prefer the simpler family; secondary metrics never enter selection.
        work["selection_metric_rounded"] = pd.to_numeric(work["primary_metric_value"], errors="raise").round(12)
        ascending_metric = direction == "minimize"
        work = work.sort_values(
            ["selection_metric_rounded", "family_complexity_rank", "model_id"],
            ascending=[ascending_metric, True, True],
            kind="stable",
        )
        winner = work.iloc[0]
        rows.append({
            "task_id": task_id,
            "selected_model_id": winner["model_id"],
            "selected_config_id": winner["config_id"],
            "selected_params_json": winner["params_json"],
            "primary_metric_name": winner["primary_metric_name"],
            "validation_primary_metric": float(winner["primary_metric_value"]),
            "selection_direction": direction,
            "selection_period": "2015-2018",
            "selection_basis": "frozen_primary_metric_only",
            "secondary_metrics_used_for_selection": False,
            "hyperparameters_retuned_in_phase2b": False,
            "threshold_tuned_in_phase2b": False,
            "test_2019_2023_used": False,
            "final_model_family_frozen_for_phase2c": True,
        })
    return pd.DataFrame(rows).sort_values("task_id", kind="stable").reset_index(drop=True)


def final_model_specifications_v01(selection: pd.DataFrame) -> dict[str, object]:
    if len(selection) != 3 or selection["task_id"].nunique() != 3:
        raise ValueError("Phase 2B final model specification requires one selected family per task")
    specs = {}
    for row in selection.itertuples(index=False):
        specs[str(row.task_id)] = {
            "model_id": str(row.selected_model_id),
            "config_id": str(row.selected_config_id),
            "params": _parse_params(row.selected_params_json),
            "primary_metric": str(row.primary_metric_name),
            "validation_2015_2018_primary_metric": float(row.validation_primary_metric),
            "selection_direction": str(row.selection_direction),
        }
    return {
        "phase": PHASE2B_V01_VERSION,
        "status": "final_model_families_frozen_before_final_test",
        "training_period_used_for_fit": "1970-2014",
        "validation_period_used_for_family_selection": "2015-2018",
        "final_test_period": "2019-2023",
        "final_test_evaluated": False,
        "phase2c_refit_policy": "refit_each_selected_specification_on_1970_2018_then_evaluate_2019_2023_once",
        "hyperparameter_retuning_after_validation_allowed": False,
        "feature_changes_after_validation_allowed": False,
        "threshold_tuning_after_validation_allowed": False,
        "probability_calibration_after_validation_allowed_before_primary_test": False,
        "selected_specifications": specs,
    }


def phase2b_design_compliance_v01(
    *,
    train_rows: int,
    validation_rows: int,
    test_rows_reserved: int,
    scores: pd.DataFrame,
    selection: pd.DataFrame,
) -> dict[str, object]:
    return {
        "phase": PHASE2B_V01_VERSION,
        "experimental_design_source": "Phase_1C_v0.1.1_frozen_design",
        "phase2a_hyperparameter_source": "Phase_2A_v0.1_frozen_within_family_configs",
        "training_rows": int(train_rows),
        "training_period": "1970-2014",
        "validation_rows": int(validation_rows),
        "validation_period": "2015-2018",
        "reserved_final_test_rows": int(test_rows_reserved),
        "reserved_final_test_period": "2019-2023",
        "frozen_family_fits_completed": int(len(scores)),
        "expected_frozen_family_fits": 9,
        "validation_evaluations_per_frozen_family": 1,
        "final_model_families_selected": int(len(selection)),
        "family_selection_uses_primary_validation_metric_only": True,
        "secondary_metrics_used_for_family_selection": False,
        "hyperparameter_search_performed": False,
        "feature_selection_performed": False,
        "secondary_predictor_set_used": False,
        "target_aware_encoding_used": False,
        "random_cross_validation_used": False,
        "class_weighting_changed": False,
        "probability_calibration_performed": False,
        "classification_threshold_tuned": False,
        "test_2019_2023_model_performance_computed": False,
        "test_2019_2023_predictions_generated": False,
        "phase0b_scope_rows_reclassified": 0,
        "experimental_design_changed_after_phase2a_results": False,
        "final_model_specifications_frozen_for_phase2c": True,
    }
