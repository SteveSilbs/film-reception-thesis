from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import TASK_SPECS, core_feature_roles_v01

PHASE3A_V01_VERSION = "final_results_error_analysis_interpretive_diagnostics_v0.1"
PHASE3A_V01_EXPECTED_VALIDATION_ROWS = 2_297
PHASE3A_V01_EXPECTED_TEST_ROWS = 1_881
PHASE3A_V01_EXPECTED_CORE_FEATURES = 37
PHASE3A_V01_BOOTSTRAP_REPLICATES = 2_000
PHASE3A_V01_BOOTSTRAP_SEED = 750
PHASE3A_V01_MIN_SUBGROUP_ROWS = 50
PHASE3A_V01_TOP_ERROR_ROWS = 25

TASK_ORDER = (
    "primary_gap_direction_t10",
    "secondary_score_gap_regression",
    "secondary_polarization_binary",
)


@dataclass(frozen=True)
class FrozenSpec:
    task_id: str
    model_id: str
    config_id: str
    primary_metric: str
    selection_direction: str


def frozen_specs_from_phase2b_v01(final_specs: dict[str, object]) -> dict[str, FrozenSpec]:
    if final_specs.get("status") != "final_model_families_frozen_before_final_test":
        raise ValueError("Phase 3A requires the Phase 2B final-model freeze")
    specs = final_specs.get("selected_specifications")
    if not isinstance(specs, dict) or set(specs) != set(TASK_ORDER):
        raise ValueError("Phase 3A requires exactly the three Phase 2B selected specifications")
    out: dict[str, FrozenSpec] = {}
    for task_id in TASK_ORDER:
        rec = specs[task_id]
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed Phase 2B specification for {task_id}")
        metric = str(rec.get("primary_metric", ""))
        if metric != str(TASK_SPECS[task_id]["primary_metric"]):
            raise ValueError(f"Primary metric mismatch for {task_id}")
        out[task_id] = FrozenSpec(
            task_id=task_id,
            model_id=str(rec["model_id"]),
            config_id=str(rec["config_id"]),
            primary_metric=metric,
            selection_direction=str(rec["selection_direction"]),
        )
    return out


def validate_phase2c_post_test_lock_v01(
    consumption: dict[str, object],
    compliance: dict[str, object],
) -> None:
    """Require the exact post-test lock schema written by Phase 2C v0.1.

    Phase 2C records the lock in its compliance artifact as
    ``primary_model_specifications_remain_locked_after_test``.  Keeping this
    validation in the library (rather than duplicating string keys in the
    build script) protects the Phase 2C -> Phase 3A handoff against schema
    drift.
    """
    if consumption.get("status") != "primary_final_test_consumed_and_model_specifications_locked":
        raise ValueError("Phase 3A requires a consumed and locked Phase 2C primary final test")
    if not bool(consumption.get("final_test_opened_for_primary_evaluation")):
        raise ValueError("Phase 3A cannot precede the Phase 2C primary final-test opening")
    if bool(consumption.get("primary_test_results_may_change_model_specification")):
        raise ValueError("Phase 3A found an invalid permission to change the primary specification")
    if not bool(compliance.get("primary_model_specifications_remain_locked_after_test")):
        raise ValueError("Phase 3A requires Phase 2C primary specifications to remain locked")
    if bool(compliance.get("hyperparameter_search_performed")):
        raise ValueError("Phase 3A found unexpected Phase 2C hyperparameter search")
    if bool(compliance.get("model_family_selection_performed")):
        raise ValueError("Phase 3A found unexpected Phase 2C model-family selection")


def _require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")


def _require_unique_prediction_rows(frame: pd.DataFrame, label: str) -> None:
    _require_columns(frame, ["film_id", "task_id", "model_id", "config_id"], label)
    if frame[["film_id", "task_id", "model_id", "config_id"]].duplicated().any():
        raise ValueError(f"{label} contains duplicate film/task/model/config prediction rows")


def selected_validation_predictions_v01(
    validation_predictions: pd.DataFrame,
    final_specs: dict[str, object],
) -> pd.DataFrame:
    """Keep exactly the three Phase-2B-selected validation prediction streams."""
    _require_unique_prediction_rows(validation_predictions, "Phase 2B validation predictions")
    specs = frozen_specs_from_phase2b_v01(final_specs)
    pieces: list[pd.DataFrame] = []
    for task_id, spec in specs.items():
        mask = (
            validation_predictions["task_id"].astype(str).eq(task_id)
            & validation_predictions["model_id"].astype(str).eq(spec.model_id)
            & validation_predictions["config_id"].astype(str).eq(spec.config_id)
        )
        piece = validation_predictions.loc[mask].copy()
        if len(piece) != PHASE3A_V01_EXPECTED_VALIDATION_ROWS:
            raise ValueError(
                f"Phase 3A expected {PHASE3A_V01_EXPECTED_VALIDATION_ROWS} selected validation rows "
                f"for {task_id}; observed {len(piece)}"
            )
        pieces.append(piece)
    out = pd.concat(pieces, ignore_index=True)
    if len(out) != PHASE3A_V01_EXPECTED_VALIDATION_ROWS * 3:
        raise AssertionError("Phase 3A selected validation predictions lost rows")
    return out.sort_values(["task_id", "release_year_us", "film_id"], kind="stable").reset_index(drop=True)


def validate_final_test_predictions_v01(
    final_predictions: pd.DataFrame,
    final_specs: dict[str, object],
) -> pd.DataFrame:
    _require_unique_prediction_rows(final_predictions, "Phase 2C final-test predictions")
    specs = frozen_specs_from_phase2b_v01(final_specs)
    expected = PHASE3A_V01_EXPECTED_TEST_ROWS * 3
    if len(final_predictions) != expected:
        raise ValueError(f"Phase 3A expected {expected} final-test prediction rows; observed {len(final_predictions)}")
    for task_id, spec in specs.items():
        group = final_predictions.loc[final_predictions["task_id"].astype(str).eq(task_id)]
        if len(group) != PHASE3A_V01_EXPECTED_TEST_ROWS:
            raise ValueError(f"Phase 3A final-test rows changed for {task_id}")
        if set(group["model_id"].astype(str)) != {spec.model_id} or set(group["config_id"].astype(str)) != {spec.config_id}:
            raise ValueError(f"Phase 3A final-test prediction stream does not match frozen spec for {task_id}")
    return final_predictions.sort_values(["task_id", "release_year_us", "film_id"], kind="stable").reset_index(drop=True)


def _task_arrays(predictions: pd.DataFrame, task_id: str):
    frame = predictions.loc[predictions["task_id"].astype(str).eq(task_id)].copy()
    if task_id == "primary_gap_direction_t10":
        y = frame["actual_gap_direction"].astype(str).to_numpy()
        p = frame["predicted_gap_direction"].astype(str).to_numpy()
        probs = frame[[f"prob_{x}" for x in sorted(PRIMARY_GAP_CLASSES)]].to_numpy(dtype=float)
        return frame, y, p, probs
    if task_id == "secondary_polarization_binary":
        y = frame["actual_is_polarized"].astype(str).str.casefold().eq("true").to_numpy()
        p = frame["predicted_is_polarized"].astype(str).str.casefold().eq("true").to_numpy()
        probs = pd.to_numeric(frame["prob_polarized"], errors="raise").to_numpy(dtype=float)
        return frame, y, p, probs
    y = pd.to_numeric(frame["actual_score_gap"], errors="raise").to_numpy(dtype=float)
    p = pd.to_numeric(frame["predicted_score_gap"], errors="raise").to_numpy(dtype=float)
    return frame, y, p, None


def recompute_primary_metrics_v01(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_id in TASK_ORDER:
        frame, y, pred, prob = _task_arrays(predictions, task_id)
        if len(frame) == 0:
            raise ValueError(f"No predictions for {task_id}")
        if task_id == "primary_gap_direction_t10":
            metrics = {
                "macro_f1": f1_score(y, pred, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "accuracy": accuracy_score(y, pred),
                "multiclass_log_loss": log_loss(y, prob, labels=sorted(PRIMARY_GAP_CLASSES)),
            }
        elif task_id == "secondary_polarization_binary":
            metrics = {
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
                "roc_auc": roc_auc_score(y, prob),
                "average_precision": average_precision_score(y, prob),
                "log_loss": log_loss(y, np.column_stack([1.0 - prob, prob]), labels=[False, True]),
                "brier_score": brier_score_loss(y, prob),
            }
        else:
            metrics = {
                "mae": mean_absolute_error(y, pred),
                "rmse": math.sqrt(mean_squared_error(y, pred)),
                "r2": r2_score(y, pred),
            }
        rows.append({"task_id": task_id, **{k: float(v) for k, v in metrics.items()}})
    return pd.DataFrame(rows)


def assert_recomputed_matches_phase2c_scores_v01(
    predictions: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    *,
    tolerance: float = 1e-10,
) -> None:
    recomputed = recompute_primary_metrics_v01(predictions).set_index("task_id")
    _require_columns(phase2c_scores, ["task_id", "primary_metric_name", "primary_metric_value"], "Phase 2C scores")
    for row in phase2c_scores.itertuples(index=False):
        task_id = str(row.task_id)
        metric = str(row.primary_metric_name)
        observed = float(recomputed.loc[task_id, metric])
        recorded = float(row.primary_metric_value)
        if not math.isclose(observed, recorded, rel_tol=0.0, abs_tol=tolerance):
            raise ValueError(
                f"Phase 3A recomputed final metric mismatch for {task_id}/{metric}: "
                f"recomputed={observed}, Phase2C={recorded}"
            )


def results_timeline_v01(
    phase2a_selected_summary: pd.DataFrame,
    phase2b_scores: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    final_specs: dict[str, object],
) -> pd.DataFrame:
    specs = frozen_specs_from_phase2b_v01(final_specs)
    rows: list[dict[str, object]] = []
    for task_id in TASK_ORDER:
        spec = specs[task_id]
        a = phase2a_selected_summary.loc[
            phase2a_selected_summary["task_id"].astype(str).eq(task_id)
            & phase2a_selected_summary["model_id"].astype(str).eq(spec.model_id)
            & phase2a_selected_summary["selected_config_id"].astype(str).eq(spec.config_id)
        ]
        b = phase2b_scores.loc[
            phase2b_scores["task_id"].astype(str).eq(task_id)
            & phase2b_scores["model_id"].astype(str).eq(spec.model_id)
            & phase2b_scores["config_id"].astype(str).eq(spec.config_id)
        ]
        c = phase2c_scores.loc[phase2c_scores["task_id"].astype(str).eq(task_id)]
        if len(a) != 1 or len(b) != 1 or len(c) != 1:
            raise ValueError(f"Phase 3A could not identify unique selected-model result rows for {task_id}")
        rows.extend([
            {
                "task_id": task_id,
                "model_id": spec.model_id,
                "config_id": spec.config_id,
                "stage": "phase2a_inner_temporal_validation",
                "period": "2000-2014 expanding evaluation folds",
                "primary_metric_name": spec.primary_metric,
                "primary_metric_value": float(a.iloc[0]["inner_validation_primary_metric_mean"]),
                "primary_metric_sd": float(a.iloc[0]["inner_validation_primary_metric_sd"]),
                "selection_direction": spec.selection_direction,
                "model_change_permitted_from_stage": False,
            },
            {
                "task_id": task_id,
                "model_id": spec.model_id,
                "config_id": spec.config_id,
                "stage": "phase2b_validation_checkpoint",
                "period": "2015-2018",
                "primary_metric_name": spec.primary_metric,
                "primary_metric_value": float(b.iloc[0]["primary_metric_value"]),
                "primary_metric_sd": np.nan,
                "selection_direction": spec.selection_direction,
                "model_change_permitted_from_stage": False,
            },
            {
                "task_id": task_id,
                "model_id": spec.model_id,
                "config_id": spec.config_id,
                "stage": "phase2c_final_test",
                "period": "2019-2023",
                "primary_metric_name": spec.primary_metric,
                "primary_metric_value": float(c.iloc[0]["primary_metric_value"]),
                "primary_metric_sd": np.nan,
                "selection_direction": spec.selection_direction,
                "model_change_permitted_from_stage": False,
            },
        ])
    return pd.DataFrame(rows)


def validation_test_change_v01(timeline: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id, group in timeline.groupby("task_id", sort=False):
        val = group.loc[group["stage"].eq("phase2b_validation_checkpoint")].iloc[0]
        test = group.loc[group["stage"].eq("phase2c_final_test")].iloc[0]
        v = float(val["primary_metric_value"])
        t = float(test["primary_metric_value"])
        direction = str(test["selection_direction"])
        favorable = (t - v) if direction == "maximize" else (v - t)
        raw_pct = ((t - v) / abs(v) * 100.0) if v != 0 else np.nan
        rows.append({
            "task_id": task_id,
            "model_id": test["model_id"],
            "config_id": test["config_id"],
            "primary_metric_name": test["primary_metric_name"],
            "selection_direction": direction,
            "validation_value": v,
            "final_test_value": t,
            "test_minus_validation": t - v,
            "raw_percent_change_from_validation": raw_pct,
            "change_positive_is_better": favorable,
            "post_primary_model_change_permitted": False,
        })
    return pd.DataFrame(rows)


def confusion_with_rates_v01(predictions: pd.DataFrame, task_id: str) -> pd.DataFrame:
    if task_id not in {"primary_gap_direction_t10", "secondary_polarization_binary"}:
        raise ValueError("Confusion matrix requested for non-classification task")
    frame, y, pred, _ = _task_arrays(predictions, task_id)
    labels = list(PRIMARY_GAP_CLASSES) if task_id == "primary_gap_direction_t10" else [False, True]
    rows = []
    for actual in labels:
        actual_mask = y == actual
        support = int(actual_mask.sum())
        for predicted in labels:
            count = int((actual_mask & (pred == predicted)).sum())
            rows.append({
                "task_id": task_id,
                "actual_class": str(actual).lower() if isinstance(actual, (bool, np.bool_)) else str(actual),
                "predicted_class": str(predicted).lower() if isinstance(predicted, (bool, np.bool_)) else str(predicted),
                "count": count,
                "actual_class_support": support,
                "row_rate": count / support if support else np.nan,
                "is_correct_cell": bool(actual == predicted),
            })
    return pd.DataFrame(rows)


def per_class_metrics_from_predictions_v01(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task_id in ["primary_gap_direction_t10", "secondary_polarization_binary"]:
        _, y, pred, _ = _task_arrays(predictions, task_id)
        labels = list(PRIMARY_GAP_CLASSES) if task_id == "primary_gap_direction_t10" else [False, True]
        p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        for label, pp, rr, ff, nn in zip(labels, p, r, f, n):
            rows.append({
                "task_id": task_id,
                "class_label": str(label).lower() if isinstance(label, (bool, np.bool_)) else str(label),
                "precision": float(pp),
                "recall": float(rr),
                "f1": float(ff),
                "support": int(nn),
            })
    return pd.DataFrame(rows)


def _attach_identity_context(
    frame: pd.DataFrame,
    outcomes: pd.DataFrame,
    backbone: pd.DataFrame,
    core: pd.DataFrame,
) -> pd.DataFrame:
    _require_columns(outcomes, ["film_id", "critic_score", "audience_score", "score_gap"], "Phase 1C outcomes")
    title_cols = [c for c in ["film_id", "title"] if c in backbone.columns]
    if title_cols != ["film_id", "title"]:
        raise ValueError("Phase 3A requires title in the Phase 1A metadata backbone")
    context_cols = [c for c in ["film_id", "runtime_minutes", "language_english", "language_missing", "mpa_rating_group", "tmdb_release_pattern"] if c in core.columns]
    out = frame.merge(outcomes[["film_id", "critic_score", "audience_score", "score_gap"]], on="film_id", how="left", validate="many_to_one")
    out = out.merge(backbone[["film_id", "title"]], on="film_id", how="left", validate="many_to_one")
    out = out.merge(core[context_cols], on="film_id", how="left", validate="many_to_one")
    return out


def primary_confidence_diagnostics_v01(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    backbone: pd.DataFrame,
    core: pd.DataFrame,
    *,
    top_n: int = PHASE3A_V01_TOP_ERROR_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame, y, pred, probs = _task_arrays(predictions, "primary_gap_direction_t10")
    frame = frame.copy()
    frame["is_correct"] = y == pred
    frame["predicted_confidence"] = probs.max(axis=1)
    sorted_probs = np.sort(probs, axis=1)
    frame["confidence_margin"] = sorted_probs[:, -1] - sorted_probs[:, -2]
    edges = [-np.inf, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, np.inf]
    labels = ["<0.40", "0.40-0.49", "0.50-0.59", "0.60-0.69", "0.70-0.79", "0.80-0.89", ">=0.90"]
    frame["confidence_bin"] = pd.cut(frame["predicted_confidence"], bins=edges, labels=labels, right=False)
    bins = (
        frame.groupby("confidence_bin", observed=False)
        .agg(
            film_count=("film_id", "size"),
            mean_predicted_confidence=("predicted_confidence", "mean"),
            accuracy=("is_correct", "mean"),
            mean_confidence_margin=("confidence_margin", "mean"),
        )
        .reset_index()
    )
    bins["confidence_minus_accuracy"] = bins["mean_predicted_confidence"] - bins["accuracy"]
    bins["diagnostic_only_not_recalibration"] = True

    errors = frame.loc[~frame["is_correct"]].copy()
    errors = _attach_identity_context(errors, outcomes, backbone, core)
    cols = [
        "film_id", "imdb_id", "title", "release_year_us", "critic_score", "audience_score", "score_gap",
        "actual_gap_direction", "predicted_gap_direction", "predicted_confidence", "confidence_margin",
        "prob_critic_higher", "prob_similar_reception", "prob_audience_higher",
        "runtime_minutes", "language_english", "language_missing", "mpa_rating_group", "tmdb_release_pattern",
    ]
    errors = errors.sort_values(["predicted_confidence", "confidence_margin", "film_id"], ascending=[False, False, True], kind="stable")
    return bins, errors.loc[:, [c for c in cols if c in errors.columns]].head(top_n).reset_index(drop=True)


def polarization_probability_bins_v01(predictions: pd.DataFrame) -> pd.DataFrame:
    frame, y, pred, prob = _task_arrays(predictions, "secondary_polarization_binary")
    frame = frame.copy()
    frame["actual"] = y
    frame["predicted"] = pred
    frame["prob"] = prob
    bins = np.linspace(0.0, 1.0, 11)
    labels = [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)]
    frame["probability_bin"] = pd.cut(frame["prob"], bins=bins, labels=labels, include_lowest=True, right=True)
    out = (
        frame.groupby("probability_bin", observed=False)
        .agg(
            film_count=("film_id", "size"),
            mean_predicted_probability=("prob", "mean"),
            observed_polarization_rate=("actual", "mean"),
            predicted_positive_rate=("predicted", "mean"),
        )
        .reset_index()
    )
    out["prediction_minus_observed"] = out["mean_predicted_probability"] - out["observed_polarization_rate"]
    out["diagnostic_only_not_calibration_fit"] = True
    return out


def regression_residual_diagnostics_v01(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    backbone: pd.DataFrame,
    core: pd.DataFrame,
    *,
    top_n: int = PHASE3A_V01_TOP_ERROR_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame, y, pred, _ = _task_arrays(predictions, "secondary_score_gap_regression")
    frame = frame.copy()
    frame["residual_predicted_minus_actual"] = pred - y
    frame["absolute_error"] = np.abs(frame["residual_predicted_minus_actual"])
    frame["squared_error"] = np.square(frame["residual_predicted_minus_actual"])
    overall = pd.DataFrame([{
        "group": "overall",
        "film_count": len(frame),
        "mean_error_bias": float(frame["residual_predicted_minus_actual"].mean()),
        "median_error": float(frame["residual_predicted_minus_actual"].median()),
        "mae": float(frame["absolute_error"].mean()),
        "median_absolute_error": float(frame["absolute_error"].median()),
        "rmse": float(math.sqrt(frame["squared_error"].mean())),
        "p90_absolute_error": float(frame["absolute_error"].quantile(0.90)),
        "p95_absolute_error": float(frame["absolute_error"].quantile(0.95)),
        "underprediction_rate": float((frame["residual_predicted_minus_actual"] < 0).mean()),
        "overprediction_rate": float((frame["residual_predicted_minus_actual"] > 0).mean()),
    }])
    by_year = (
        frame.groupby("release_year_us", sort=True)
        .agg(
            film_count=("film_id", "size"),
            mean_error_bias=("residual_predicted_minus_actual", "mean"),
            median_error=("residual_predicted_minus_actual", "median"),
            mae=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            rmse=("squared_error", lambda x: float(math.sqrt(float(np.mean(x))))),
            p90_absolute_error=("absolute_error", lambda x: float(pd.Series(x).quantile(0.90))),
            p95_absolute_error=("absolute_error", lambda x: float(pd.Series(x).quantile(0.95))),
            underprediction_rate=("residual_predicted_minus_actual", lambda x: float((pd.Series(x) < 0).mean())),
            overprediction_rate=("residual_predicted_minus_actual", lambda x: float((pd.Series(x) > 0).mean())),
        )
        .reset_index()
        .rename(columns={"release_year_us": "group"})
    )
    summary = pd.concat([overall, by_year], ignore_index=True)

    largest = _attach_identity_context(frame, outcomes, backbone, core)
    cols = [
        "film_id", "imdb_id", "title", "release_year_us", "critic_score", "audience_score", "score_gap",
        "actual_score_gap", "predicted_score_gap", "residual_predicted_minus_actual", "absolute_error",
        "runtime_minutes", "language_english", "language_missing", "mpa_rating_group", "tmdb_release_pattern",
    ]
    largest = largest.sort_values(["absolute_error", "film_id"], ascending=[False, True], kind="stable")
    return summary, frame, largest.loc[:, [c for c in cols if c in largest.columns]].head(top_n).reset_index(drop=True)


def outcome_shift_validation_to_test_v01(
    validation_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    validation_ids = validation_predictions.loc[validation_predictions["task_id"].eq("primary_gap_direction_t10"), "film_id"]
    test_ids = final_predictions.loc[final_predictions["task_id"].eq("primary_gap_direction_t10"), "film_id"]
    periods = {
        "validation_2015_2018": outcomes.loc[outcomes["film_id"].isin(set(validation_ids))].copy(),
        "final_test_2019_2023": outcomes.loc[outcomes["film_id"].isin(set(test_ids))].copy(),
    }
    rows: list[dict[str, object]] = []
    for period, frame in periods.items():
        for label in PRIMARY_GAP_CLASSES:
            rows.append({
                "period": period,
                "measure": "gap_direction_class_rate",
                "level": label,
                "value": float(frame["gap_direction_class"].astype(str).eq(label).mean()),
                "film_count": int(len(frame)),
            })
        rows.extend([
            {"period": period, "measure": "polarization_rate", "level": "true", "value": float(frame["is_polarized"].astype(bool).mean()), "film_count": int(len(frame))},
            {"period": period, "measure": "score_gap_mean", "level": "all", "value": float(pd.to_numeric(frame["score_gap"]).mean()), "film_count": int(len(frame))},
            {"period": period, "measure": "score_gap_median", "level": "all", "value": float(pd.to_numeric(frame["score_gap"]).median()), "film_count": int(len(frame))},
            {"period": period, "measure": "critic_score_mean", "level": "all", "value": float(pd.to_numeric(frame["critic_score"]).mean()), "film_count": int(len(frame))},
            {"period": period, "measure": "audience_score_mean", "level": "all", "value": float(pd.to_numeric(frame["audience_score"]).mean()), "film_count": int(len(frame))},
        ])
    long = pd.DataFrame(rows)
    val = long.loc[long["period"].eq("validation_2015_2018")].set_index(["measure", "level"])["value"]
    test = long.loc[long["period"].eq("final_test_2019_2023")].set_index(["measure", "level"])["value"]
    long["test_minus_validation"] = long.apply(
        lambda r: float(test.loc[(r["measure"], r["level"])] - val.loc[(r["measure"], r["level"])]), axis=1
    )
    return long.sort_values(["measure", "level", "period"], kind="stable").reset_index(drop=True)


def _pooled_sd(a: pd.Series, b: pd.Series) -> float:
    av = pd.to_numeric(a, errors="coerce").dropna().astype(float)
    bv = pd.to_numeric(b, errors="coerce").dropna().astype(float)
    if len(av) < 2 or len(bv) < 2:
        return np.nan
    return float(math.sqrt((av.var(ddof=1) + bv.var(ddof=1)) / 2.0))


def core_predictor_shift_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _require_columns(assignments, ["film_id", "split"], "Phase 1C assignments")
    merged = core.merge(assignments[["film_id", "split"]], on="film_id", how="inner", validate="one_to_one")
    val = merged.loc[merged["split"].eq("validation")].copy()
    test = merged.loc[merged["split"].eq("test")].copy()
    if len(val) != PHASE3A_V01_EXPECTED_VALIDATION_ROWS or len(test) != PHASE3A_V01_EXPECTED_TEST_ROWS:
        raise ValueError("Phase 3A predictor-shift split counts changed")
    roles = core_feature_roles_v01(core.columns)
    summary_rows: list[dict[str, object]] = []
    level_rows: list[dict[str, object]] = []

    for feature in roles["numeric"]:
        a = pd.to_numeric(val[feature], errors="coerce")
        b = pd.to_numeric(test[feature], errors="coerce")
        sd = _pooled_sd(a, b)
        diff = float(b.mean() - a.mean())
        summary_rows.append({
            "feature": feature,
            "feature_role": "numeric",
            "validation_mean_or_rate": float(a.mean()),
            "final_test_mean_or_rate": float(b.mean()),
            "test_minus_validation": diff,
            "standardized_mean_difference_test_minus_validation": diff / sd if sd and not math.isnan(sd) else np.nan,
            "total_variation_distance": np.nan,
            "validation_missing_rate": float(a.isna().mean()),
            "final_test_missing_rate": float(b.isna().mean()),
            "structural_time_feature": feature == "release_year_us",
        })

    for feature in roles["binary"]:
        a = val[feature].fillna(False).astype(bool).astype(float)
        b = test[feature].fillna(False).astype(bool).astype(float)
        p_pool = (a.mean() + b.mean()) / 2.0
        denom = math.sqrt(p_pool * (1.0 - p_pool)) if 0 < p_pool < 1 else np.nan
        diff = float(b.mean() - a.mean())
        summary_rows.append({
            "feature": feature,
            "feature_role": "binary",
            "validation_mean_or_rate": float(a.mean()),
            "final_test_mean_or_rate": float(b.mean()),
            "test_minus_validation": diff,
            "standardized_mean_difference_test_minus_validation": diff / denom if denom and not math.isnan(denom) else np.nan,
            "total_variation_distance": abs(diff),
            "validation_missing_rate": 0.0,
            "final_test_missing_rate": 0.0,
            "structural_time_feature": False,
        })

    for feature in roles["categorical"]:
        a = val[feature].astype("string").fillna("<missing>").replace("", "<missing>")
        b = test[feature].astype("string").fillna("<missing>").replace("", "<missing>")
        levels = sorted(set(a.astype(str)) | set(b.astype(str)))
        pa = a.astype(str).value_counts(normalize=True)
        pb = b.astype(str).value_counts(normalize=True)
        tvd = 0.5 * sum(abs(float(pb.get(level, 0.0)) - float(pa.get(level, 0.0))) for level in levels)
        summary_rows.append({
            "feature": feature,
            "feature_role": "categorical",
            "validation_mean_or_rate": np.nan,
            "final_test_mean_or_rate": np.nan,
            "test_minus_validation": np.nan,
            "standardized_mean_difference_test_minus_validation": np.nan,
            "total_variation_distance": float(tvd),
            "validation_missing_rate": float(a.eq("<missing>").mean()),
            "final_test_missing_rate": float(b.eq("<missing>").mean()),
            "structural_time_feature": False,
        })
        for level in levels:
            vr = float(pa.get(level, 0.0))
            tr = float(pb.get(level, 0.0))
            level_rows.append({
                "feature": feature,
                "level": level,
                "validation_rate": vr,
                "final_test_rate": tr,
                "test_minus_validation_rate": tr - vr,
                "appears_only_in_final_test": level not in set(a.astype(str)),
            })
    summary = pd.DataFrame(summary_rows)
    levels = pd.DataFrame(level_rows)
    return summary.sort_values(["feature_role", "feature"], kind="stable").reset_index(drop=True), levels.sort_values(["feature", "level"], kind="stable").reset_index(drop=True)


def _runtime_band(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    return pd.cut(x, bins=[-np.inf, 90, 120, np.inf], labels=["<=90", "91-120", ">120"], right=True).astype("string").fillna("<missing>")


def _genre_count_band(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce")
    out = pd.Series("<missing>", index=values.index, dtype="string")
    out.loc[x.eq(0)] = "0"
    out.loc[x.eq(1)] = "1"
    out.loc[x.eq(2)] = "2"
    out.loc[x.ge(3)] = "3+"
    return out


def _language_group(core: pd.DataFrame) -> pd.Series:
    missing = core["language_missing"].fillna(False).astype(bool)
    english = core["language_english"].fillna(False).astype(bool)
    out = pd.Series("non_english", index=core.index, dtype="string")
    out.loc[english] = "english"
    out.loc[missing] = "missing"
    return out


def _primary_metric_for_subset(task_id: str, subset: pd.DataFrame) -> tuple[float, int]:
    if task_id == "primary_gap_direction_t10":
        y = subset["actual_gap_direction"].astype(str).to_numpy()
        p = subset["predicted_gap_direction"].astype(str).to_numpy()
        coverage = len(set(y))
        value = f1_score(y, p, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0)
        return float(value), coverage
    if task_id == "secondary_polarization_binary":
        y = subset["actual_is_polarized"].astype(str).str.casefold().eq("true").to_numpy()
        p = subset["predicted_is_polarized"].astype(str).str.casefold().eq("true").to_numpy()
        coverage = len(set(y.tolist()))
        if coverage < 2:
            return np.nan, coverage
        return float(balanced_accuracy_score(y, p)), coverage
    y = pd.to_numeric(subset["actual_score_gap"], errors="raise").to_numpy(dtype=float)
    p = pd.to_numeric(subset["predicted_score_gap"], errors="raise").to_numpy(dtype=float)
    return float(mean_absolute_error(y, p)), 1


def subgroup_performance_v01(
    final_predictions: pd.DataFrame,
    core: pd.DataFrame,
    *,
    min_rows: int = PHASE3A_V01_MIN_SUBGROUP_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive post-primary subgroup diagnostics using only frozen core predictors."""
    test_ids = set(final_predictions.loc[final_predictions["task_id"].eq("primary_gap_direction_t10"), "film_id"])
    core_test = core.loc[core["film_id"].isin(test_ids)].copy()
    if len(core_test) != PHASE3A_V01_EXPECTED_TEST_ROWS:
        raise ValueError("Phase 3A subgroup core frame does not match final-test film IDs")
    core_test["subgroup_release_year"] = pd.to_numeric(core_test["release_year_us"], errors="raise").astype(int).astype(str)
    core_test["subgroup_language"] = _language_group(core_test)
    core_test["subgroup_mpa"] = core_test["mpa_rating_group"].astype("string").fillna("<missing>")
    core_test["subgroup_release_pattern"] = core_test["tmdb_release_pattern"].astype("string").fillna("<missing>")
    core_test["subgroup_runtime_band"] = _runtime_band(core_test["runtime_minutes"])
    core_test["subgroup_genre_count"] = _genre_count_band(core_test["genre_count"])

    subgroup_defs = [
        ("release_year", "subgroup_release_year"),
        ("language_group", "subgroup_language"),
        ("mpa_rating_group", "subgroup_mpa"),
        ("tmdb_release_pattern", "subgroup_release_pattern"),
        ("runtime_band_minutes", "subgroup_runtime_band"),
        ("genre_count_band", "subgroup_genre_count"),
    ]
    rows: list[dict[str, object]] = []
    for task_id in TASK_ORDER:
        task_pred = final_predictions.loc[final_predictions["task_id"].eq(task_id)].merge(
            core_test, on=["film_id", "imdb_id", "release_year_us"], how="left", validate="one_to_one"
        )
        overall, _ = _primary_metric_for_subset(task_id, task_pred)
        direction = str(TASK_SPECS[task_id]["primary_metric_direction"])
        for family, column in subgroup_defs:
            for level, group in task_pred.groupby(column, dropna=False, sort=True):
                value, class_coverage = _primary_metric_for_subset(task_id, group)
                eligible = len(group) >= min_rows
                if task_id == "primary_gap_direction_t10":
                    eligible = eligible and class_coverage == 3
                elif task_id == "secondary_polarization_binary":
                    eligible = eligible and class_coverage == 2
                if not eligible:
                    value = np.nan
                delta = np.nan
                if eligible and not pd.isna(value):
                    delta = (value - overall) if direction == "maximize" else (overall - value)
                rows.append({
                    "task_id": task_id,
                    "subgroup_family": family,
                    "subgroup_level": str(level),
                    "film_count": int(len(group)),
                    "actual_class_coverage": int(class_coverage),
                    "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
                    "subgroup_primary_metric": value,
                    "overall_final_test_primary_metric": overall,
                    "difference_positive_is_better_than_overall": delta,
                    "minimum_rows_required": int(min_rows),
                    "eligible_for_descriptive_metric": bool(eligible),
                    "post_primary_exploratory": True,
                })

    genre_rows: list[dict[str, object]] = []
    genre_cols = sorted(c for c in core_test.columns if c.startswith("genre_") and c != "genre_count")
    for task_id in TASK_ORDER:
        task_pred = final_predictions.loc[final_predictions["task_id"].eq(task_id)].merge(
            core_test[["film_id", *genre_cols]], on="film_id", how="left", validate="one_to_one"
        )
        overall, _ = _primary_metric_for_subset(task_id, task_pred)
        direction = str(TASK_SPECS[task_id]["primary_metric_direction"])
        for feature in genre_cols:
            group = task_pred.loc[task_pred[feature].fillna(False).astype(bool)]
            value, class_coverage = _primary_metric_for_subset(task_id, group) if len(group) else (np.nan, 0)
            eligible = len(group) >= min_rows
            if task_id == "primary_gap_direction_t10":
                eligible = eligible and class_coverage == 3
            elif task_id == "secondary_polarization_binary":
                eligible = eligible and class_coverage == 2
            if not eligible:
                value = np.nan
            delta = np.nan
            if eligible and not pd.isna(value):
                delta = (value - overall) if direction == "maximize" else (overall - value)
            genre_rows.append({
                "task_id": task_id,
                "genre_feature": feature,
                "film_count": int(len(group)),
                "actual_class_coverage": int(class_coverage),
                "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
                "genre_primary_metric": value,
                "overall_final_test_primary_metric": overall,
                "difference_positive_is_better_than_overall": delta,
                "minimum_rows_required": int(min_rows),
                "eligible_for_descriptive_metric": bool(eligible),
                "post_primary_exploratory": True,
            })
    return pd.DataFrame(rows), pd.DataFrame(genre_rows)


def bootstrap_final_primary_metrics_v01(
    predictions: pd.DataFrame,
    *,
    replicates: int = PHASE3A_V01_BOOTSTRAP_REPLICATES,
    seed: int = PHASE3A_V01_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Deterministic post-primary bootstrap uncertainty from frozen predictions only."""
    rng = np.random.default_rng(seed)
    rows = []
    for task_id in TASK_ORDER:
        frame, y, pred, _ = _task_arrays(predictions, task_id)
        if task_id == "primary_gap_direction_t10":
            labels = np.asarray(PRIMARY_GAP_CLASSES, dtype=object)
            strata = [np.flatnonzero(y == label) for label in labels]
            observed = f1_score(y, pred, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0)
            values = np.empty(replicates, dtype=float)
            for i in range(replicates):
                idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
                values[i] = f1_score(y[idx], pred[idx], labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0)
        elif task_id == "secondary_polarization_binary":
            strata = [np.flatnonzero(y == False), np.flatnonzero(y == True)]
            observed = balanced_accuracy_score(y, pred)
            values = np.empty(replicates, dtype=float)
            for i in range(replicates):
                idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
                values[i] = balanced_accuracy_score(y[idx], pred[idx])
        else:
            n = len(y)
            observed = mean_absolute_error(y, pred)
            values = np.empty(replicates, dtype=float)
            for i in range(replicates):
                idx = rng.integers(0, n, size=n)
                values[i] = mean_absolute_error(y[idx], pred[idx])
        rows.append({
            "task_id": task_id,
            "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
            "observed_final_test_metric": float(observed),
            "bootstrap_replicates": int(replicates),
            "bootstrap_seed": int(seed),
            "bootstrap_mean": float(values.mean()),
            "bootstrap_sd": float(values.std(ddof=1)),
            "percentile_95_ci_lower": float(np.quantile(values, 0.025)),
            "percentile_95_ci_upper": float(np.quantile(values, 0.975)),
            "stratified_by_actual_class_for_classification": task_id != "secondary_score_gap_regression",
            "post_primary_descriptive_uncertainty": True,
        })
    return pd.DataFrame(rows)


def diagnostic_scope_registry_v01() -> pd.DataFrame:
    rows = [
        ("results_timeline", "descriptive", "Consolidates already-recorded Phase 2A/2B/2C primary metrics; no selection."),
        ("final_metric_bootstrap_ci", "post_primary_descriptive", "Uncertainty from resampling frozen predictions only; no refit."),
        ("classification_confusion_and_per_class", "descriptive", "Error composition of locked final predictions."),
        ("classification_confidence_bins", "post_primary_diagnostic", "Describes confidence versus correctness; not calibration fitting."),
        ("polarization_probability_bins", "post_primary_diagnostic", "Describes predicted probabilities versus observed rates; not calibration fitting."),
        ("regression_residuals", "descriptive", "Residual magnitude, bias, year pattern, and largest locked errors."),
        ("outcome_shift", "post_primary_diagnostic", "Describes validation-to-test outcome distribution change."),
        ("core_predictor_shift", "post_primary_diagnostic", "Describes validation-to-test covariate distribution change."),
        ("subgroup_performance", "post_primary_exploratory", "Performance slices using predictor-defined groups; cannot redefine primary result."),
        ("genre_performance", "post_primary_exploratory", "All preexisting core genre indicators examined without selection."),
        ("model_refit_or_retuning", "prohibited_in_phase3a", "No estimator fitting or parameter search is permitted."),
        ("threshold_or_calibration_fit", "prohibited_in_phase3a", "No threshold tuning or calibration transformation is fitted."),
        ("feature_or_model_family_selection", "prohibited_in_phase3a", "Final-test diagnostics cannot alter the primary specification."),
    ]
    return pd.DataFrame(rows, columns=["diagnostic", "status", "definition"])


def phase3a_design_compliance_v01(
    *,
    final_test_rows: int,
    validation_rows: int,
    core_features: int,
    bootstrap_replicates: int,
) -> dict[str, object]:
    return {
        "phase": PHASE3A_V01_VERSION,
        "primary_test_already_consumed_before_phase3a": True,
        "primary_model_specifications_locked": True,
        "validation_rows_analyzed": int(validation_rows),
        "final_test_rows_analyzed": int(final_test_rows),
        "core_predictor_features_available_for_diagnostics": int(core_features),
        "model_fits_performed": 0,
        "hyperparameter_search_performed": False,
        "feature_selection_performed": False,
        "model_family_selection_performed": False,
        "classification_threshold_tuned": False,
        "probability_calibration_fitted": False,
        "class_weight_changes_performed": False,
        "secondary_predictor_models_fitted": False,
        "primary_metrics_recomputed_only_from_frozen_predictions_for_integrity": True,
        "bootstrap_replicates_from_frozen_predictions": int(bootstrap_replicates),
        "subgroup_diagnostics_are_post_primary_exploratory": True,
        "predictor_shift_diagnostics_are_post_primary_descriptive": True,
        "future_model_changes_must_remain_labeled_sensitivity_or_exploratory": True,
        "primary_conclusions_may_not_be_redefined_from_phase3a": True,
    }
