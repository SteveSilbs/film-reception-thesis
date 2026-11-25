from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)

from .labels import classify_gap_direction
from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import (
    ModelConfig,
    TASK_SPECS,
    _binary_positive_probability,
    _coerce_predictors,
    _evaluate_predictions,
    _multiclass_probability_matrix,
    _pipeline_for_config,
    core_feature_roles_v01,
)
from .phase2b import build_phase2b_train_validation_frames_v01
from .phase2c import build_phase2c_development_test_frames_v01, frozen_phase2b_final_configs_v01

PHASE3B_V01_VERSION = "interpretive_figures_tables_post_primary_sensitivity_v0.1"
PHASE3B_V01_EXPECTED_ROWS = 13_180
PHASE3B_V01_EXPECTED_VALIDATION_ROWS = 2_297
PHASE3B_V01_EXPECTED_TEST_ROWS = 1_881
PHASE3B_V01_EXPECTED_CORE_FEATURES = 37
PHASE3B_V01_SENSITIVITY_THRESHOLDS = (5, 15)
PHASE3B_V01_PRIMARY_THRESHOLD = 10
PHASE3B_V01_REVIEW_SUPPORT_THRESHOLDS = (5, 10, 20, 40)
PHASE3B_V01_PERMUTATION_REPEATS = 20
PHASE3B_V01_RANDOM_SEED = 750
PHASE3B_V01_POST_PRIMARY_MODEL_FITS = 10
PHASE3B_V01_FIGURE_DPI = 300

TASK_ORDER = (
    "primary_gap_direction_t10",
    "secondary_score_gap_regression",
    "secondary_polarization_binary",
)


@dataclass(frozen=True)
class InterpretiveRefitResult:
    period: str
    task_id: str
    model_id: str
    config_id: str
    primary_metric_name: str
    primary_metric_value: float
    model: object
    x_eval: pd.DataFrame
    y_eval: pd.Series


def _require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")


def _primary_metric(task_id: str, y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    if task_id == "primary_gap_direction_t10":
        return float(
            f1_score(
                np.asarray(y_true).astype(str),
                np.asarray(y_pred).astype(str),
                labels=list(PRIMARY_GAP_CLASSES),
                average="macro",
                zero_division=0,
            )
        )
    if task_id == "secondary_polarization_binary":
        return float(balanced_accuracy_score(np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)))
    return float(mean_absolute_error(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)))


def validate_post_primary_handoff_v01(
    phase2c_consumption: dict[str, object],
    phase2c_compliance: dict[str, object],
    phase3a_compliance: dict[str, object],
) -> None:
    """Require the primary test to be consumed and locked before Phase 3B sensitivity work."""
    if phase2c_consumption.get("status") != "primary_final_test_consumed_and_model_specifications_locked":
        raise ValueError("Phase 3B requires the consumed Phase 2C primary final test")
    if bool(phase2c_consumption.get("primary_test_results_may_change_model_specification")):
        raise ValueError("Phase 3B found permission to alter the primary model after test")
    if not bool(phase2c_compliance.get("primary_model_specifications_remain_locked_after_test")):
        raise ValueError("Phase 3B requires the Phase 2C specifications to remain locked")
    if not bool(phase3a_compliance.get("primary_model_specifications_locked")):
        raise ValueError("Phase 3B requires the Phase 3A post-primary lock")
    if int(phase3a_compliance.get("model_fits_performed", -1)) != 0:
        raise ValueError("Phase 3B expected Phase 3A to be model-free")
    if not bool(phase3a_compliance.get("future_model_changes_must_remain_labeled_sensitivity_or_exploratory")):
        raise ValueError("Phase 3B requires later model work to be labeled sensitivity/exploratory")


def primary_results_table_v01(
    timeline: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    """Compact result table for figures/manuscript assembly; no new inference."""
    _require_columns(
        timeline,
        ["task_id", "stage", "period", "primary_metric_name", "primary_metric_value"],
        "Phase 3A results timeline",
    )
    _require_columns(
        bootstrap,
        ["task_id", "percentile_95_ci_lower", "percentile_95_ci_upper"],
        "Phase 3A bootstrap intervals",
    )
    out = timeline.copy()
    ci = bootstrap[["task_id", "percentile_95_ci_lower", "percentile_95_ci_upper"]].copy()
    out = out.merge(ci, on="task_id", how="left", validate="many_to_one")
    is_final = out["stage"].astype(str).eq("phase2c_final_test")
    out.loc[~is_final, ["percentile_95_ci_lower", "percentile_95_ci_upper"]] = np.nan
    out["status"] = np.where(is_final, "locked_primary_final_test", "historical_model_development_reference")
    return out.sort_values(["task_id", "stage"], kind="stable").reset_index(drop=True)


def key_drift_table_v01(
    outcome_shift: pd.DataFrame,
    predictor_shift: pd.DataFrame,
    categorical_shift: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    outcome_wanted = {
        "audience_score_mean",
        "critic_score_mean",
        "score_gap_mean",
        "polarization_rate",
        "gap_direction_class_rate",
    }
    for row in outcome_shift.itertuples(index=False):
        if str(row.measure) not in outcome_wanted or not str(row.period).startswith("final_test"):
            continue
        rows.append({
            "diagnostic_family": "outcome_shift",
            "feature_or_measure": str(row.measure),
            "level": str(row.level),
            "validation_value": float(row.value) - float(row.test_minus_validation),
            "final_test_value": float(row.value),
            "test_minus_validation": float(row.test_minus_validation),
            "standardized_or_tv_distance": np.nan,
            "interpretation_status": "post_primary_descriptive",
        })

    nonstruct = predictor_shift.loc[~predictor_shift["structural_time_feature"].astype(bool)].copy()
    nonstruct["abs_smd"] = pd.to_numeric(nonstruct["standardized_mean_difference_test_minus_validation"], errors="coerce").abs()
    numeric_top = nonstruct.loc[nonstruct["feature_role"].isin(["numeric", "binary"])].nlargest(8, "abs_smd")
    for row in numeric_top.itertuples(index=False):
        rows.append({
            "diagnostic_family": "predictor_shift",
            "feature_or_measure": str(row.feature),
            "level": "",
            "validation_value": float(row.validation_mean_or_rate),
            "final_test_value": float(row.final_test_mean_or_rate),
            "test_minus_validation": float(row.test_minus_validation),
            "standardized_or_tv_distance": float(row.standardized_mean_difference_test_minus_validation),
            "interpretation_status": "post_primary_descriptive",
        })

    cats = predictor_shift.loc[predictor_shift["feature_role"].eq("categorical")].copy()
    cats = cats.sort_values("total_variation_distance", ascending=False, kind="stable").head(5)
    for row in cats.itertuples(index=False):
        rows.append({
            "diagnostic_family": "categorical_distribution_shift",
            "feature_or_measure": str(row.feature),
            "level": "all_levels",
            "validation_value": np.nan,
            "final_test_value": np.nan,
            "test_minus_validation": np.nan,
            "standardized_or_tv_distance": float(row.total_variation_distance),
            "interpretation_status": "post_primary_descriptive",
        })

    # Keep the largest level shifts visible even if their parent variable already appears above.
    cat_levels = categorical_shift.assign(
        abs_change=pd.to_numeric(categorical_shift["test_minus_validation_rate"], errors="coerce").abs()
    ).nlargest(8, "abs_change")
    for row in cat_levels.itertuples(index=False):
        rows.append({
            "diagnostic_family": "categorical_level_shift",
            "feature_or_measure": str(row.feature),
            "level": str(row.level),
            "validation_value": float(row.validation_rate),
            "final_test_value": float(row.final_test_rate),
            "test_minus_validation": float(row.test_minus_validation_rate),
            "standardized_or_tv_distance": np.nan,
            "interpretation_status": "post_primary_descriptive",
        })
    return pd.DataFrame(rows)


def _frozen_primary_config(final_specs: dict[str, object]) -> ModelConfig:
    configs = frozen_phase2b_final_configs_v01(final_specs)
    matches = [c for c in configs if c.task_id == "primary_gap_direction_t10"]
    if len(matches) != 1:
        raise ValueError("Phase 3B expected exactly one frozen primary classification specification")
    return matches[0]


def _sensitivity_labels(score_gap: pd.Series, threshold: int) -> pd.Series:
    return pd.Series(
        classify_gap_direction(pd.to_numeric(score_gap, errors="raise").to_numpy(dtype=float), threshold=float(threshold)),
        index=score_gap.index,
        dtype="string",
    )


def run_gap_threshold_sensitivity_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
    final_specs: dict[str, object],
    phase2b_scores: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    *,
    sensitivity_thresholds: Iterable[int] = PHASE3B_V01_SENSITIVITY_THRESHOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Post-primary T=5/T=15 robustness using the frozen T=10 HGB specification.

    Each non-primary threshold is fit separately on the era-appropriate development data.
    Hyperparameters are never retuned. T=10 rows are copied from locked Phase 2B/2C scores.
    """
    primary_config = _frozen_primary_config(final_specs)
    roles = core_feature_roles_v01(core.columns)
    train, validation = build_phase2b_train_validation_frames_v01(core, assignments, outcomes)
    development, test = build_phase2c_development_test_frames_v01(core, assignments, outcomes)

    rows: list[dict[str, object]] = []
    per_class_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []

    # Locked primary T=10 references: do not refit for this table.
    for period, source in [("validation_2015_2018", phase2b_scores), ("final_test_2019_2023", phase2c_scores)]:
        rec = source.loc[source["task_id"].astype(str).eq("primary_gap_direction_t10")]
        if period.startswith("validation"):
            rec = rec.loc[
                rec["model_id"].astype(str).eq(primary_config.model_id)
                & rec["config_id"].astype(str).eq(primary_config.config_id)
            ]
        if len(rec) != 1:
            raise ValueError(f"Phase 3B expected one locked T=10 reference row for {period}; observed {len(rec)}")
        r = rec.iloc[0]
        rows.append({
            "threshold_points": 10,
            "period": period,
            "model_id": primary_config.model_id,
            "config_id": primary_config.config_id,
            "fit_rows": 9_002 if period.startswith("validation") else 11_299,
            "evaluation_rows": 2_297 if period.startswith("validation") else 1_881,
            "macro_f1": float(r["macro_f1"]),
            "balanced_accuracy": float(r["balanced_accuracy"]),
            "accuracy": float(r["accuracy"]),
            "source": "locked_primary_T10_reference_no_phase3b_refit",
            "post_primary_sensitivity": False,
        })

    x_train = _coerce_predictors(train, roles)
    x_val = _coerce_predictors(validation, roles)
    x_dev = _coerce_predictors(development, roles)
    x_test = _coerce_predictors(test, roles)

    for threshold in sorted(set(int(x) for x in sensitivity_thresholds)):
        if threshold == PHASE3B_V01_PRIMARY_THRESHOLD:
            continue
        for period, fit_frame, eval_frame, x_fit, x_eval in [
            ("validation_2015_2018", train, validation, x_train, x_val),
            ("final_test_2019_2023", development, test, x_dev, x_test),
        ]:
            y_fit = _sensitivity_labels(fit_frame["score_gap"], threshold)
            y_eval = _sensitivity_labels(eval_frame["score_gap"], threshold)
            if set(y_fit.astype(str)) != set(PRIMARY_GAP_CLASSES) or set(y_eval.astype(str)) != set(PRIMARY_GAP_CLASSES):
                raise ValueError(f"Phase 3B T={threshold} {period} lacks a reception class")

            config = ModelConfig(
                task_id="primary_gap_direction_t10",
                model_id=primary_config.model_id,
                config_id=f"{primary_config.config_id}_target_t{threshold}",
                params=dict(primary_config.params),
            )
            model = _pipeline_for_config(config, roles)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_fit, y_fit)
            for warning in caught:
                warning_rows.append({
                    "analysis": "gap_threshold_sensitivity",
                    "threshold_points": threshold,
                    "period": period,
                    "warning_category": warning.category.__name__,
                    "warning_message": str(warning.message),
                    "is_convergence_warning": issubclass(warning.category, ConvergenceWarning),
                })
            pred = model.predict(x_eval)
            prob = _multiclass_probability_matrix(model, x_eval)
            metrics, per_class = _evaluate_predictions("primary_gap_direction_t10", y_eval, pred, prob)
            rows.append({
                "threshold_points": threshold,
                "period": period,
                "model_id": primary_config.model_id,
                "config_id": config.config_id,
                "fit_rows": int(len(fit_frame)),
                "evaluation_rows": int(len(eval_frame)),
                "macro_f1": float(metrics["macro_f1"]),
                "balanced_accuracy": float(metrics["balanced_accuracy"]),
                "accuracy": float(metrics["accuracy"]),
                "source": "post_primary_fixed_specification_target_definition_sensitivity",
                "post_primary_sensitivity": True,
            })
            for rec in per_class:
                per_class_rows.append({
                    "threshold_points": threshold,
                    "period": period,
                    **rec,
                    "post_primary_sensitivity": True,
                })

    score_df = pd.DataFrame(rows).sort_values(["period", "threshold_points"], kind="stable").reset_index(drop=True)
    eval_frames = {"validation_2015_2018": validation, "final_test_2019_2023": test}
    for idx, row in score_df.iterrows():
        labels = _sensitivity_labels(eval_frames[str(row["period"])]["score_gap"], int(row["threshold_points"]))
        counts = labels.value_counts()
        total = len(labels)
        for label in PRIMARY_GAP_CLASSES:
            score_df.loc[idx, f"{label}_count"] = int(counts.get(label, 0))
            score_df.loc[idx, f"{label}_rate"] = float(counts.get(label, 0) / total)
    for label in PRIMARY_GAP_CLASSES:
        score_df[f"{label}_count"] = score_df[f"{label}_count"].astype(int)

    class_df = pd.DataFrame(per_class_rows).sort_values(
        ["period", "threshold_points", "class_label"], kind="stable"
    ).reset_index(drop=True)
    warning_df = pd.DataFrame(
        warning_rows,
        columns=[
            "analysis", "threshold_points", "period", "warning_category", "warning_message", "is_convergence_warning"
        ],
    )
    return score_df, class_df, warning_df


def _task_prediction_metric(frame: pd.DataFrame, task_id: str) -> float:
    if frame.empty:
        return float("nan")
    if task_id == "primary_gap_direction_t10":
        return float(
            f1_score(
                frame["actual_gap_direction"].astype(str),
                frame["predicted_gap_direction"].astype(str),
                labels=list(PRIMARY_GAP_CLASSES),
                average="macro",
                zero_division=0,
            )
        )
    if task_id == "secondary_polarization_binary":
        y = frame["actual_is_polarized"].astype(str).str.casefold().eq("true")
        p = frame["predicted_is_polarized"].astype(str).str.casefold().eq("true")
        if y.nunique() < 2:
            return float("nan")
        return float(balanced_accuracy_score(y, p))
    return float(
        mean_absolute_error(
            pd.to_numeric(frame["actual_score_gap"], errors="raise"),
            pd.to_numeric(frame["predicted_score_gap"], errors="raise"),
        )
    )


def review_support_sensitivity_v01(
    phase0: pd.DataFrame,
    selected_validation_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    *,
    thresholds: Iterable[int] = PHASE3B_V01_REVIEW_SUPPORT_THRESHOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate frozen predictions after filtering on archived critic-review support.

    The archived review count is never used as a predictor. This is an asymmetric critic-score
    reliability diagnostic; the source has no corresponding audience-rating count.
    """
    _require_columns(
        phase0,
        ["film_id", "critic_review_support_available", "archived_critic_review_count", "archived_critic_review_count_band"],
        "Canonical Phase 0 review-support fields",
    )
    support = phase0[[
        "film_id",
        "critic_review_support_available",
        "archived_critic_review_count",
        "archived_critic_review_count_band",
    ]].copy()
    if support["film_id"].duplicated().any():
        raise ValueError("Phase 3B Phase 0 review-support table must be unique by film_id")
    support["archived_critic_review_count"] = pd.to_numeric(support["archived_critic_review_count"], errors="coerce")

    rows: list[dict[str, object]] = []
    band_rows: list[dict[str, object]] = []
    for period, predictions in [
        ("validation_2015_2018", selected_validation_predictions),
        ("final_test_2019_2023", final_predictions),
    ]:
        merged = predictions.merge(support, on="film_id", how="left", validate="many_to_one")
        for task_id in TASK_ORDER:
            task = merged.loc[merged["task_id"].astype(str).eq(task_id)].copy()
            if task.empty:
                raise ValueError(f"Phase 3B review-support sensitivity missing {task_id} in {period}")
            baseline = _task_prediction_metric(task, task_id)
            direction = "minimize" if task_id == "secondary_score_gap_regression" else "maximize"
            rows.append({
                "period": period,
                "task_id": task_id,
                "minimum_archived_critic_reviews": 0,
                "film_count": int(len(task)),
                "pct_period_retained": 100.0,
                "support_available_rate": float(task["archived_critic_review_count"].notna().mean()),
                "primary_metric_name": TASK_SPECS[task_id]["primary_metric"],
                "primary_metric_value": baseline,
                "difference_vs_all_positive_is_better": 0.0,
                "selection_direction": direction,
                "critic_support_filter_is_predictor": False,
                "post_primary_reliability_sensitivity": True,
            })
            for threshold in sorted(set(int(x) for x in thresholds)):
                subset = task.loc[task["archived_critic_review_count"].ge(threshold)].copy()
                metric = _task_prediction_metric(subset, task_id)
                if direction == "minimize":
                    improvement = baseline - metric
                else:
                    improvement = metric - baseline
                rows.append({
                    "period": period,
                    "task_id": task_id,
                    "minimum_archived_critic_reviews": threshold,
                    "film_count": int(len(subset)),
                    "pct_period_retained": 100.0 * len(subset) / len(task),
                    "support_available_rate": float(subset["archived_critic_review_count"].notna().mean()) if len(subset) else np.nan,
                    "primary_metric_name": TASK_SPECS[task_id]["primary_metric"],
                    "primary_metric_value": metric,
                    "difference_vs_all_positive_is_better": float(improvement),
                    "selection_direction": direction,
                    "critic_support_filter_is_predictor": False,
                    "post_primary_reliability_sensitivity": True,
                })

            # Final-test band detail only: validation bands are redundant with the threshold table.
            if period == "final_test_2019_2023":
                for band, group in task.groupby(task["archived_critic_review_count_band"].fillna("not_available"), dropna=False):
                    metric = _task_prediction_metric(group, task_id)
                    band_rows.append({
                        "task_id": task_id,
                        "archived_critic_review_count_band": str(band),
                        "film_count": int(len(group)),
                        "primary_metric_name": TASK_SPECS[task_id]["primary_metric"],
                        "primary_metric_value": metric,
                        "minimum_rows_50_met": bool(len(group) >= 50),
                        "post_primary_reliability_sensitivity": True,
                    })

    return (
        pd.DataFrame(rows).sort_values(["task_id", "period", "minimum_archived_critic_reviews"], kind="stable").reset_index(drop=True),
        pd.DataFrame(band_rows).sort_values(["task_id", "archived_critic_review_count_band"], kind="stable").reset_index(drop=True),
    )


def top_error_review_support_enrichment_v01(
    phase0: pd.DataFrame,
    high_conf_errors: pd.DataFrame,
    regression_largest_errors: pd.DataFrame,
    final_predictions: pd.DataFrame,
) -> pd.DataFrame:
    support = phase0[["film_id", "archived_critic_review_count"]].copy()
    support["archived_critic_review_count"] = pd.to_numeric(support["archived_critic_review_count"], errors="coerce")
    all_ids = final_predictions.loc[
        final_predictions["task_id"].astype(str).eq("primary_gap_direction_t10"), ["film_id"]
    ].drop_duplicates()
    groups = {
        "all_final_test_films": all_ids,
        "primary_top_high_confidence_errors": high_conf_errors[["film_id"]].drop_duplicates(),
        "regression_top_largest_errors": regression_largest_errors[["film_id"]].drop_duplicates(),
    }
    rows = []
    for name, ids in groups.items():
        frame = ids.merge(support, on="film_id", how="left", validate="one_to_one")
        n = pd.to_numeric(frame["archived_critic_review_count"], errors="coerce")
        available = n.dropna()
        rows.append({
            "error_set": name,
            "film_count": int(len(frame)),
            "support_available_count": int(n.notna().sum()),
            "support_available_pct": 100.0 * float(n.notna().mean()),
            "median_archived_critic_reviews": float(n.median()) if n.notna().any() else np.nan,
            "mean_archived_critic_reviews": float(n.mean()) if n.notna().any() else np.nan,
            "pct_support_available_with_lt5_reviews": 100.0 * float(available.lt(5).mean()) if len(available) else np.nan,
            "pct_support_available_with_lt10_reviews": 100.0 * float(available.lt(10).mean()) if len(available) else np.nan,
            "pct_support_available_with_lt20_reviews": 100.0 * float(available.lt(20).mean()) if len(available) else np.nan,
            "pct_support_available_with_lt40_reviews": 100.0 * float(available.lt(40).mean()) if len(available) else np.nan,
            "post_primary_reliability_diagnostic": True,
        })
    return pd.DataFrame(rows)


def _metric_scorer(task_id: str):
    """Return an estimator-level scorer for sklearn permutation importance.

    Use explicit callables rather than ``make_scorer`` here. Some sklearn
    versions propagate the default binary ``pos_label=1`` through a scorer
    even when ``f1_score`` is configured for macro-averaged multiclass labels.
    That breaks our string-valued three-class target. An estimator-level
    callable avoids that binary-response machinery and evaluates exactly the
    primary metric frozen for each Phase 1C task.
    """
    if task_id == "primary_gap_direction_t10":
        def score_multiclass(estimator, x, y):
            pred = estimator.predict(x)
            return float(
                f1_score(
                    np.asarray(y).astype(str),
                    np.asarray(pred).astype(str),
                    labels=list(PRIMARY_GAP_CLASSES),
                    average="macro",
                    zero_division=0,
                )
            )
        return score_multiclass
    if task_id == "secondary_polarization_binary":
        def score_binary(estimator, x, y):
            pred = estimator.predict(x)
            return float(balanced_accuracy_score(np.asarray(y), np.asarray(pred)))
        return score_binary
    if task_id == "secondary_score_gap_regression":
        def score_regression(estimator, x, y):
            pred = estimator.predict(x)
            return -float(mean_absolute_error(np.asarray(y), np.asarray(pred)))
        return score_regression
    raise KeyError(f"Unknown Phase 3B task for scorer: {task_id}")


def exact_refit_for_interpretability_v01(
    fit_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    core_columns: Iterable[str],
    config: ModelConfig,
    expected_primary_metric: float,
    *,
    period: str,
    tolerance: float = 1e-10,
) -> InterpretiveRefitResult:
    roles = core_feature_roles_v01(core_columns)
    x_fit = _coerce_predictors(fit_frame, roles)
    x_eval = _coerce_predictors(eval_frame, roles)
    spec = TASK_SPECS[config.task_id]
    y_fit = fit_frame[str(spec["target"])]
    y_eval = eval_frame[str(spec["target"])]
    if spec["problem_type"] == "binary_classification":
        y_fit = y_fit.astype(bool)
        y_eval = y_eval.astype(bool)
    elif spec["problem_type"] == "multiclass_classification":
        y_fit = y_fit.astype(str)
        y_eval = y_eval.astype(str)
    else:
        y_fit = pd.to_numeric(y_fit, errors="raise")
        y_eval = pd.to_numeric(y_eval, errors="raise")

    model = _pipeline_for_config(config, roles)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_fit, y_fit)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise ValueError(f"Phase 3B exact interpretive refit generated convergence warning for {config.task_id}")
    pred = model.predict(x_eval)
    observed = _primary_metric(config.task_id, y_eval, pred)
    if not math.isclose(observed, float(expected_primary_metric), rel_tol=0, abs_tol=tolerance):
        raise ValueError(
            f"Phase 3B exact refit did not reproduce locked {period} metric for {config.task_id}: "
            f"expected={expected_primary_metric} observed={observed}"
        )
    return InterpretiveRefitResult(
        period=period,
        task_id=config.task_id,
        model_id=config.model_id,
        config_id=config.config_id,
        primary_metric_name=str(TASK_SPECS[config.task_id]["primary_metric"]),
        primary_metric_value=observed,
        model=model,
        x_eval=x_eval,
        y_eval=y_eval,
    )


def permutation_importance_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
    final_specs: dict[str, object],
    phase2b_scores: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    *,
    repeats: int = PHASE3B_V01_PERMUTATION_REPEATS,
    seed: int = PHASE3B_V01_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permutation importance on exact frozen-specification refits for validation and test eras."""
    configs = frozen_phase2b_final_configs_v01(final_specs)
    train, validation = build_phase2b_train_validation_frames_v01(core, assignments, outcomes)
    development, test = build_phase2c_development_test_frames_v01(core, assignments, outcomes)
    rows: list[dict[str, object]] = []
    refit_rows: list[dict[str, object]] = []
    for config in configs:
        val_expected_rows = phase2b_scores.loc[
            phase2b_scores["task_id"].astype(str).eq(config.task_id)
            & phase2b_scores["model_id"].astype(str).eq(config.model_id)
            & phase2b_scores["config_id"].astype(str).eq(config.config_id)
        ]
        test_expected_rows = phase2c_scores.loc[
            phase2c_scores["task_id"].astype(str).eq(config.task_id)
            & phase2c_scores["model_id"].astype(str).eq(config.model_id)
            & phase2c_scores["config_id"].astype(str).eq(config.config_id)
        ]
        if len(val_expected_rows) != 1 or len(test_expected_rows) != 1:
            raise ValueError(f"Phase 3B expected one validation/test score row for {config.task_id}")

        periods = [
            (
                "validation_2015_2018",
                train,
                validation,
                float(val_expected_rows.iloc[0]["primary_metric_value"]),
            ),
            (
                "final_test_2019_2023",
                development,
                test,
                float(test_expected_rows.iloc[0]["primary_metric_value"]),
            ),
        ]
        for period, fit_frame, eval_frame, expected_metric in periods:
            result = exact_refit_for_interpretability_v01(
                fit_frame,
                eval_frame,
                core.columns,
                config,
                expected_metric,
                period=period,
            )
            refit_rows.append({
                "period": period,
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "fit_rows": int(len(fit_frame)),
                "evaluation_rows": int(len(eval_frame)),
                "primary_metric_name": result.primary_metric_name,
                "reproduced_primary_metric": result.primary_metric_value,
                "expected_locked_primary_metric": expected_metric,
                "absolute_difference": abs(result.primary_metric_value - expected_metric),
                "purpose": "post_primary_interpretability_exact_refit_only",
            })
            pi = permutation_importance(
                result.model,
                result.x_eval,
                result.y_eval,
                scoring=_metric_scorer(config.task_id),
                n_repeats=int(repeats),
                random_state=int(seed),
                n_jobs=1,
            )
            feature_names = list(result.x_eval.columns)
            for feature, mean_imp, sd_imp in zip(feature_names, pi.importances_mean, pi.importances_std):
                rows.append({
                    "period": period,
                    "task_id": config.task_id,
                    "feature": feature,
                    "permutation_repeats": int(repeats),
                    "importance_mean_primary_metric_decrease": float(mean_imp),
                    "importance_sd": float(sd_imp),
                    "positive_means_feature_helped_frozen_model": True,
                    "post_primary_interpretive_not_causal": True,
                })
    importance = pd.DataFrame(rows)
    importance["rank_within_period_task"] = importance.groupby(["period", "task_id"])[
        "importance_mean_primary_metric_decrease"
    ].rank(method="first", ascending=False).astype(int)
    importance = importance.sort_values(["task_id", "period", "rank_within_period_task"], kind="stable").reset_index(drop=True)
    return importance, pd.DataFrame(refit_rows).sort_values(["task_id", "period"], kind="stable").reset_index(drop=True)


def permutation_importance_stability_v01(importance: pd.DataFrame) -> pd.DataFrame:
    val = importance.loc[importance["period"].eq("validation_2015_2018"), [
        "task_id", "feature", "importance_mean_primary_metric_decrease", "rank_within_period_task"
    ]].rename(columns={
        "importance_mean_primary_metric_decrease": "validation_importance",
        "rank_within_period_task": "validation_rank",
    })
    test = importance.loc[importance["period"].eq("final_test_2019_2023"), [
        "task_id", "feature", "importance_mean_primary_metric_decrease", "rank_within_period_task"
    ]].rename(columns={
        "importance_mean_primary_metric_decrease": "final_test_importance",
        "rank_within_period_task": "final_test_rank",
    })
    out = val.merge(test, on=["task_id", "feature"], how="inner", validate="one_to_one")
    out["test_minus_validation_importance"] = out["final_test_importance"] - out["validation_importance"]
    out["absolute_rank_change"] = (out["final_test_rank"] - out["validation_rank"]).abs()
    out["post_primary_interpretive_not_causal"] = True
    return out.sort_values(["task_id", "final_test_rank"], kind="stable").reset_index(drop=True)


def sensitivity_registry_v01() -> pd.DataFrame:
    rows = [
        ("locked_primary_T10", "reference_only", "Official Phase 2C result; never replaced by Phase 3B."),
        ("gap_threshold_T5_T15", "executed_post_primary_sensitivity", "Predeclared target-definition robustness; same frozen primary HGB hyperparameters, no retuning."),
        ("critic_review_support", "executed_post_primary_reliability_sensitivity", "Filters frozen predictions by archived critic-review support; support count is not a predictor; audience count unavailable."),
        ("permutation_importance", "executed_post_primary_interpretive_refit", "Exact frozen-specification refits for importance only; results are associations, not causal effects."),
        ("probability_calibration", "future_post_primary_sensitivity", "May fit calibration using pre-test validation only in a separately versioned stage; cannot revise primary metrics."),
        ("alternate_classification_threshold", "future_post_primary_sensitivity", "May examine validation-trained threshold for polarization only as secondary sensitivity; frozen 0.5 result remains official."),
        ("expanded_secondary_predictors", "future_post_primary_sensitivity", "Any core-plus-secondary model must be explicitly post-primary and cannot replace Phase 2C."),
        ("revised_population_after_phase0b_adjudication", "future_reproducibility_sensitivity", "Rebuild on a versioned corrected scope after pending identity/scope work; never silently replace primary corpus."),
    ]
    return pd.DataFrame(rows, columns=["analysis", "status", "definition"])


def phase3b_design_compliance_v01(
    *,
    sensitivity_model_fits: int,
    interpretive_model_fits: int,
    permutation_repeats: int,
    figure_count: int,
) -> dict[str, object]:
    return {
        "phase": PHASE3B_V01_VERSION,
        "analysis_status": "post_primary_interpretation_and_sensitivity_only",
        "locked_primary_phase2c_results_remain_authoritative": True,
        "primary_model_specifications_changed": False,
        "hyperparameter_search_performed": False,
        "model_family_selection_performed": False,
        "feature_selection_performed": False,
        "class_weight_changes_performed": False,
        "probability_calibration_fitted": False,
        "classification_threshold_tuning_performed": False,
        "sensitivity_target_thresholds_predeclared_in_phase1c": True,
        "gap_threshold_sensitivity_hyperparameters_retuned": False,
        "critic_review_support_used_as_model_predictor": False,
        "audience_rating_count_available_for_symmetric_reliability_analysis": False,
        "post_primary_sensitivity_model_fits": int(sensitivity_model_fits),
        "post_primary_interpretive_exact_refits": int(interpretive_model_fits),
        "post_primary_model_fits_total": int(sensitivity_model_fits + interpretive_model_fits),
        "permutation_importance_repeats": int(permutation_repeats),
        "permutation_importance_interpretive_not_causal": True,
        "publication_figures_generated": int(figure_count),
        "final_test_reused_only_after_primary_consumption_for_labeled_post_primary_analysis": True,
        "future_model_changes_must_remain_labeled_sensitivity_or_exploratory": True,
    }


def _save_figure(fig: plt.Figure, base: Path, *, dpi: int = PHASE3B_V01_FIGURE_DPI) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    png = base.with_suffix(".png")
    svg = base.with_suffix(".svg")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", metadata={"Software": "matplotlib"})
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return [png, svg]


def _simple_bar(labels: list[str], values: list[float], title: str, ylabel: str, base: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _save_figure(fig, base)


def generate_phase3b_figures_v01(
    *,
    figure_dir: Path,
    timeline: pd.DataFrame,
    per_class: pd.DataFrame,
    primary_confusion: pd.DataFrame,
    outcome_shift: pd.DataFrame,
    categorical_shift: pd.DataFrame,
    residual_summary: pd.DataFrame,
    confidence_bins: pd.DataFrame,
    polarization_bins: pd.DataFrame,
    threshold_sensitivity: pd.DataFrame,
    permutation_importance: pd.DataFrame,
) -> list[Path]:
    """Generate deterministic publication-oriented figures using matplotlib defaults."""
    matplotlib.rcParams["svg.hashsalt"] = "phase3b_v01"
    paths: list[Path] = []

    # 1. Primary classification performance timeline.
    primary = timeline.loc[timeline["task_id"].eq("primary_gap_direction_t10")].copy()
    x = np.arange(len(primary))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(x, primary["primary_metric_value"].astype(float), marker="o")
    ax.set_xticks(x, ["Inner temporal\n2000–2014", "Validation\n2015–2018", "Final test\n2019–2023"])
    ax.set_ylabel("Macro-F1")
    ax.set_title("Primary reception-direction performance over time")
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig01_primary_performance_timeline")

    # 2. Primary final-test confusion matrix row rates.
    matrix = primary_confusion.pivot(index="actual_class", columns="predicted_class", values="row_rate")
    matrix = matrix.reindex(index=PRIMARY_GAP_CLASSES, columns=PRIMARY_GAP_CLASSES)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1)
    ax.set_xticks(range(3), PRIMARY_GAP_CLASSES, rotation=25, ha="right")
    ax.set_yticks(range(3), PRIMARY_GAP_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Final-test primary confusion matrix (row rates)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Row rate")
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig02_primary_confusion_matrix")

    # 3. Primary per-class recall/F1.
    pc = per_class.loc[per_class["task_id"].eq("primary_gap_direction_t10")].copy()
    labels = pc["class_label"].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.bar(x - width / 2, pc["recall"].astype(float), width, label="Recall")
    ax.bar(x + width / 2, pc["f1"].astype(float), width, label="F1")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Final-test performance by reception class")
    ax.legend()
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig03_primary_per_class")

    # 4. Outcome class distribution shift.
    od = outcome_shift.loc[outcome_shift["measure"].eq("gap_direction_class_rate")].copy()
    pivot = od.pivot(index="level", columns="period", values="value").reindex(PRIMARY_GAP_CLASSES)
    labels = list(pivot.index)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    width = 0.38
    ax.bar(x - width / 2, pivot["validation_2015_2018"], width, label="2015–2018")
    ax.bar(x + width / 2, pivot["final_test_2019_2023"], width, label="2019–2023")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("Share of films")
    ax.set_title("Reception-direction outcome shift")
    ax.legend()
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig04_outcome_class_shift")

    # 5. Release-pattern shift.
    rp = categorical_shift.loc[categorical_shift["feature"].eq("tmdb_release_pattern")].copy()
    labels = rp["level"].astype(str).tolist()
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    width = 0.38
    ax.bar(x - width / 2, rp["validation_rate"].astype(float), width, label="2015–2018")
    ax.bar(x + width / 2, rp["final_test_rate"].astype(float), width, label="2019–2023")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("Share of films")
    ax.set_title("U.S. theatrical release-pattern shift")
    ax.legend()
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig05_release_pattern_shift")

    # 6–7. Regression MAE and bias by year.
    year = residual_summary.loc[residual_summary["group"].astype(str).str.fullmatch(r"20\d{2}", na=False)].copy()
    year["year"] = pd.to_numeric(year["group"], errors="raise").astype(int)
    year = year.sort_values("year")
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(year["year"], year["mae"].astype(float), marker="o")
    ax.set_xlabel("Release year")
    ax.set_ylabel("MAE (score points)")
    ax.set_title("Score-gap regression error by year")
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig06_regression_mae_by_year")

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.axhline(0, linewidth=1)
    ax.plot(year["year"], year["mean_error_bias"].astype(float), marker="o")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Mean predicted − actual gap")
    ax.set_title("Score-gap regression bias by year")
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig07_regression_bias_by_year")

    # 8. Primary confidence vs observed correctness.
    cb = confidence_bins.copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = np.arange(len(cb))
    ax.plot(x, cb["mean_predicted_confidence"].astype(float), marker="o", label="Mean confidence")
    ax.plot(x, cb["accuracy"].astype(float), marker="o", label="Observed accuracy")
    ax.set_xticks(x, cb["confidence_bin"].astype(str), rotation=25)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability / accuracy")
    ax.set_title("Primary classifier confidence diagnostic")
    ax.legend()
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig08_primary_confidence_accuracy")

    # 9. Polarization probability vs observed rate.
    pb = polarization_bins.loc[polarization_bins["film_count"].astype(int).gt(0)].copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(pb["mean_predicted_probability"].astype(float), pb["observed_polarization_rate"].astype(float), marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted polarization probability")
    ax.set_ylabel("Observed polarization rate")
    ax.set_title("Polarization probability diagnostic")
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig09_polarization_probability_diagnostic")

    # 10. Gap-threshold sensitivity.
    ts = threshold_sensitivity.copy()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for period, group in ts.groupby("period", sort=False):
        group = group.sort_values("threshold_points")
        ax.plot(group["threshold_points"], group["macro_f1"], marker="o", label=period.replace("_", " "))
    ax.set_xticks([5, 10, 15])
    ax.set_xlabel("Gap threshold (points)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Post-primary gap-threshold sensitivity")
    ax.legend()
    fig.tight_layout()
    paths += _save_figure(fig, figure_dir / "phase3b_fig10_gap_threshold_sensitivity")

    # 11–13. Top final-test permutation importances by task.
    task_titles = {
        "primary_gap_direction_t10": "Primary classifier",
        "secondary_score_gap_regression": "Score-gap regression",
        "secondary_polarization_binary": "Polarization classifier",
    }
    for idx, task_id in enumerate(TASK_ORDER, start=11):
        imp = permutation_importance.loc[
            permutation_importance["task_id"].eq(task_id)
            & permutation_importance["period"].eq("final_test_2019_2023")
        ].nsmallest(15, "rank_within_period_task").sort_values(
            "importance_mean_primary_metric_decrease", ascending=True, kind="stable"
        )
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
        ax.barh(imp["feature"].astype(str), imp["importance_mean_primary_metric_decrease"].astype(float))
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("Permutation importance (primary-metric decrease)")
        ax.set_title(f"{task_titles[task_id]}: final-test permutation importance")
        fig.tight_layout()
        paths += _save_figure(fig, figure_dir / f"phase3b_fig{idx:02d}_{task_id}_permutation_importance")

    return paths
