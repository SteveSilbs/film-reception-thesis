from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .phase1c import PRIMARY_GAP_CLASSES

PHASE3C_V01_VERSION = "post_primary_calibration_threshold_closeout_v0.1"
PHASE3C_V01_EXPECTED_VALIDATION_ROWS = 2_297
PHASE3C_V01_EXPECTED_TEST_ROWS = 1_881
PHASE3C_V01_THRESHOLD_GRID = tuple(float(x) for x in np.round(np.arange(0.05, 0.951, 0.01), 2))
PHASE3C_V01_DEFAULT_THRESHOLD = 0.5
PHASE3C_V01_CALIBRATION_BINS = 10
PHASE3C_V01_FIGURE_DPI = 300
PHASE3C_V01_EPS = 1e-12

PRIMARY_TASK = "primary_gap_direction_t10"
POLARIZATION_TASK = "secondary_polarization_binary"


# ---------------------------------------------------------------------------
# Guardrails / extraction
# ---------------------------------------------------------------------------

def validate_phase3c_handoff_v01(
    phase2c_consumption: dict[str, object],
    phase3b_compliance: dict[str, object],
) -> None:
    """Require a closed, consumed primary test and an intact Phase 3B lock."""
    if phase2c_consumption.get("status") != "primary_final_test_consumed_and_model_specifications_locked":
        raise ValueError("Phase 3C requires the consumed Phase 2C primary final test")
    if bool(phase2c_consumption.get("primary_test_results_may_change_model_specification")):
        raise ValueError("Phase 3C found permission to alter primary specifications after the final test")
    if not bool(phase3b_compliance.get("locked_primary_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 3C requires Phase 2C results to remain authoritative")
    if bool(phase3b_compliance.get("primary_model_specifications_changed")):
        raise ValueError("Phase 3C found a Phase 3B primary-model specification change")
    if bool(phase3b_compliance.get("probability_calibration_fitted")):
        raise ValueError("Phase 3C expected probability calibration to remain unfitted before this stage")
    if bool(phase3b_compliance.get("classification_threshold_tuning_performed")):
        raise ValueError("Phase 3C expected classification threshold tuning to remain undone before this stage")
    if not bool(phase3b_compliance.get("future_model_changes_must_remain_labeled_sensitivity_or_exploratory")):
        raise ValueError("Phase 3C requires all post-test transformations to remain labeled sensitivity/exploratory")


def _task_rows(predictions: pd.DataFrame, task_id: str, expected_rows: int, label: str) -> pd.DataFrame:
    out = predictions.loc[predictions["task_id"].astype(str).eq(task_id)].copy().reset_index(drop=True)
    if len(out) != int(expected_rows):
        raise ValueError(f"{label}: expected {expected_rows:,} rows for {task_id}, found {len(out):,}")
    if out["film_id"].duplicated().any():
        raise ValueError(f"{label}: duplicate film_id values for {task_id}")
    return out


def _bool_series(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.strip().str.casefold()
    valid = normalized.isin(["true", "false"])
    if not valid.all():
        bad = sorted(normalized.loc[~valid].unique().tolist())
        raise ValueError(f"Unexpected binary labels: {bad}")
    return normalized.eq("true").to_numpy(dtype=bool)


def _multiclass_arrays(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    columns = [f"prob_{label}" for label in PRIMARY_GAP_CLASSES]
    missing = set(columns + ["actual_gap_direction"]) - set(predictions.columns)
    if missing:
        raise ValueError(f"Multiclass prediction file missing columns: {sorted(missing)}")
    probs = predictions[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Multiclass probabilities contain invalid values")
    row_sums = probs.sum(axis=1)
    if np.any(row_sums <= 0):
        raise ValueError("Multiclass probability rows must have positive total probability")
    probs = probs / row_sums[:, None]
    actual = predictions["actual_gap_direction"].astype(str).to_numpy()
    invalid = sorted(set(actual) - set(PRIMARY_GAP_CLASSES))
    if invalid:
        raise ValueError(f"Unexpected primary class labels: {invalid}")
    return actual, probs


def _binary_arrays(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = {"actual_is_polarized", "prob_polarized"} - set(predictions.columns)
    if missing:
        raise ValueError(f"Polarization prediction file missing columns: {sorted(missing)}")
    actual = _bool_series(predictions["actual_is_polarized"])
    prob = pd.to_numeric(predictions["prob_polarized"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Polarization probabilities must be finite and inside [0,1]")
    return actual, prob


# ---------------------------------------------------------------------------
# Calibration: validation-fitted, transported unchanged to final test
# ---------------------------------------------------------------------------

def apply_temperature_scaling_v01(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    probs = np.asarray(probabilities, dtype=float)
    probs = np.clip(probs, PHASE3C_V01_EPS, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    logits = np.log(probs)
    return softmax(logits / float(temperature), axis=1)


def multiclass_log_loss_v01(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Multiclass negative log likelihood for the explicit PRIMARY_GAP_CLASSES column order."""
    y = np.asarray(y_true).astype(str)
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(PRIMARY_GAP_CLASSES):
        raise ValueError("Multiclass probability matrix has unexpected shape")
    label_to_index = {label: i for i, label in enumerate(PRIMARY_GAP_CLASSES)}
    try:
        indices = np.array([label_to_index[label] for label in y], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Unexpected primary class label: {exc.args[0]}") from exc
    chosen = np.clip(p[np.arange(len(y)), indices], PHASE3C_V01_EPS, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_multiclass_temperature_v01(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | str | bool]:
    """Fit one positive temperature by validation multiclass log loss only."""
    y = np.asarray(y_true).astype(str)
    probs = np.asarray(probabilities, dtype=float)
    baseline = multiclass_log_loss_v01(y, probs)

    def objective(log_temperature: float) -> float:
        calibrated = apply_temperature_scaling_v01(probs, float(np.exp(log_temperature)))
        return multiclass_log_loss_v01(y, calibrated)

    result = minimize_scalar(
        objective,
        bounds=(float(np.log(0.05)), float(np.log(20.0))),
        method="bounded",
        options={"xatol": 1e-12},
    )
    candidate_t = float(np.exp(float(result.x))) if result.success else 1.0
    candidate_loss = objective(float(np.log(candidate_t)))
    if candidate_loss > baseline + 1e-12:
        candidate_t = 1.0
        candidate_loss = baseline
    return {
        "task_id": PRIMARY_TASK,
        "method": "single_temperature_scaling",
        "fit_period": "validation_2015_2018",
        "objective": "multiclass_log_loss",
        "temperature": candidate_t,
        "validation_log_loss_before": baseline,
        "validation_log_loss_after": candidate_loss,
        "optimizer_success": bool(result.success),
    }


def apply_binary_logistic_recalibration_v01(
    probabilities: np.ndarray,
    intercept: float,
    slope: float,
) -> np.ndarray:
    if not np.isfinite(intercept):
        raise ValueError("Calibration intercept must be finite")
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("Calibration slope must be finite and positive")
    p = np.clip(np.asarray(probabilities, dtype=float), PHASE3C_V01_EPS, 1.0 - PHASE3C_V01_EPS)
    return expit(float(intercept) + float(slope) * logit(p))


def fit_binary_logistic_recalibration_v01(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | str | bool]:
    """Fit monotonic intercept+slope logistic recalibration on validation only."""
    y = np.asarray(y_true, dtype=bool).astype(int)
    p = np.asarray(probabilities, dtype=float)
    baseline = float(log_loss(y, np.column_stack([1.0 - p, p]), labels=[0, 1]))

    def objective(theta: np.ndarray) -> float:
        intercept = float(theta[0])
        slope = float(np.exp(theta[1]))
        calibrated = apply_binary_logistic_recalibration_v01(p, intercept, slope)
        return float(log_loss(y, np.column_stack([1.0 - calibrated, calibrated]), labels=[0, 1]))

    result = minimize(
        objective,
        x0=np.array([0.0, 0.0], dtype=float),
        method="L-BFGS-B",
        bounds=[(-8.0, 8.0), (float(np.log(0.05)), float(np.log(20.0)))],
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
    )
    candidate_intercept = float(result.x[0]) if result.success else 0.0
    candidate_slope = float(np.exp(result.x[1])) if result.success else 1.0
    candidate_loss = objective(np.array([candidate_intercept, np.log(candidate_slope)]))
    if candidate_loss > baseline + 1e-12:
        candidate_intercept = 0.0
        candidate_slope = 1.0
        candidate_loss = baseline
    return {
        "task_id": POLARIZATION_TASK,
        "method": "monotonic_logistic_recalibration",
        "fit_period": "validation_2015_2018",
        "objective": "binary_log_loss",
        "intercept": candidate_intercept,
        "slope": candidate_slope,
        "validation_log_loss_before": baseline,
        "validation_log_loss_after": candidate_loss,
        "optimizer_success": bool(result.success),
    }


def multiclass_brier_score_v01(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y = np.asarray(y_true).astype(str)
    p = np.asarray(probabilities, dtype=float)
    onehot = np.zeros_like(p, dtype=float)
    label_to_index = {label: i for i, label in enumerate(PRIMARY_GAP_CLASSES)}
    for i, label in enumerate(y):
        onehot[i, label_to_index[label]] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def top_label_ece_v01(y_true: np.ndarray, probabilities: np.ndarray, bins: int = PHASE3C_V01_CALIBRATION_BINS) -> float:
    y = np.asarray(y_true).astype(str)
    p = np.asarray(probabilities, dtype=float)
    predicted_index = np.argmax(p, axis=1)
    predicted_label = np.asarray(PRIMARY_GAP_CLASSES, dtype=object)[predicted_index]
    confidence = np.max(p, axis=1)
    correct = predicted_label == y
    return _binary_ece_from_confidence(correct.astype(float), confidence, bins=bins)


def binary_ece_v01(y_true: np.ndarray, probabilities: np.ndarray, bins: int = PHASE3C_V01_CALIBRATION_BINS) -> float:
    return _binary_ece_from_confidence(np.asarray(y_true, dtype=bool).astype(float), np.asarray(probabilities, dtype=float), bins=bins)


def _binary_ece_from_confidence(observed: np.ndarray, predicted: np.ndarray, *, bins: int) -> float:
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    total = len(pred)
    ece = 0.0
    for i in range(int(bins)):
        left, right = edges[i], edges[i + 1]
        mask = (pred >= left) & (pred < right if i < bins - 1 else pred <= right)
        if not mask.any():
            continue
        ece += (mask.sum() / total) * abs(float(obs[mask].mean()) - float(pred[mask].mean()))
    return float(ece)


def reliability_bins_multiclass_v01(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    period: str,
    probability_state: str,
    bins: int = PHASE3C_V01_CALIBRATION_BINS,
) -> pd.DataFrame:
    y = np.asarray(y_true).astype(str)
    p = np.asarray(probabilities, dtype=float)
    idx = np.argmax(p, axis=1)
    pred = np.asarray(PRIMARY_GAP_CLASSES, dtype=object)[idx]
    confidence = np.max(p, axis=1)
    correct = (pred == y).astype(float)
    return _reliability_frame(correct, confidence, period, probability_state, bins, "accuracy", "mean_confidence")


def reliability_bins_binary_v01(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    period: str,
    probability_state: str,
    bins: int = PHASE3C_V01_CALIBRATION_BINS,
) -> pd.DataFrame:
    return _reliability_frame(
        np.asarray(y_true, dtype=bool).astype(float),
        np.asarray(probabilities, dtype=float),
        period,
        probability_state,
        bins,
        "observed_polarization_rate",
        "mean_predicted_probability",
    )


def _reliability_frame(
    observed: np.ndarray,
    predicted: np.ndarray,
    period: str,
    state: str,
    bins: int,
    observed_name: str,
    predicted_name: str,
) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    rows: list[dict[str, object]] = []
    for i in range(int(bins)):
        left, right = float(edges[i]), float(edges[i + 1])
        mask = (predicted >= left) & (predicted < right if i < bins - 1 else predicted <= right)
        rows.append({
            "period": period,
            "probability_state": state,
            "bin": f"{left:.1f}-{right:.1f}",
            "film_count": int(mask.sum()),
            predicted_name: float(np.mean(predicted[mask])) if mask.any() else np.nan,
            observed_name: float(np.mean(observed[mask])) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def probability_calibration_analysis_v01(
    validation_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    *,
    bins: int = PHASE3C_V01_CALIBRATION_BINS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit two validation-only probability transformations and transport to final test."""
    val_primary = _task_rows(validation_predictions, PRIMARY_TASK, PHASE3C_V01_EXPECTED_VALIDATION_ROWS, "validation")
    test_primary = _task_rows(final_predictions, PRIMARY_TASK, PHASE3C_V01_EXPECTED_TEST_ROWS, "final test")
    val_pol = _task_rows(validation_predictions, POLARIZATION_TASK, PHASE3C_V01_EXPECTED_VALIDATION_ROWS, "validation")
    test_pol = _task_rows(final_predictions, POLARIZATION_TASK, PHASE3C_V01_EXPECTED_TEST_ROWS, "final test")

    yv_mc, pv_mc = _multiclass_arrays(val_primary)
    yt_mc, pt_mc = _multiclass_arrays(test_primary)
    temp = fit_multiclass_temperature_v01(yv_mc, pv_mc)
    pv_mc_cal = apply_temperature_scaling_v01(pv_mc, float(temp["temperature"]))
    pt_mc_cal = apply_temperature_scaling_v01(pt_mc, float(temp["temperature"]))

    yv_bin, pv_bin = _binary_arrays(val_pol)
    yt_bin, pt_bin = _binary_arrays(test_pol)
    recal = fit_binary_logistic_recalibration_v01(yv_bin, pv_bin)
    pv_bin_cal = apply_binary_logistic_recalibration_v01(pv_bin, float(recal["intercept"]), float(recal["slope"]))
    pt_bin_cal = apply_binary_logistic_recalibration_v01(pt_bin, float(recal["intercept"]), float(recal["slope"]))

    param_rows = [
        {
            "task_id": PRIMARY_TASK,
            "calibration_method": temp["method"],
            "fit_period": temp["fit_period"],
            "objective": temp["objective"],
            "parameter_1_name": "temperature",
            "parameter_1_value": float(temp["temperature"]),
            "parameter_2_name": "",
            "parameter_2_value": np.nan,
            "optimizer_success": bool(temp["optimizer_success"]),
            "final_test_used_for_parameter_selection": False,
            "post_primary_sensitivity": True,
        },
        {
            "task_id": POLARIZATION_TASK,
            "calibration_method": recal["method"],
            "fit_period": recal["fit_period"],
            "objective": recal["objective"],
            "parameter_1_name": "intercept",
            "parameter_1_value": float(recal["intercept"]),
            "parameter_2_name": "positive_slope",
            "parameter_2_value": float(recal["slope"]),
            "optimizer_success": bool(recal["optimizer_success"]),
            "final_test_used_for_parameter_selection": False,
            "post_primary_sensitivity": True,
        },
    ]

    metric_rows: list[dict[str, object]] = []
    for period, y, before, after in [
        ("validation_2015_2018", yv_mc, pv_mc, pv_mc_cal),
        ("final_test_2019_2023", yt_mc, pt_mc, pt_mc_cal),
    ]:
        pred_before = np.asarray(PRIMARY_GAP_CLASSES, dtype=object)[np.argmax(before, axis=1)]
        pred_after = np.asarray(PRIMARY_GAP_CLASSES, dtype=object)[np.argmax(after, axis=1)]
        for state, p in [("uncalibrated_frozen", before), ("validation_fitted_calibrated", after)]:
            metric_rows.append({
                "period": period,
                "task_id": PRIMARY_TASK,
                "probability_state": state,
                "log_loss": multiclass_log_loss_v01(y, p),
                "brier_score": multiclass_brier_score_v01(y, p),
                "ece_10_bin": top_label_ece_v01(y, p, bins=bins),
                "roc_auc": np.nan,
                "average_precision": np.nan,
                "argmax_prediction_changes_vs_frozen": int(np.sum(pred_after != pred_before)) if state.endswith("calibrated") else 0,
                "selection_period": "validation_2015_2018" if state.endswith("calibrated") else "none",
                "final_test_used_for_parameter_selection": False,
                "post_primary_sensitivity": True,
            })

    for period, y, before, after in [
        ("validation_2015_2018", yv_bin, pv_bin, pv_bin_cal),
        ("final_test_2019_2023", yt_bin, pt_bin, pt_bin_cal),
    ]:
        for state, p in [("uncalibrated_frozen", before), ("validation_fitted_calibrated", after)]:
            metric_rows.append({
                "period": period,
                "task_id": POLARIZATION_TASK,
                "probability_state": state,
                "log_loss": float(log_loss(y.astype(int), np.column_stack([1.0 - p, p]), labels=[0, 1])),
                "brier_score": float(brier_score_loss(y.astype(int), p)),
                "ece_10_bin": binary_ece_v01(y, p, bins=bins),
                "roc_auc": float(roc_auc_score(y.astype(int), p)),
                "average_precision": float(average_precision_score(y.astype(int), p)),
                "argmax_prediction_changes_vs_frozen": np.nan,
                "selection_period": "validation_2015_2018" if state.endswith("calibrated") else "none",
                "final_test_used_for_parameter_selection": False,
                "post_primary_sensitivity": True,
            })

    primary_bins = pd.concat([
        reliability_bins_multiclass_v01(yv_mc, pv_mc, period="validation_2015_2018", probability_state="uncalibrated_frozen", bins=bins),
        reliability_bins_multiclass_v01(yv_mc, pv_mc_cal, period="validation_2015_2018", probability_state="validation_fitted_calibrated", bins=bins),
        reliability_bins_multiclass_v01(yt_mc, pt_mc, period="final_test_2019_2023", probability_state="uncalibrated_frozen", bins=bins),
        reliability_bins_multiclass_v01(yt_mc, pt_mc_cal, period="final_test_2019_2023", probability_state="validation_fitted_calibrated", bins=bins),
    ], ignore_index=True)
    pol_bins = pd.concat([
        reliability_bins_binary_v01(yv_bin, pv_bin, period="validation_2015_2018", probability_state="uncalibrated_frozen", bins=bins),
        reliability_bins_binary_v01(yv_bin, pv_bin_cal, period="validation_2015_2018", probability_state="validation_fitted_calibrated", bins=bins),
        reliability_bins_binary_v01(yt_bin, pt_bin, period="final_test_2019_2023", probability_state="uncalibrated_frozen", bins=bins),
        reliability_bins_binary_v01(yt_bin, pt_bin_cal, period="final_test_2019_2023", probability_state="validation_fitted_calibrated", bins=bins),
    ], ignore_index=True)

    # Temperature scaling must mathematically preserve multiclass argmax decisions.
    if not np.array_equal(np.argmax(pv_mc, axis=1), np.argmax(pv_mc_cal, axis=1)):
        raise AssertionError("Validation temperature scaling changed primary argmax predictions")
    if not np.array_equal(np.argmax(pt_mc, axis=1), np.argmax(pt_mc_cal, axis=1)):
        raise AssertionError("Final-test temperature scaling changed primary argmax predictions")

    return pd.DataFrame(param_rows), pd.DataFrame(metric_rows), primary_bins, pol_bins


# ---------------------------------------------------------------------------
# Polarization threshold: validation selected by frozen primary metric only
# ---------------------------------------------------------------------------

def polarization_metrics_at_threshold_v01(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probabilities, dtype=float)
    pred = p >= float(threshold)
    tn = int(np.sum(~y & ~pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tp = int(np.sum(y & pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y,
        pred,
        labels=[True],
        average=None,
        zero_division=0,
    )
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "threshold": float(threshold),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_polarized": float(precision[0]),
        "recall_polarized": float(recall[0]),
        "f1_polarized": float(f1[0]),
        "specificity_nonpolarized": float(specificity),
        "predicted_polarized_rate": float(pred.mean()),
        "observed_polarized_rate": float(y.mean()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_polarization_threshold_v01(
    validation_predictions: pd.DataFrame,
    *,
    grid: Iterable[float] = PHASE3C_V01_THRESHOLD_GRID,
) -> tuple[float, pd.DataFrame]:
    rows = _task_rows(validation_predictions, POLARIZATION_TASK, PHASE3C_V01_EXPECTED_VALIDATION_ROWS, "validation")
    y, p = _binary_arrays(rows)
    curve_rows = []
    for threshold in grid:
        rec = polarization_metrics_at_threshold_v01(y, p, float(threshold))
        rec.update({
            "period": "validation_2015_2018",
            "selection_metric": "balanced_accuracy",
            "eligible_for_selection": True,
            "final_test_used_for_threshold_selection": False,
            "post_primary_sensitivity": True,
        })
        curve_rows.append(rec)
    curve = pd.DataFrame(curve_rows).sort_values("threshold", kind="stable").reset_index(drop=True)
    max_ba = float(curve["balanced_accuracy"].max())
    candidates = curve.loc[np.isclose(curve["balanced_accuracy"], max_ba, atol=1e-12, rtol=0)].copy()
    candidates["distance_to_default"] = (candidates["threshold"] - PHASE3C_V01_DEFAULT_THRESHOLD).abs()
    candidates = candidates.sort_values(["distance_to_default", "threshold"], kind="stable")
    selected = float(candidates.iloc[0]["threshold"])
    curve["selected_on_validation"] = np.isclose(curve["threshold"], selected, atol=1e-12, rtol=0)
    curve["default_threshold"] = np.isclose(curve["threshold"], PHASE3C_V01_DEFAULT_THRESHOLD, atol=1e-12, rtol=0)
    return selected, curve


def threshold_transport_analysis_v01(
    validation_predictions: pd.DataFrame,
    final_predictions: pd.DataFrame,
    selected_threshold: float,
) -> pd.DataFrame:
    rows_out: list[dict[str, object]] = []
    for period, frame, expected in [
        ("validation_2015_2018", validation_predictions, PHASE3C_V01_EXPECTED_VALIDATION_ROWS),
        ("final_test_2019_2023", final_predictions, PHASE3C_V01_EXPECTED_TEST_ROWS),
    ]:
        task = _task_rows(frame, POLARIZATION_TASK, expected, period)
        y, p = _binary_arrays(task)
        for label, threshold in [
            ("locked_default_0.5", PHASE3C_V01_DEFAULT_THRESHOLD),
            ("validation_selected_transport", float(selected_threshold)),
        ]:
            rec = polarization_metrics_at_threshold_v01(y, p, threshold)
            rec.update({
                "period": period,
                "threshold_policy": label,
                "threshold_selection_source": "validation_2015_2018" if label.startswith("validation_selected") else "phase2c_locked_default",
                "selection_metric": "balanced_accuracy" if label.startswith("validation_selected") else "none",
                "final_test_used_for_threshold_selection": False,
                "official_phase2c_result_replaced": False,
                "post_primary_sensitivity": True,
            })
            rows_out.append(rec)
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Figures / closeout metadata
# ---------------------------------------------------------------------------

def phase3c_closeout_registry_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "analysis": "multiclass_temperature_scaling",
            "status": "executed_post_primary_probability_sensitivity",
            "selection_source": "2015-2018 validation only",
            "final_test_role": "transport evaluation only",
            "primary_result_redefinition_allowed": False,
        },
        {
            "analysis": "polarization_logistic_recalibration",
            "status": "executed_post_primary_probability_sensitivity",
            "selection_source": "2015-2018 validation only",
            "final_test_role": "transport evaluation only",
            "primary_result_redefinition_allowed": False,
        },
        {
            "analysis": "polarization_decision_threshold",
            "status": "executed_post_primary_decision_sensitivity",
            "selection_source": "2015-2018 validation balanced accuracy only",
            "final_test_role": "single transported threshold evaluation only",
            "primary_result_redefinition_allowed": False,
        },
        {
            "analysis": "additional_model_development",
            "status": "closed_not_permitted_in_phase3c",
            "selection_source": "none",
            "final_test_role": "none",
            "primary_result_redefinition_allowed": False,
        },
        {
            "analysis": "future_corrected_population_reproduction",
            "status": "separate_versioned_reproducibility_analysis_only",
            "selection_source": "requires completed scope adjudication",
            "final_test_role": "new versioned population; never silently replaces primary corpus",
            "primary_result_redefinition_allowed": False,
        },
    ])


def phase3c_design_compliance_v01(*, selected_threshold: float) -> dict[str, object]:
    return {
        "phase": PHASE3C_V01_VERSION,
        "analysis_status": "narrow_post_primary_probability_and_decision_closeout_only",
        "locked_phase2c_results_remain_authoritative": True,
        "estimator_model_refits_performed": 0,
        "hyperparameter_search_performed": False,
        "model_family_selection_performed": False,
        "feature_selection_performed": False,
        "class_weight_changes_performed": False,
        "expanded_predictor_models_fitted": False,
        "primary_multiclass_calibration_method": "single_temperature_scaling",
        "polarization_calibration_method": "monotonic_logistic_recalibration",
        "probability_transformations_fitted": 2,
        "calibration_fit_period": "2015-2018_validation_only",
        "calibration_source_estimator_training_period": "1970-2014",
        "final_test_estimator_training_period": "1970-2018",
        "calibration_transport_across_same_specification_enlarged_training_window": True,
        "calibration_transport_limitation_acknowledged": True,
        "calibration_objectives": ["multiclass_log_loss", "binary_log_loss"],
        "calibration_method_search_performed": False,
        "polarization_threshold_grid_start": min(PHASE3C_V01_THRESHOLD_GRID),
        "polarization_threshold_grid_end": max(PHASE3C_V01_THRESHOLD_GRID),
        "polarization_threshold_grid_step": 0.01,
        "polarization_threshold_selection_metric": "balanced_accuracy",
        "polarization_selected_threshold": float(selected_threshold),
        "threshold_selection_period": "2015-2018_validation_only",
        "threshold_source_estimator_training_period": "1970-2014",
        "threshold_transport_target_estimator_training_period": "1970-2018",
        "threshold_transport_across_same_specification_enlarged_training_window": True,
        "final_test_used_for_calibration_parameter_selection": False,
        "final_test_used_for_threshold_selection": False,
        "final_test_threshold_curve_generated": False,
        "official_phase2c_default_threshold_result_replaced": False,
        "primary_multiclass_argmax_predictions_allowed_to_change": False,
        "future_model_development_status": "closed",
        "future_population_scope_change_status": "separate_versioned_reproducibility_analysis_only",
    }


def generate_phase3c_figures_v01(
    figure_dir: Path,
    primary_bins: pd.DataFrame,
    polarization_bins: pd.DataFrame,
    threshold_curve: pd.DataFrame,
    threshold_transport: pd.DataFrame,
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def save(stem: str) -> None:
        png = figure_dir / f"{stem}.png"
        svg = figure_dir / f"{stem}.svg"
        plt.tight_layout()
        plt.savefig(png, dpi=PHASE3C_V01_FIGURE_DPI, bbox_inches="tight")
        plt.savefig(svg, bbox_inches="tight")
        plt.close()
        paths.extend([png, svg])

    # Final-test top-label reliability, uncalibrated vs validation-fitted temperature scaling.
    subset = primary_bins.loc[primary_bins["period"].eq("final_test_2019_2023")].copy()
    plt.figure(figsize=(7.2, 5.2))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for state, label in [
        ("uncalibrated_frozen", "Frozen probabilities"),
        ("validation_fitted_calibrated", "Validation-fitted temperature scaling"),
    ]:
        d = subset.loc[subset["probability_state"].eq(state) & subset["film_count"].gt(0)]
        plt.plot(d["mean_confidence"], d["accuracy"], marker="o", label=label)
    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed top-label accuracy")
    plt.title("Primary classifier: final-test reliability")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    save("phase3c_fig01_primary_final_test_reliability")

    subset = polarization_bins.loc[polarization_bins["period"].eq("final_test_2019_2023")].copy()
    plt.figure(figsize=(7.2, 5.2))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for state, label in [
        ("uncalibrated_frozen", "Frozen probabilities"),
        ("validation_fitted_calibrated", "Validation-fitted logistic recalibration"),
    ]:
        d = subset.loc[subset["probability_state"].eq(state) & subset["film_count"].gt(0)]
        plt.plot(d["mean_predicted_probability"], d["observed_polarization_rate"], marker="o", label=label)
    plt.xlabel("Mean predicted polarization probability")
    plt.ylabel("Observed polarization rate")
    plt.title("Polarization model: final-test reliability")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    save("phase3c_fig02_polarization_final_test_reliability")

    plt.figure(figsize=(7.2, 5.2))
    plt.plot(threshold_curve["threshold"], threshold_curve["balanced_accuracy"], marker=".")
    selected = threshold_curve.loc[threshold_curve["selected_on_validation"]].iloc[0]
    plt.axvline(PHASE3C_V01_DEFAULT_THRESHOLD, linestyle="--", label="Locked default 0.50")
    plt.axvline(float(selected["threshold"]), linestyle=":", label=f"Validation-selected {float(selected['threshold']):.2f}")
    plt.xlabel("Polarization decision threshold")
    plt.ylabel("Validation balanced accuracy")
    plt.title("Validation-only polarization threshold sensitivity")
    plt.legend()
    save("phase3c_fig03_polarization_validation_threshold_curve")

    final = threshold_transport.loc[threshold_transport["period"].eq("final_test_2019_2023")].copy()
    labels = ["Locked 0.50", "Validation-selected"]
    metrics = ["balanced_accuracy", "recall_polarized", "specificity_nonpolarized"]
    x = np.arange(len(metrics), dtype=float)
    width = 0.35
    plt.figure(figsize=(7.6, 5.2))
    for i, policy in enumerate(["locked_default_0.5", "validation_selected_transport"]):
        row = final.loc[final["threshold_policy"].eq(policy)].iloc[0]
        vals = [float(row[m]) for m in metrics]
        plt.bar(x + (i - 0.5) * width, vals, width=width, label=labels[i])
    plt.xticks(x, ["Balanced accuracy", "Polarized recall", "Nonpolarized specificity"])
    plt.ylabel("Metric value")
    plt.title("Final-test effect of validation-selected polarization threshold")
    plt.ylim(0, 1)
    plt.legend()
    save("phase3c_fig04_polarization_threshold_transport")

    return paths
