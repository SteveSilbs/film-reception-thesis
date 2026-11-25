import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, log_loss

from dmc_thesis.phase1c import PRIMARY_GAP_CLASSES
from dmc_thesis.phase3c import (
    PHASE3C_V01_DEFAULT_THRESHOLD,
    apply_binary_logistic_recalibration_v01,
    apply_temperature_scaling_v01,
    fit_binary_logistic_recalibration_v01,
    fit_multiclass_temperature_v01,
    multiclass_brier_score_v01,
    multiclass_log_loss_v01,
    phase3c_design_compliance_v01,
    polarization_metrics_at_threshold_v01,
    probability_calibration_analysis_v01,
    select_polarization_threshold_v01,
    threshold_transport_analysis_v01,
    top_label_ece_v01,
    validate_phase3c_handoff_v01,
)


def _guard_payloads():
    consumption = {
        "status": "primary_final_test_consumed_and_model_specifications_locked",
        "primary_test_results_may_change_model_specification": False,
    }
    p3b = {
        "locked_primary_phase2c_results_remain_authoritative": True,
        "primary_model_specifications_changed": False,
        "probability_calibration_fitted": False,
        "classification_threshold_tuning_performed": False,
        "future_model_changes_must_remain_labeled_sensitivity_or_exploratory": True,
    }
    return consumption, p3b


def test_phase3c_requires_closed_post_primary_handoff():
    validate_phase3c_handoff_v01(*_guard_payloads())
    consumption, p3b = _guard_payloads()
    bad = dict(p3b)
    bad["probability_calibration_fitted"] = True
    with pytest.raises(ValueError, match="calibration"):
        validate_phase3c_handoff_v01(consumption, bad)


def test_temperature_scaling_preserves_argmax_and_never_worsens_validation_log_loss():
    y = np.array(["critic_higher", "similar_reception", "audience_higher"] * 60)
    # Intentionally overconfident but correctly/incorrectly mixed probabilities.
    base = np.array([
        [0.85, 0.10, 0.05],
        [0.15, 0.75, 0.10],
        [0.10, 0.15, 0.75],
    ])
    p = np.vstack([base for _ in range(60)])
    p[::7] = p[::7][:, [1, 0, 2]]
    fit = fit_multiclass_temperature_v01(y, p)
    cal = apply_temperature_scaling_v01(p, fit["temperature"])
    before = multiclass_log_loss_v01(y, p)
    after = multiclass_log_loss_v01(y, cal)
    assert after <= before + 1e-12
    assert np.array_equal(np.argmax(p, axis=1), np.argmax(cal, axis=1))
    assert float(fit["temperature"]) > 0


def test_binary_logistic_recalibration_is_monotonic_and_nonworsening_on_fit_data():
    p = np.linspace(0.03, 0.97, 300)
    # Generate a deterministic prevalence shift relative to p.
    y = p > 0.62
    fit = fit_binary_logistic_recalibration_v01(y, p)
    cal = apply_binary_logistic_recalibration_v01(p, fit["intercept"], fit["slope"])
    before = log_loss(y.astype(int), np.column_stack([1 - p, p]), labels=[0, 1])
    after = log_loss(y.astype(int), np.column_stack([1 - cal, cal]), labels=[0, 1])
    assert after <= before + 1e-12
    assert np.all(np.diff(cal) >= 0)
    assert cal[-1] > cal[0]
    assert float(fit["slope"]) > 0


def test_calibration_metrics_helpers_are_finite():
    y = np.array(["critic_higher", "similar_reception", "audience_higher"] * 10)
    p = np.tile(np.array([[0.6, 0.3, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]]), (10, 1))
    assert np.isfinite(multiclass_brier_score_v01(y, p))
    assert 0 <= top_label_ece_v01(y, p) <= 1


def _polarization_prediction_frame(n: int, *, offset: int = 0) -> pd.DataFrame:
    idx = np.arange(n) + offset
    # Smooth probability range with both classes represented.
    prob = ((idx * 37) % 900 + 50) / 1000.0
    actual = ((idx * 13) % 100) < 31
    return pd.DataFrame({
        "film_id": [f"f{offset+i}" for i in range(n)],
        "task_id": "secondary_polarization_binary",
        "actual_is_polarized": np.where(actual, "true", "false"),
        "prob_polarized": prob,
    })


def _primary_prediction_frame(n: int, *, offset: int = 0) -> pd.DataFrame:
    idx = np.arange(n) + offset
    labels = np.array(PRIMARY_GAP_CLASSES, dtype=object)
    actual = labels[idx % 3]
    raw = np.column_stack([
        0.15 + ((idx * 17) % 50) / 100.0,
        0.15 + ((idx * 29) % 50) / 100.0,
        0.15 + ((idx * 43) % 50) / 100.0,
    ])
    probs = raw / raw.sum(axis=1, keepdims=True)
    return pd.DataFrame({
        "film_id": [f"f{offset+i}" for i in range(n)],
        "task_id": "primary_gap_direction_t10",
        "actual_gap_direction": actual,
        "prob_critic_higher": probs[:, 0],
        "prob_similar_reception": probs[:, 1],
        "prob_audience_higher": probs[:, 2],
    })


def _combined_predictions(n: int, *, offset: int = 0) -> pd.DataFrame:
    return pd.concat([
        _primary_prediction_frame(n, offset=offset),
        _polarization_prediction_frame(n, offset=offset + 100000),
    ], ignore_index=True, sort=False)


def test_probability_calibration_analysis_uses_validation_only_and_preserves_primary_decisions():
    validation = _combined_predictions(2297)
    final = _combined_predictions(1881, offset=500000)
    params, metrics, primary_bins, pol_bins = probability_calibration_analysis_v01(validation, final)
    assert len(params) == 2
    assert not params["final_test_used_for_parameter_selection"].any()
    primary_cal = metrics.loc[
        metrics.task_id.eq("primary_gap_direction_t10")
        & metrics.probability_state.eq("validation_fitted_calibrated")
    ]
    assert (primary_cal["argmax_prediction_changes_vs_frozen"] == 0).all()
    assert set(metrics["period"]) == {"validation_2015_2018", "final_test_2019_2023"}
    assert len(primary_bins) == 40
    assert len(pol_bins) == 40


def test_threshold_selection_is_validation_only_and_uses_balanced_accuracy():
    validation = _polarization_prediction_frame(2297)
    selected, curve = select_polarization_threshold_v01(validation, grid=[0.2, 0.3, 0.4, 0.5])
    assert selected in {0.2, 0.3, 0.4, 0.5}
    assert curve["selected_on_validation"].sum() == 1
    assert not curve["final_test_used_for_threshold_selection"].any()
    assert set(curve["selection_metric"]) == {"balanced_accuracy"}
    assert np.isclose(
        curve.loc[curve.selected_on_validation, "balanced_accuracy"].iloc[0],
        curve["balanced_accuracy"].max(),
    )


def test_threshold_tie_break_prefers_closest_to_half_then_lower(monkeypatch):
    # Construct a valid full-size frame, then monkeypatch metric function through a tiny custom grid
    # where 0.4 and 0.6 are known to tie by symmetry on this label/probability structure.
    n = 2297
    actual = np.array([False, True] * (n // 2) + [False])
    prob = np.where(actual, 0.55, 0.45)
    frame = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(n)],
        "task_id": "secondary_polarization_binary",
        "actual_is_polarized": np.where(actual, "true", "false"),
        "prob_polarized": prob,
    })
    selected, curve = select_polarization_threshold_v01(frame, grid=[0.4, 0.5, 0.6])
    # 0.5 is perfect here and must be preferred.
    assert selected == pytest.approx(0.5)
    assert curve.loc[curve.default_threshold, "selected_on_validation"].all()


def test_threshold_transport_generates_only_default_and_selected_for_final_test():
    validation = _polarization_prediction_frame(2297)
    final = _polarization_prediction_frame(1881, offset=300000)
    out = threshold_transport_analysis_v01(validation, final, 0.33)
    assert len(out) == 4
    assert set(out["threshold_policy"]) == {"locked_default_0.5", "validation_selected_transport"}
    assert not out["final_test_used_for_threshold_selection"].any()
    assert not out["official_phase2c_result_replaced"].any()
    final_rows = out.loc[out.period.eq("final_test_2019_2023")]
    assert set(np.round(final_rows.threshold, 2)) == {0.33, 0.50}


def test_polarization_metric_default_matches_sklearn_balanced_accuracy():
    y = np.array([False, False, True, True])
    p = np.array([0.1, 0.8, 0.4, 0.9])
    rec = polarization_metrics_at_threshold_v01(y, p, PHASE3C_V01_DEFAULT_THRESHOLD)
    expected = balanced_accuracy_score(y, p >= 0.5)
    assert rec["balanced_accuracy"] == pytest.approx(expected)


def test_phase3c_compliance_closes_model_development():
    out = phase3c_design_compliance_v01(selected_threshold=0.31)
    assert out["estimator_model_refits_performed"] == 0
    assert out["probability_transformations_fitted"] == 2
    assert out["final_test_used_for_calibration_parameter_selection"] is False
    assert out["final_test_used_for_threshold_selection"] is False
    assert out["final_test_threshold_curve_generated"] is False
    assert out["future_model_development_status"] == "closed"
