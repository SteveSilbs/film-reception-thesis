from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dmc_thesis.phase3a import (
    bootstrap_final_primary_metrics_v01,
    confusion_with_rates_v01,
    diagnostic_scope_registry_v01,
    frozen_specs_from_phase2b_v01,
    phase3a_design_compliance_v01,
    primary_confidence_diagnostics_v01,
    recompute_primary_metrics_v01,
    regression_residual_diagnostics_v01,
    selected_validation_predictions_v01,
    validate_final_test_predictions_v01,
    validate_phase2c_post_test_lock_v01,
)


def _final_specs():
    return {
        "status": "final_model_families_frozen_before_final_test",
        "selected_specifications": {
            "primary_gap_direction_t10": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_primary",
                "primary_metric": "macro_f1",
                "selection_direction": "maximize",
            },
            "secondary_polarization_binary": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_binary",
                "primary_metric": "balanced_accuracy",
                "selection_direction": "maximize",
            },
            "secondary_score_gap_regression": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_reg",
                "primary_metric": "mae",
                "selection_direction": "minimize",
            },
        },
    }


def _small_predictions() -> pd.DataFrame:
    rows = []
    labels = ["critic_higher", "similar_reception", "audience_higher"]
    primary_pred = ["critic_higher", "audience_higher", "audience_higher", "similar_reception", "critic_higher", "audience_higher"]
    for i, actual in enumerate(labels * 2):
        probs = {
            "critic_higher": [0.8, 0.1, 0.1][i % 3],
            "similar_reception": [0.1, 0.3, 0.1][i % 3],
            "audience_higher": [0.1, 0.6, 0.8][i % 3],
        }
        rows.append({
            "film_id": f"f{i}", "imdb_id": f"tt{i:07d}", "release_year_us": 2020 + i % 3,
            "task_id": "primary_gap_direction_t10", "model_id": "hist_gradient_boosting", "config_id": "hgb_primary",
            "actual_gap_direction": actual, "predicted_gap_direction": primary_pred[i],
            "actual_score_gap": np.nan, "predicted_score_gap": np.nan,
            "actual_is_polarized": "", "predicted_is_polarized": "",
            "prob_critic_higher": probs["critic_higher"], "prob_similar_reception": probs["similar_reception"],
            "prob_audience_higher": probs["audience_higher"], "prob_polarized": np.nan,
        })
    for i, actual in enumerate([False, True, False, True, False, True]):
        prob = [0.1, 0.7, 0.4, 0.2, 0.3, 0.8][i]
        pred = prob >= 0.5
        rows.append({
            "film_id": f"f{i}", "imdb_id": f"tt{i:07d}", "release_year_us": 2020 + i % 3,
            "task_id": "secondary_polarization_binary", "model_id": "hist_gradient_boosting", "config_id": "hgb_binary",
            "actual_gap_direction": "", "predicted_gap_direction": "",
            "actual_score_gap": np.nan, "predicted_score_gap": np.nan,
            "actual_is_polarized": str(actual).lower(), "predicted_is_polarized": str(pred).lower(),
            "prob_critic_higher": np.nan, "prob_similar_reception": np.nan, "prob_audience_higher": np.nan,
            "prob_polarized": prob,
        })
    actual_gaps = [-20, -5, 0, 12, 25, 40]
    pred_gaps = [-15, -8, 2, 9, 20, 30]
    for i, (actual, pred) in enumerate(zip(actual_gaps, pred_gaps)):
        rows.append({
            "film_id": f"f{i}", "imdb_id": f"tt{i:07d}", "release_year_us": 2020 + i % 3,
            "task_id": "secondary_score_gap_regression", "model_id": "hist_gradient_boosting", "config_id": "hgb_reg",
            "actual_gap_direction": "", "predicted_gap_direction": "",
            "actual_score_gap": actual, "predicted_score_gap": pred,
            "actual_is_polarized": "", "predicted_is_polarized": "",
            "prob_critic_higher": np.nan, "prob_similar_reception": np.nan, "prob_audience_higher": np.nan,
            "prob_polarized": np.nan,
        })
    return pd.DataFrame(rows)


def test_frozen_specs_parse_exact_three_tasks():
    specs = frozen_specs_from_phase2b_v01(_final_specs())
    assert set(specs) == {
        "primary_gap_direction_t10",
        "secondary_polarization_binary",
        "secondary_score_gap_regression",
    }
    assert specs["secondary_score_gap_regression"].selection_direction == "minimize"


def test_selected_validation_predictions_filters_only_frozen_configurations():
    specs = _final_specs()
    rows = []
    for task_id, rec in specs["selected_specifications"].items():
        for i in range(2297):
            rows.append({
                "film_id": f"{task_id}_{i}", "task_id": task_id,
                "model_id": rec["model_id"], "config_id": rec["config_id"],
                "release_year_us": 2015 + i % 4,
            })
        rows.append({
            "film_id": f"extra_{task_id}", "task_id": task_id,
            "model_id": "other", "config_id": "other", "release_year_us": 2017,
        })
    out = selected_validation_predictions_v01(pd.DataFrame(rows), specs)
    assert len(out) == 2297 * 3
    assert "other" not in set(out["model_id"])


def test_recompute_primary_metrics_returns_all_three_tasks():
    out = recompute_primary_metrics_v01(_small_predictions())
    assert set(out["task_id"]) == {
        "primary_gap_direction_t10",
        "secondary_polarization_binary",
        "secondary_score_gap_regression",
    }
    reg = out.loc[out["task_id"].eq("secondary_score_gap_regression")].iloc[0]
    assert math.isclose(reg["mae"], np.mean([5, 3, 2, 3, 5, 10]))


def test_confusion_rows_sum_to_task_support():
    pred = _small_predictions()
    conf = confusion_with_rates_v01(pred, "primary_gap_direction_t10")
    assert conf["count"].sum() == 6
    for _, group in conf.groupby("actual_class"):
        assert math.isclose(group["row_rate"].sum(), 1.0)


def test_primary_confidence_diagnostics_reports_errors_without_refit():
    pred = _small_predictions()
    outcomes = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(6)],
        "critic_score": [70] * 6,
        "audience_score": [50, 65, 70, 82, 95, 100],
        "score_gap": [-20, -5, 0, 12, 25, 30],
    })
    backbone = pd.DataFrame({"film_id": [f"f{i}" for i in range(6)], "title": [f"Title {i}" for i in range(6)]})
    core = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(6)],
        "runtime_minutes": [100] * 6,
        "language_english": [True] * 6,
        "language_missing": [False] * 6,
        "mpa_rating_group": ["R"] * 6,
        "tmdb_release_pattern": ["theatrical_only"] * 6,
    })
    bins, errors = primary_confidence_diagnostics_v01(pred, outcomes, backbone, core, top_n=5)
    assert bins["film_count"].sum() == 6
    assert len(errors) > 0
    assert "title" in errors.columns
    assert errors["predicted_confidence"].is_monotonic_decreasing


def test_regression_residual_sign_is_predicted_minus_actual():
    pred = _small_predictions()
    outcomes = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(6)],
        "critic_score": [50] * 6,
        "audience_score": [30, 45, 50, 62, 75, 90],
        "score_gap": [-20, -5, 0, 12, 25, 40],
    })
    backbone = pd.DataFrame({"film_id": [f"f{i}" for i in range(6)], "title": [f"Title {i}" for i in range(6)]})
    core = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(6)],
        "runtime_minutes": [90] * 6,
        "language_english": [True] * 6,
        "language_missing": [False] * 6,
        "mpa_rating_group": ["PG"] * 6,
        "tmdb_release_pattern": ["theatrical_only"] * 6,
    })
    summary, residuals, largest = regression_residual_diagnostics_v01(pred, outcomes, backbone, core, top_n=3)
    first = residuals.iloc[0]
    assert first["residual_predicted_minus_actual"] == 5
    assert summary.iloc[0]["film_count"] == 6
    assert largest.iloc[0]["absolute_error"] == 10


def test_bootstrap_is_deterministic_with_fixed_seed():
    pred = _small_predictions()
    a = bootstrap_final_primary_metrics_v01(pred, replicates=50, seed=123)
    b = bootstrap_final_primary_metrics_v01(pred, replicates=50, seed=123)
    pd.testing.assert_frame_equal(a, b)
    assert (a["percentile_95_ci_lower"] <= a["observed_final_test_metric"]).all()
    assert (a["percentile_95_ci_upper"] >= a["observed_final_test_metric"]).all()


def test_diagnostic_registry_explicitly_prohibits_model_changes():
    registry = diagnostic_scope_registry_v01()
    prohibited = registry.loc[registry["status"].eq("prohibited_in_phase3a"), "diagnostic"].tolist()
    assert "model_refit_or_retuning" in prohibited
    assert "threshold_or_calibration_fit" in prohibited
    assert "feature_or_model_family_selection" in prohibited


def test_phase3a_compliance_records_zero_model_fits():
    rec = phase3a_design_compliance_v01(
        final_test_rows=1881, validation_rows=2297, core_features=37, bootstrap_replicates=2000
    )
    assert rec["model_fits_performed"] == 0
    assert rec["primary_model_specifications_locked"] is True
    assert rec["primary_conclusions_may_not_be_redefined_from_phase3a"] is True


def test_validate_final_test_predictions_requires_exact_locked_streams():
    specs = _final_specs()
    base = _small_predictions()
    rows = []
    # Repeat each task's six-row pattern to exactly 1881 rows using unique IDs.
    for task_id, rec in specs["selected_specifications"].items():
        task = base.loc[base["task_id"].eq(task_id)].reset_index(drop=True)
        for i in range(1881):
            row = task.iloc[i % len(task)].to_dict()
            row["film_id"] = f"{task_id}_{i}"
            row["imdb_id"] = f"tt{i:07d}"
            row["model_id"] = rec["model_id"]
            row["config_id"] = rec["config_id"]
            rows.append(row)
    out = validate_final_test_predictions_v01(pd.DataFrame(rows), specs)
    assert len(out) == 1881 * 3


def test_phase2c_post_test_lock_accepts_actual_phase2c_v01_schema():
    consumption = {
        "status": "primary_final_test_consumed_and_model_specifications_locked",
        "final_test_opened_for_primary_evaluation": True,
        "primary_test_results_may_change_model_specification": False,
    }
    compliance = {
        "primary_model_specifications_remain_locked_after_test": True,
        "hyperparameter_search_performed": False,
        "model_family_selection_performed": False,
    }
    validate_phase2c_post_test_lock_v01(consumption, compliance)


def test_phase2c_post_test_lock_rejects_missing_actual_lock_key():
    consumption = {
        "status": "primary_final_test_consumed_and_model_specifications_locked",
        "final_test_opened_for_primary_evaluation": True,
        "primary_test_results_may_change_model_specification": False,
    }
    compliance = {
        "primary_model_specifications_locked_after_final_test": True,
        "hyperparameter_search_performed": False,
        "model_family_selection_performed": False,
    }
    import pytest
    with pytest.raises(ValueError, match="remain locked"):
        validate_phase2c_post_test_lock_v01(consumption, compliance)
