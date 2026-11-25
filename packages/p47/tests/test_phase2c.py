from __future__ import annotations

import pandas as pd
import pytest

from dmc_thesis.phase2c import (
    build_phase2c_development_test_frames_v01,
    final_test_confusion_matrices_v01,
    frozen_phase2b_final_configs_v01,
    phase2c_design_compliance_v01,
    primary_test_consumption_record_v01,
    run_one_time_final_test_v01,
    validation_to_test_comparison_v01,
)


def _core(years: list[int]) -> pd.DataFrame:
    n = len(years)
    return pd.DataFrame({
        "film_id": [f"film_{i:03d}" for i in range(n)],
        "imdb_id": [f"tt{i:07d}" for i in range(n)],
        "release_year_us": years,
        "release_month_sin": [0.5] * n,
        "release_month_cos": [0.866] * n,
        "release_day_of_week_us": ["Friday" if i % 2 == 0 else "Wednesday" for i in range(n)],
        "runtime_minutes": [90 + (i % 20) for i in range(n)],
        "genre_count": [1] * n,
        "genre_drama": [i % 2 == 0 for i in range(n)],
        "genre_comedy": [i % 3 == 0 for i in range(n)],
        "language_english": [True] * n,
        "language_missing": [False] * n,
        "mpa_rating_group": ["R" if i % 2 else "PG-13" for i in range(n)],
        "tmdb_release_pattern": ["theatrical_only"] * n,
        "director_count": [1] * n,
        "writer_count": [1] * n,
        "principal_cast_count": [6] * n,
    })


def _assignments(core: pd.DataFrame) -> pd.DataFrame:
    years = core["release_year_us"]
    split = ["train" if y <= 2014 else ("validation" if y <= 2018 else "test") for y in years]
    return pd.DataFrame({
        "film_id": core["film_id"],
        "split": split,
        "release_year_us": years,
        "release_date_us": pd.to_datetime([f"{y}-06-01" for y in years]),
    })


def _outcomes(core: pd.DataFrame) -> pd.DataFrame:
    labels = ["critic_higher", "similar_reception", "audience_higher"]
    return pd.DataFrame({
        "film_id": core["film_id"],
        "gap_direction_class": [labels[i % 3] for i in range(len(core))],
        "score_gap": [(-20.0, 0.0, 20.0)[i % 3] for i in range(len(core))],
        "is_polarized": [i % 2 == 0 for i in range(len(core))],
    })


def _final_specs(max_iter: int = 5) -> dict:
    return {
        "status": "final_model_families_frozen_before_final_test",
        "final_test_evaluated": False,
        "phase2c_refit_policy": "refit_each_selected_specification_on_1970_2018_then_evaluate_2019_2023_once",
        "hyperparameter_retuning_after_validation_allowed": False,
        "feature_changes_after_validation_allowed": False,
        "threshold_tuning_after_validation_allowed": False,
        "probability_calibration_after_validation_allowed_before_primary_test": False,
        "selected_specifications": {
            "primary_gap_direction_t10": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_primary",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": max_iter},
                "primary_metric": "macro_f1",
                "validation_2015_2018_primary_metric": 0.46,
                "selection_direction": "maximize",
            },
            "secondary_polarization_binary": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_binary",
                "params": {"learning_rate": 0.1, "max_leaf_nodes": 15, "l2_regularization": 0.0, "max_iter": max_iter},
                "primary_metric": "balanced_accuracy",
                "validation_2015_2018_primary_metric": 0.51,
                "selection_direction": "maximize",
            },
            "secondary_score_gap_regression": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_regression",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": max_iter},
                "primary_metric": "mae",
                "validation_2015_2018_primary_metric": 16.4,
                "selection_direction": "minimize",
            },
        },
    }


def test_frozen_phase2b_final_configs_reconstruct_exact_three_specs():
    configs = frozen_phase2b_final_configs_v01(_final_specs())
    assert len(configs) == 3
    assert {c.task_id for c in configs} == {
        "primary_gap_direction_t10",
        "secondary_polarization_binary",
        "secondary_score_gap_regression",
    }


def test_frozen_final_specs_reject_prior_test_evaluation():
    payload = _final_specs()
    payload["final_test_evaluated"] = True
    with pytest.raises(ValueError, match="already evaluated"):
        frozen_phase2b_final_configs_v01(payload)


def test_development_test_frame_combines_train_and_validation_only():
    years = [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
    core = _core(years)
    development, test = build_phase2c_development_test_frames_v01(core, _assignments(core), _outcomes(core))
    assert development["release_year_us"].max() == 2018
    assert test["release_year_us"].min() == 2019
    assert set(development["split"]) == {"train", "validation"}
    assert set(test["split"]) == {"test"}
    assert not set(development["film_id"]) & set(test["film_id"])


def test_one_time_final_test_runs_three_frozen_specs_only_on_test_rows():
    years = (
        [2010] * 18 + [2012] * 18 + [2014] * 18 +
        [2015] * 18 + [2017] * 18 + [2018] * 18 +
        [2019] * 18 + [2021] * 18 + [2023] * 18
    )
    core = _core(years)
    development, test = build_phase2c_development_test_frames_v01(core, _assignments(core), _outcomes(core))
    configs = frozen_phase2b_final_configs_v01(_final_specs(max_iter=3))
    scores, per_class, predictions, warnings = run_one_time_final_test_v01(
        development, test, core.columns, configs
    )
    assert len(scores) == 3
    assert scores["fit_years"].eq("1970-2018").all()
    assert scores["evaluation_years"].eq("2019-2023").all()
    assert predictions["release_year_us"].between(2019, 2023).all()
    assert set(predictions["film_id"]) == set(test["film_id"])
    assert len(predictions) == len(test) * 3
    assert len(per_class) == 5
    assert set(warnings.columns) >= {"warning_category", "is_convergence_warning"}


def test_confusion_matrices_account_for_every_classification_prediction():
    predictions = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "actual_gap_direction": "critic_higher", "predicted_gap_direction": "critic_higher", "actual_is_polarized": "", "predicted_is_polarized": ""},
        {"task_id": "primary_gap_direction_t10", "actual_gap_direction": "similar_reception", "predicted_gap_direction": "audience_higher", "actual_is_polarized": "", "predicted_is_polarized": ""},
        {"task_id": "primary_gap_direction_t10", "actual_gap_direction": "audience_higher", "predicted_gap_direction": "audience_higher", "actual_is_polarized": "", "predicted_is_polarized": ""},
        {"task_id": "secondary_polarization_binary", "actual_gap_direction": "", "predicted_gap_direction": "", "actual_is_polarized": "false", "predicted_is_polarized": "false"},
        {"task_id": "secondary_polarization_binary", "actual_gap_direction": "", "predicted_gap_direction": "", "actual_is_polarized": "true", "predicted_is_polarized": "false"},
    ])
    cm = final_test_confusion_matrices_v01(predictions)
    assert cm.loc[cm["task_id"].eq("primary_gap_direction_t10"), "count"].sum() == 3
    assert cm.loc[cm["task_id"].eq("secondary_polarization_binary"), "count"].sum() == 2


def test_validation_to_test_comparison_respects_metric_direction():
    scores = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "model_id": "hist_gradient_boosting", "config_id": "a", "primary_metric_name": "macro_f1", "primary_metric_value": 0.50},
        {"task_id": "secondary_polarization_binary", "model_id": "hist_gradient_boosting", "config_id": "b", "primary_metric_name": "balanced_accuracy", "primary_metric_value": 0.49},
        {"task_id": "secondary_score_gap_regression", "model_id": "hist_gradient_boosting", "config_id": "c", "primary_metric_name": "mae", "primary_metric_value": 15.0},
    ])
    out = validation_to_test_comparison_v01(_final_specs(), scores).set_index("task_id")
    assert out.loc["primary_gap_direction_t10", "change_positive_is_better"] == pytest.approx(0.04)
    assert out.loc["secondary_polarization_binary", "change_positive_is_better"] == pytest.approx(-0.02)
    assert out.loc["secondary_score_gap_regression", "change_positive_is_better"] == pytest.approx(1.4)
    assert not out["model_change_permitted_from_this_comparison"].any()


def test_primary_test_consumption_record_locks_models_after_test():
    scores = pd.DataFrame([{"task_id": x} for x in range(3)])
    payload = primary_test_consumption_record_v01(development_rows=11299, test_rows=1881, scores=scores)
    assert payload["final_test_opened_for_primary_evaluation"] is True
    assert payload["primary_test_results_may_change_model_specification"] is False
    assert payload["deterministic_rebuild_for_reproducibility_allowed"] is True
    assert payload["post_primary_analyses_must_be_labeled_sensitivity_or_exploratory"] is True


def test_phase2c_design_compliance_marks_test_consumed_without_retuning():
    scores = pd.DataFrame([{"task_id": x} for x in range(3)])
    warnings = pd.DataFrame(columns=["is_convergence_warning"])
    payload = phase2c_design_compliance_v01(
        development_rows=11299,
        test_rows=1881,
        scores=scores,
        warnings_table=warnings,
    )
    assert payload["final_test_2019_2023_model_performance_computed"] is True
    assert payload["hyperparameter_search_performed"] is False
    assert payload["model_family_selection_performed"] is False
    assert payload["primary_model_specifications_remain_locked_after_test"] is True
