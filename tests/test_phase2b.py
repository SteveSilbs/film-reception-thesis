from __future__ import annotations

import pandas as pd

from dmc_thesis.phase2a import ModelConfig
from dmc_thesis.phase2b import (
    build_phase2b_train_validation_frames_v01,
    final_model_specifications_v01,
    frozen_phase2a_configs_v01,
    phase2b_design_compliance_v01,
    run_frozen_family_validation_v01,
    select_final_family_on_validation_v01,
)


def _core(years: list[int]) -> pd.DataFrame:
    n = len(years)
    return pd.DataFrame({
        "film_id": [f"f{i}" for i in range(n)],
        "imdb_id": [f"tt{i:07d}" for i in range(n)],
        "release_year_us": years,
        "release_month_sin": [0.0] * n,
        "release_month_cos": [1.0] * n,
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


def _selected_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "model_id": "dummy_prior", "selected_config_id": "dummy_prior_default", "selected_params_json": "{}", "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "primary_gap_direction_t10", "model_id": "multinomial_logistic_l2", "selected_config_id": "logistic_C_10", "selected_params_json": '{"C":10.0}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "primary_gap_direction_t10", "model_id": "hist_gradient_boosting", "selected_config_id": "hgb_a", "selected_params_json": '{"learning_rate":0.05,"max_leaf_nodes":31,"l2_regularization":1.0,"max_iter":150}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_score_gap_regression", "model_id": "dummy_median", "selected_config_id": "dummy_median_default", "selected_params_json": "{}", "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_score_gap_regression", "model_id": "ridge", "selected_config_id": "ridge_alpha_1", "selected_params_json": '{"alpha":1.0}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_score_gap_regression", "model_id": "hist_gradient_boosting", "selected_config_id": "hgb_b", "selected_params_json": '{"learning_rate":0.05,"max_leaf_nodes":15,"l2_regularization":1.0,"max_iter":150}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_polarization_binary", "model_id": "dummy_prior", "selected_config_id": "dummy_prior_default", "selected_params_json": "{}", "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_polarization_binary", "model_id": "logistic_l2", "selected_config_id": "logistic_C_10", "selected_params_json": '{"C":10.0}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
        {"task_id": "secondary_polarization_binary", "model_id": "hist_gradient_boosting", "selected_config_id": "hgb_c", "selected_params_json": '{"learning_rate":0.1,"max_leaf_nodes":31,"l2_regularization":0.0,"max_iter":150}', "model_family_selected_as_final": False, "validation_2015_2018_used": False, "test_2019_2023_used": False},
    ])


def test_frozen_configs_reconstruct_exact_nine_phase2a_choices():
    configs = frozen_phase2a_configs_v01(_selected_table())
    assert len(configs) == 9
    assert len({(c.task_id, c.model_id) for c in configs}) == 9
    assert next(c for c in configs if c.config_id == "ridge_alpha_1").params == {"alpha": 1.0}


def test_train_validation_frame_excludes_final_test_rows():
    years = [2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2023, 2011, 2010]
    core = _core(years)
    train, validation = build_phase2b_train_validation_frames_v01(core, _assignments(core), _outcomes(core))
    assert train["release_year_us"].max() <= 2014
    assert validation["release_year_us"].between(2015, 2018).all()
    assert not set(core.loc[core["release_year_us"].ge(2019), "film_id"]) & set(pd.concat([train, validation])["film_id"])


def test_frozen_family_validation_runs_without_test_rows_and_produces_predictions():
    years = [2010] * 12 + [2011] * 12 + [2012] * 12 + [2015] * 12 + [2016] * 12 + [2019] * 12
    core = _core(years)
    train, validation = build_phase2b_train_validation_frames_v01(core, _assignments(core), _outcomes(core))
    configs = frozen_phase2a_configs_v01(_selected_table())
    scores, per_class, predictions, warnings = run_frozen_family_validation_v01(train, validation, core.columns, configs)
    assert len(scores) == 9
    assert scores["evaluation_years"].eq("2015-2018").all()
    assert predictions["release_year_us"].between(2015, 2018).all()
    assert set(predictions["film_id"]) == set(validation["film_id"])
    assert len(per_class) == 15
    assert set(warnings.columns) >= {"warning_category", "is_convergence_warning"}


def test_family_selection_maximizes_primary_metric_only_for_classification():
    scores = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "model_id": "dummy_prior", "config_id": "d", "params_json": "{}", "primary_metric_name": "macro_f1", "primary_metric_value": .20, "accuracy": .99},
        {"task_id": "primary_gap_direction_t10", "model_id": "multinomial_logistic_l2", "config_id": "l", "params_json": '{"C":10}', "primary_metric_name": "macro_f1", "primary_metric_value": .40, "accuracy": .50},
        {"task_id": "primary_gap_direction_t10", "model_id": "hist_gradient_boosting", "config_id": "h", "params_json": '{}', "primary_metric_name": "macro_f1", "primary_metric_value": .45, "accuracy": .40},
    ])
    out = select_final_family_on_validation_v01(scores)
    assert out.iloc[0]["selected_model_id"] == "hist_gradient_boosting"
    assert out.iloc[0]["secondary_metrics_used_for_selection"] == False


def test_family_selection_minimizes_mae_for_regression():
    scores = pd.DataFrame([
        {"task_id": "secondary_score_gap_regression", "model_id": "dummy_median", "config_id": "d", "params_json": "{}", "primary_metric_name": "mae", "primary_metric_value": 16.0},
        {"task_id": "secondary_score_gap_regression", "model_id": "ridge", "config_id": "r", "params_json": '{}', "primary_metric_name": "mae", "primary_metric_value": 15.0},
        {"task_id": "secondary_score_gap_regression", "model_id": "hist_gradient_boosting", "config_id": "h", "params_json": '{}', "primary_metric_name": "mae", "primary_metric_value": 14.0},
    ])
    out = select_final_family_on_validation_v01(scores)
    assert out.iloc[0]["selected_model_id"] == "hist_gradient_boosting"


def test_exact_primary_metric_tie_prefers_simpler_family():
    scores = pd.DataFrame([
        {"task_id": "secondary_polarization_binary", "model_id": "dummy_prior", "config_id": "d", "params_json": "{}", "primary_metric_name": "balanced_accuracy", "primary_metric_value": .5},
        {"task_id": "secondary_polarization_binary", "model_id": "logistic_l2", "config_id": "l", "params_json": '{}', "primary_metric_name": "balanced_accuracy", "primary_metric_value": .6},
        {"task_id": "secondary_polarization_binary", "model_id": "hist_gradient_boosting", "config_id": "h", "params_json": '{}', "primary_metric_name": "balanced_accuracy", "primary_metric_value": .6},
    ])
    out = select_final_family_on_validation_v01(scores)
    assert out.iloc[0]["selected_model_id"] == "logistic_l2"


def test_final_spec_freezes_three_tasks_and_keeps_test_sealed():
    selection = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "selected_model_id": "hist_gradient_boosting", "selected_config_id": "h1", "selected_params_json": '{}', "primary_metric_name": "macro_f1", "validation_primary_metric": .45, "selection_direction": "maximize"},
        {"task_id": "secondary_score_gap_regression", "selected_model_id": "ridge", "selected_config_id": "r1", "selected_params_json": '{"alpha":1}', "primary_metric_name": "mae", "validation_primary_metric": 15.0, "selection_direction": "minimize"},
        {"task_id": "secondary_polarization_binary", "selected_model_id": "logistic_l2", "selected_config_id": "l1", "selected_params_json": '{"C":10}', "primary_metric_name": "balanced_accuracy", "validation_primary_metric": .51, "selection_direction": "maximize"},
    ])
    payload = final_model_specifications_v01(selection)
    assert payload["final_test_evaluated"] is False
    assert payload["hyperparameter_retuning_after_validation_allowed"] is False
    assert len(payload["selected_specifications"]) == 3


def test_design_compliance_keeps_test_unopened():
    scores = pd.DataFrame([{"x": i} for i in range(9)])
    selection = pd.DataFrame([{"x": i} for i in range(3)])
    payload = phase2b_design_compliance_v01(
        train_rows=9002,
        validation_rows=2297,
        test_rows_reserved=1881,
        scores=scores,
        selection=selection,
    )
    assert payload["test_2019_2023_model_performance_computed"] is False
    assert payload["test_2019_2023_predictions_generated"] is False
    assert payload["hyperparameter_search_performed"] is False
    assert payload["final_model_specifications_frozen_for_phase2c"] is True
