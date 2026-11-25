from __future__ import annotations

import pandas as pd

from dmc_thesis.phase2a import (
    ModelConfig,
    aggregate_inner_validation_v01,
    build_phase2a_training_frame_v01,
    core_feature_roles_v01,
    iter_model_configs_v01,
    model_config_registry_v01,
    phase2a_design_compliance_v01,
    run_inner_temporal_validation_v01,
    select_hyperparameters_within_family_v01,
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
        "score_gap": [-20.0, 0.0, 20.0] * (len(core) // 3) + [-20.0, 0.0, 20.0][: len(core) % 3],
        "is_polarized": [i % 2 == 0 for i in range(len(core))],
    })


def test_training_frame_drops_validation_and_test_before_modeling():
    core = _core([2012, 2013, 2014, 2015, 2018, 2019, 2023])
    out = build_phase2a_training_frame_v01(core, _assignments(core), _outcomes(core))
    assert set(out["release_year_us"]) == {2012, 2013, 2014}
    assert set(out["split"]) == {"train"}


def test_model_config_registry_is_predeclared_and_complete():
    registry = model_config_registry_v01()
    assert len(registry) == 39
    assert registry["predeclared_before_fitting"].all()
    counts = registry.groupby(["task_id", "model_id"]).size().to_dict()
    assert counts[("primary_gap_direction_t10", "multinomial_logistic_l2")] == 4
    assert counts[("primary_gap_direction_t10", "hist_gradient_boosting")] == 8
    assert counts[("secondary_score_gap_regression", "ridge")] == 4
    assert counts[("secondary_polarization_binary", "hist_gradient_boosting")] == 8


def test_core_feature_roles_separate_categorical_binary_numeric():
    core = _core([2000, 2001])
    roles = core_feature_roles_v01(core.columns)
    assert "release_day_of_week_us" in roles["categorical"]
    assert "mpa_rating_group" in roles["categorical"]
    assert "genre_drama" in roles["binary"]
    assert "language_english" in roles["binary"]
    assert "runtime_minutes" in roles["numeric"]
    assert "film_id" not in sum(roles.values(), [])


def test_inner_validation_can_run_on_training_era_only_with_unseen_category():
    years = [1998] * 12 + [1999] * 12 + [2000] * 12
    core = _core(years)
    # Introduce a category appearing only in evaluation; OHE must ignore it rather than refit globally.
    core.loc[core["release_year_us"].eq(2000), "release_day_of_week_us"] = "Tuesday"
    training = build_phase2a_training_frame_v01(core, _assignments(core), _outcomes(core))
    fold = [{
        "fold_id": "tiny",
        "train_start_year": 1998,
        "train_end_year": 1999,
        "validation_start_year": 2000,
        "validation_end_year": 2000,
    }]
    configs = [
        ModelConfig("primary_gap_direction_t10", "dummy_prior", "dummy", {}),
        ModelConfig("primary_gap_direction_t10", "multinomial_logistic_l2", "logit", {"C": 1.0}),
    ]
    scores, per_class, warnings = run_inner_temporal_validation_v01(
        training, core.columns, configs=configs, folds=fold
    )
    assert len(scores) == 2
    assert set(scores["evaluation_years"]) == {"2000-2000"}
    assert scores["primary_metric_value"].notna().all()
    assert len(per_class) == 6
    assert set(warnings.columns) >= {"warning_category", "is_convergence_warning"}


def test_hyperparameter_selection_occurs_within_each_family_only():
    agg = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "model_id": "dummy_prior", "config_id": "d", "params_json": "{}", "primary_metric_name": "macro_f1", "folds_completed": 4, "primary_metric_mean": .20, "primary_metric_sd": .01},
        {"task_id": "primary_gap_direction_t10", "model_id": "multinomial_logistic_l2", "config_id": "a", "params_json": '{"C":0.1}', "primary_metric_name": "macro_f1", "folds_completed": 4, "primary_metric_mean": .40, "primary_metric_sd": .03},
        {"task_id": "primary_gap_direction_t10", "model_id": "multinomial_logistic_l2", "config_id": "b", "params_json": '{"C":1}', "primary_metric_name": "macro_f1", "folds_completed": 4, "primary_metric_mean": .45, "primary_metric_sd": .04},
    ])
    selected = select_hyperparameters_within_family_v01(agg)
    assert len(selected) == 2
    assert selected.loc[selected["model_id"].eq("multinomial_logistic_l2"), "selected_config_id"].iloc[0] == "b"
    assert not selected["model_family_selected_as_final"].any()
    assert not selected["validation_2015_2018_used"].any()
    assert not selected["test_2019_2023_used"].any()


def test_regression_hyperparameter_selection_minimizes_mae():
    agg = pd.DataFrame([
        {"task_id": "secondary_score_gap_regression", "model_id": "ridge", "config_id": "a", "params_json": '{"alpha":1}', "primary_metric_name": "mae", "folds_completed": 4, "primary_metric_mean": 15.0, "primary_metric_sd": .2},
        {"task_id": "secondary_score_gap_regression", "model_id": "ridge", "config_id": "b", "params_json": '{"alpha":10}', "primary_metric_name": "mae", "folds_completed": 4, "primary_metric_mean": 13.0, "primary_metric_sd": .3},
    ])
    selected = select_hyperparameters_within_family_v01(agg)
    assert selected.iloc[0]["selected_config_id"] == "b"


def test_aggregate_uses_only_provided_inner_folds():
    scores = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "model_id": "dummy_prior", "config_id": "d", "params_json": "{}", "fold_id": f"inner_{i}", "primary_metric_name": "macro_f1", "primary_metric_value": .2 + i / 100}
        for i in range(1, 5)
    ])
    agg = aggregate_inner_validation_v01(scores)
    assert agg.iloc[0]["folds_completed"] == 4
    assert agg.iloc[0]["primary_metric_mean"] > .2


def test_design_compliance_never_claims_holdout_evaluation():
    scores = pd.DataFrame({"evaluation_years": ["2000-2004", "2005-2008", "2009-2011", "2012-2014"]})
    payload = phase2a_design_compliance_v01(training_rows=9002, core_feature_count=37, fold_scores=scores)
    assert payload["maximum_inner_evaluation_year"] == 2014
    assert payload["validation_2015_2018_model_performance_computed"] is False
    assert payload["test_2019_2023_model_performance_computed"] is False
    assert payload["model_family_selected_as_final"] is False


def test_no_secondary_predictor_config_is_present():
    registry = model_config_registry_v01()
    assert len(list(iter_model_configs_v01())) == len(registry)
    # Model registry controls estimators; predictor set remains the frozen core matrix only.
    assert "expanded_predictors" not in registry.to_csv(index=False)
