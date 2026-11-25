from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase5b import (
    PHASE5B_REDUNDANCY_THRESHOLD,
    association_between_v01,
    benjamini_hochberg_v01,
    crossfit_v1_reference_v01,
    feature_lists_v01,
    holm_adjust_v01,
    interaction_design_v01,
    nested_ols_f_test_v01,
    ols_hc3_fit_v01,
    one_way_random_intercept_variance_v01,
    phase5b_analysis_protocol_v01,
    redundancy_clusters_v01,
    validate_phase5b_handoff_v01,
)

ROOT = Path(__file__).resolve().parents[1]


def _registry() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / "phase1b" / "phase1b_v01_predictor_eligibility_registry.csv")


def _synthetic_frame(n_per_year: int = 5) -> pd.DataFrame:
    registry = _registry()
    _, _, features = feature_lists_v01(registry)
    rows = []
    rng = np.random.default_rng(12)
    years = np.repeat(np.arange(1970, 2019), n_per_year)
    n = len(years)
    frame = pd.DataFrame({
        "film_id": [f"f{i:05d}" for i in range(n)],
        "imdb_id": [f"tt{i:07d}" for i in range(n)],
        "release_year_us": years,
    })
    for feature in features:
        if feature in frame.columns:
            continue
        if feature == "mpa_rating_group":
            frame[feature] = np.resize(np.array(["G", "PG", "PG-13", "R", "unrated_or_missing"], dtype=object), n)
        elif feature == "tmdb_release_pattern":
            frame[feature] = np.resize(np.array(["limited_only", "theatrical_only", "limited_then_theatrical"], dtype=object), n)
        elif feature == "language_base":
            frame[feature] = np.resize(np.array(["English", "French", "Spanish"], dtype=object), n)
        elif feature == "distributor":
            frame[feature] = np.resize(np.array(["Studio A", "Studio B", "Studio C", "Studio D"], dtype=object), n)
        elif feature == "release_day_of_week_us":
            frame[feature] = np.arange(n) % 7
        elif feature.startswith("genre_") and feature != "genre_count":
            frame[feature] = rng.integers(0, 2, size=n)
        elif feature.startswith("rating_content_"):
            frame[feature] = rng.integers(0, 2, size=n)
        elif feature in {"language_english", "language_missing"}:
            frame[feature] = rng.integers(0, 2, size=n)
        elif "share" in feature:
            frame[feature] = rng.random(n)
        elif "age_mean" in feature:
            frame[feature] = rng.normal(42, 8, size=n)
        elif "age_known_share" in feature:
            frame[feature] = rng.random(n)
        elif feature == "runtime_minutes":
            frame[feature] = rng.normal(105, 15, size=n)
        elif feature == "runtime_minutes_squared":
            # Filled after runtime is guaranteed to exist.
            pass
        elif feature in {"release_month_sin", "release_month_cos"}:
            month = (np.arange(n) % 12) + 1
            angle = 2 * np.pi * month / 12
            frame[feature] = np.sin(angle) if feature.endswith("sin") else np.cos(angle)
        else:
            frame[feature] = np.abs(rng.normal(2, 1.2, size=n))
    if "runtime_minutes_squared" not in frame:
        frame["runtime_minutes_squared"] = frame["runtime_minutes"] ** 2
    frame["genre_count"] = frame[[c for c in features if c.startswith("genre_") and c != "genre_count"]].sum(axis=1)
    # Stable three-class/binary targets and a continuous target with a strong interaction component.
    labels = np.array(["audience_higher", "similar_reception", "critic_higher"], dtype=object)
    frame["gap_direction_class"] = np.resize(labels, n)
    frame["is_polarized"] = (np.arange(n) % 2 == 0)
    frame["score_gap"] = (
        0.15 * (frame["runtime_minutes"] - 105)
        + 8.0 * frame["genre_documentary"].astype(float)
        + 0.8 * (frame["runtime_minutes"] - 105) * frame["genre_documentary"].astype(float)
        + rng.normal(0, 4, size=n)
    )
    frame["critic_score"] = np.clip(65 - frame["score_gap"] / 2, 0, 100)
    frame["audience_score"] = np.clip(frame["critic_score"] + frame["score_gap"], 0, 100)
    return frame


def test_phase5b_handoff_requires_closed_phase5a_and_64_predictors():
    registry = _registry()
    kwargs = {
        "phase5a_compliance": {
            "v2_candidate_selection_may_access_2019_2023": False,
            "historical_2019_2023_benchmark_is_independent_test": False,
            "phase5a_estimator_model_fits_performed": 0,
        },
        "phase5a_summary": {"selection_data_end_year": 2018},
        "phase5a_design_freeze": {"design_frozen": True},
        "predictor_registry": registry,
    }
    validate_phase5b_handoff_v01(**kwargs)
    bad = dict(kwargs)
    bad["phase5a_summary"] = {"selection_data_end_year": 2023}
    with pytest.raises(ValueError, match="2018"):
        validate_phase5b_handoff_v01(**bad)


def test_p_adjustments_are_monotone_and_not_smaller_than_raw():
    raw = np.array([0.001, 0.01, 0.03, 0.2])
    bh = benjamini_hochberg_v01(raw)
    holm = holm_adjust_v01(raw)
    assert np.all(bh >= raw - 1e-12)
    assert np.all(holm >= raw - 1e-12)
    order = np.argsort(raw)
    assert np.all(np.diff(bh[order]) >= -1e-12)
    assert np.all(np.diff(holm[order]) >= -1e-12)


def test_association_measures_identify_perfect_numeric_and_categorical_links():
    x = pd.Series([0, 1, 0, 1, 0, 1])
    y = pd.Series([0, 1, 0, 1, 0, 1])
    measure, absolute_value, signed, n = association_between_v01(x, y, "binary", "binary")
    assert measure == "phi"
    assert absolute_value == pytest.approx(1.0)
    assert signed == pytest.approx(1.0)
    assert n == 6

    a = pd.Series(["a", "b", "a", "b", "a", "b"])
    b = pd.Series(["x", "y", "x", "y", "x", "y"])
    measure2, value2, _, _ = association_between_v01(a, b, "categorical", "categorical")
    assert measure2 == "cramers_v_bias_corrected"
    assert value2 > 0.8


def test_redundancy_representative_prefers_core_over_secondary():
    registry = _registry()
    _, _, features = feature_lists_v01(registry)
    frame = pd.DataFrame({feature: np.arange(10, dtype=float) for feature in features})
    # Populate categorical columns with legal strings so missingness/type details are harmless.
    for feature in ["mpa_rating_group", "tmdb_release_pattern", "language_base", "distributor"]:
        frame[feature] = "x"
    pair = pd.DataFrame([{
        "feature_left": "runtime_minutes",
        "feature_right": "runtime_minutes_squared",
        "absolute_association": 1.0,
    }])
    clusters, selection = redundancy_clusters_v01(frame, registry, pair, threshold=PHASE5B_REDUNDANCY_THRESHOLD)
    row = selection.loc[selection["feature"].eq("runtime_minutes")].iloc[0]
    row2 = selection.loc[selection["feature"].eq("runtime_minutes_squared")].iloc[0]
    assert bool(row["selected"])
    assert not bool(row2["selected"])
    assert row["representative_feature"] == "runtime_minutes"
    assert clusters["cluster_size"].max() == 2


def test_nested_interaction_f_test_detects_strong_runtime_genre_interaction():
    frame = _synthetic_frame(n_per_year=8)
    genres = [c for c in frame.columns if c.startswith("genre_") and c != "genre_count"]
    train = frame.iloc[:300].copy()
    evaluate = frame.iloc[300:].copy()
    main_tr, _, full_tr, _, _, full_names = interaction_design_v01(
        train, evaluate, "runtime_x_genre", genres
    )
    test = nested_ols_f_test_v01(main_tr, full_tr, train["score_gap"].to_numpy(dtype=float))
    assert test["df_num"] > 0
    assert test["p_value"] < 0.05
    assert any("runtime_minutes__z__x__genre_documentary" == name for name in full_names)


def test_ols_hc3_fit_produces_valid_leverage_and_covariance():
    rng = np.random.default_rng(4)
    x0 = rng.normal(size=(150, 3))
    x = np.column_stack([np.ones(150), x0])
    y = 1.0 + 2.0 * x0[:, 0] - x0[:, 1] + rng.normal(scale=0.4, size=150)
    fit = ols_hc3_fit_v01(x, y)
    assert fit.rank == 4
    assert fit.nobs == 150
    assert np.all(fit.leverage >= 0)
    assert np.all(fit.leverage <= 1 + 1e-10)
    assert np.trace(fit.covariance_hc3) > 0
    assert fit.coefficients[1] == pytest.approx(2.0, abs=0.15)


def test_one_way_random_intercept_variance_detects_group_structure():
    rng = np.random.default_rng(9)
    groups = np.repeat([f"g{i}" for i in range(30)], 10)
    offsets = np.repeat(np.linspace(-10, 10, 30), 10)
    y = offsets + rng.normal(scale=2, size=len(groups))
    result = one_way_random_intercept_variance_v01(pd.Series(y), pd.Series(groups))
    assert result["groups"] == 30
    assert result["rows"] == 300
    assert result["icc"] > 0.5


def test_phase5b_protocol_prohibits_benchmark_and_candidate_selection():
    protocol = phase5b_analysis_protocol_v01()
    assert protocol["development_years"] == "1970-2018"
    assert not protocol["historical_benchmark_2019_2023_access_for_analysis"]
    assert not protocol["model_v2_candidate_selection_performed"]
    assert protocol["crossfit_predictive_estimator_fits"] == 15
    assert not protocol["reception_atlas_executed"]


def test_crossfit_v1_reference_uses_five_folds_three_tasks_and_is_diagnostic_only():
    frame = _synthetic_frame(n_per_year=5)
    specs = {
        "selected_specifications": {
            "primary_gap_direction_t10": {
                "model_id": "hist_gradient_boosting", "config_id": "test_primary",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 10},
            },
            "secondary_score_gap_regression": {
                "model_id": "hist_gradient_boosting", "config_id": "test_reg",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 10},
            },
            "secondary_polarization_binary": {
                "model_id": "hist_gradient_boosting", "config_id": "test_pol",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 10},
            },
        }
    }
    predictions, metrics, warnings = crossfit_v1_reference_v01(frame, _registry(), specs)
    assert len(metrics) == 15
    assert metrics["fold_id"].nunique() == 5
    assert metrics["task_id"].nunique() == 3
    assert not metrics["selection_eligible"].any()
    assert predictions["release_year_us"].max() == 2018
    assert set(predictions["task_id"].unique()) == {
        "primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"
    }
    assert list(warnings.columns) == ["analysis", "task_id", "fold_id", "warning_category", "warning_message"]
