from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.labels import classify_gap_direction
from dmc_thesis.phase2a import ModelConfig, _coerce_predictors, _pipeline_for_config, core_feature_roles_v01
from dmc_thesis.phase2b import build_phase2b_train_validation_frames_v01
from dmc_thesis.phase2c import build_phase2c_development_test_frames_v01
from dmc_thesis.phase3b import (
    _metric_scorer,
    PHASE3B_V01_POST_PRIMARY_MODEL_FITS,
    exact_refit_for_interpretability_v01,
    generate_phase3b_figures_v01,
    key_drift_table_v01,
    permutation_importance_stability_v01,
    phase3b_design_compliance_v01,
    primary_results_table_v01,
    review_support_sensitivity_v01,
    sensitivity_registry_v01,
    top_error_review_support_enrichment_v01,
    validate_post_primary_handoff_v01,
)


def _final_specs() -> dict:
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
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 20},
                "primary_metric": "macro_f1",
                "selection_direction": "maximize",
                "validation_2015_2018_primary_metric": 0.4,
            },
            "secondary_score_gap_regression": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_regression",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 20},
                "primary_metric": "mae",
                "selection_direction": "minimize",
                "validation_2015_2018_primary_metric": 10.0,
            },
            "secondary_polarization_binary": {
                "model_id": "hist_gradient_boosting",
                "config_id": "hgb_polarization",
                "params": {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 20},
                "primary_metric": "balanced_accuracy",
                "selection_direction": "maximize",
                "validation_2015_2018_primary_metric": 0.5,
            },
        },
    }


def _guard_payloads():
    consumption = {
        "status": "primary_final_test_consumed_and_model_specifications_locked",
        "primary_test_results_may_change_model_specification": False,
    }
    p2c = {"primary_model_specifications_remain_locked_after_test": True}
    p3a = {
        "primary_model_specifications_locked": True,
        "model_fits_performed": 0,
        "future_model_changes_must_remain_labeled_sensitivity_or_exploratory": True,
    }
    return consumption, p2c, p3a


def test_phase3b_requires_post_primary_lock():
    payloads = _guard_payloads()
    validate_post_primary_handoff_v01(*payloads)
    bad = dict(payloads[2])
    bad["primary_model_specifications_locked"] = False
    with pytest.raises(ValueError, match="Phase 3A post-primary lock"):
        validate_post_primary_handoff_v01(payloads[0], payloads[1], bad)


def test_primary_results_table_attaches_ci_only_to_final():
    timeline = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "stage": "phase2b_validation_checkpoint", "period": "2015-2018", "primary_metric_name": "macro_f1", "primary_metric_value": 0.47},
        {"task_id": "primary_gap_direction_t10", "stage": "phase2c_final_test", "period": "2019-2023", "primary_metric_name": "macro_f1", "primary_metric_value": 0.42},
    ])
    bootstrap = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "percentile_95_ci_lower": 0.39, "percentile_95_ci_upper": 0.44}
    ])
    out = primary_results_table_v01(timeline, bootstrap)
    assert pd.isna(out.loc[out.stage.eq("phase2b_validation_checkpoint"), "percentile_95_ci_lower"]).all()
    assert out.loc[out.stage.eq("phase2c_final_test"), "percentile_95_ci_lower"].iloc[0] == 0.39


def test_key_drift_table_excludes_structural_year_from_top_smd():
    outcome = pd.DataFrame([
        {"period": "final_test_2019_2023", "measure": "score_gap_mean", "level": "all", "value": 1.0, "test_minus_validation": 4.0}
    ])
    predictor = pd.DataFrame([
        {"feature": "release_year_us", "feature_role": "numeric", "validation_mean_or_rate": 2016.0, "final_test_mean_or_rate": 2021.0, "test_minus_validation": 5.0, "standardized_mean_difference_test_minus_validation": 4.0, "total_variation_distance": np.nan, "structural_time_feature": True},
        {"feature": "runtime_minutes", "feature_role": "numeric", "validation_mean_or_rate": 100.0, "final_test_mean_or_rate": 103.0, "test_minus_validation": 3.0, "standardized_mean_difference_test_minus_validation": 0.2, "total_variation_distance": np.nan, "structural_time_feature": False},
        {"feature": "tmdb_release_pattern", "feature_role": "categorical", "validation_mean_or_rate": np.nan, "final_test_mean_or_rate": np.nan, "test_minus_validation": np.nan, "standardized_mean_difference_test_minus_validation": np.nan, "total_variation_distance": 0.25, "structural_time_feature": False},
    ])
    cat = pd.DataFrame([
        {"feature": "tmdb_release_pattern", "level": "limited_only", "validation_rate": 0.3, "final_test_rate": 0.54, "test_minus_validation_rate": 0.24}
    ])
    out = key_drift_table_v01(outcome, predictor, cat)
    assert "release_year_us" not in set(out.feature_or_measure)
    assert "runtime_minutes" in set(out.feature_or_measure)
    assert "limited_only" in set(out.level)


def _prediction_frame(n: int = 30) -> pd.DataFrame:
    ids = [f"f{i}" for i in range(n)]
    classes = np.array(["critic_higher", "similar_reception", "audience_higher"] * ((n + 2) // 3))[:n]
    predicted = np.roll(classes, 1)
    rows = []
    for task in ["primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"]:
        for i, film_id in enumerate(ids):
            rows.append({
                "film_id": film_id,
                "task_id": task,
                "actual_gap_direction": classes[i],
                "predicted_gap_direction": predicted[i],
                "actual_score_gap": float(i - 15),
                "predicted_score_gap": float(i - 13),
                "actual_is_polarized": str(bool(i % 2)).lower(),
                "predicted_is_polarized": str(bool((i + 1) % 2)).lower(),
            })
    return pd.DataFrame(rows)


def test_review_support_sensitivity_never_uses_support_as_predictor():
    preds = _prediction_frame(30)
    phase0 = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(30)],
        "critic_review_support_available": True,
        "archived_critic_review_count": np.arange(1, 31),
        "archived_critic_review_count_band": ["1-4" if i < 5 else "5-39" for i in range(1, 31)],
    })
    summary, bands = review_support_sensitivity_v01(phase0, preds, preds, thresholds=[5, 10])
    assert len(summary) == 3 * 2 * 3
    assert not summary["critic_support_filter_is_predictor"].any()
    assert set(summary["minimum_archived_critic_reviews"]) == {0, 5, 10}
    assert len(bands) > 0


def test_top_error_review_support_enrichment():
    preds = _prediction_frame(30)
    phase0 = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(30)],
        "archived_critic_review_count": np.arange(1, 31),
    })
    high = pd.DataFrame({"film_id": ["f0", "f1", "f2"]})
    reg = pd.DataFrame({"film_id": ["f3", "f4", "f5"]})
    out = top_error_review_support_enrichment_v01(phase0, high, reg, preds)
    assert set(out.error_set) == {"all_final_test_films", "primary_top_high_confidence_errors", "regression_top_largest_errors"}
    assert out.loc[out.error_set.eq("primary_top_high_confidence_errors"), "median_archived_critic_reviews"].iloc[0] == 2.0


def test_exact_refit_reproduces_expected_metric():
    n = 60
    frame = pd.DataFrame({
        "film_id": [f"f{i}" for i in range(n)],
        "imdb_id": [f"tt{i}" for i in range(n)],
        "release_year_us": np.arange(n) % 10 + 2000,
        "runtime_minutes": np.arange(n) + 80,
        "genre_action": (np.arange(n) % 2).astype(int),
        "language_english": (np.arange(n) % 3 != 0).astype(int),
        "mpa_rating_group": ["R", "PG-13", "PG"] * 20,
        "release_day_of_week_us": ["Friday"] * n,
        "tmdb_release_pattern": ["theatrical_only", "limited_only"] * 30,
        "gap_direction_class": ["critic_higher", "similar_reception", "audience_higher"] * 20,
        "score_gap": np.linspace(-40, 40, n),
        "is_polarized": (np.arange(n) % 2 == 0),
    })
    fit = frame.iloc[:45].copy()
    eval_ = frame.iloc[45:].copy()
    config = ModelConfig(
        task_id="primary_gap_direction_t10",
        model_id="hist_gradient_boosting",
        config_id="x",
        params={"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 20},
    )
    roles = core_feature_roles_v01([c for c in frame.columns if c not in {"gap_direction_class", "score_gap", "is_polarized"}])
    xfit = _coerce_predictors(fit, roles)
    xeval = _coerce_predictors(eval_, roles)
    model = _pipeline_for_config(config, roles)
    model.fit(xfit, fit["gap_direction_class"].astype(str))
    expected = f1_macro = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
        eval_["gap_direction_class"].astype(str), model.predict(xeval),
        labels=["critic_higher", "similar_reception", "audience_higher"], average="macro", zero_division=0,
    )
    result = exact_refit_for_interpretability_v01(
        fit,
        eval_,
        [c for c in frame.columns if c not in {"gap_direction_class", "score_gap", "is_polarized"}],
        config,
        expected,
        period="synthetic",
    )
    assert result.primary_metric_value == pytest.approx(f1_macro)



def test_permutation_importance_scorer_handles_string_multiclass_labels():
    from sklearn.dummy import DummyClassifier
    from sklearn.inspection import permutation_importance

    x = pd.DataFrame({"x1": [0, 1, 2, 3, 4, 5], "x2": [1, 1, 0, 0, 1, 0]})
    y = pd.Series([
        "critic_higher",
        "similar_reception",
        "audience_higher",
        "critic_higher",
        "similar_reception",
        "audience_higher",
    ])
    model = DummyClassifier(strategy="most_frequent").fit(x, y)
    out = permutation_importance(
        model,
        x,
        y,
        scoring=_metric_scorer("primary_gap_direction_t10"),
        n_repeats=2,
        random_state=750,
        n_jobs=1,
    )
    assert len(out.importances_mean) == x.shape[1]
    assert np.isfinite(out.importances_mean).all()


def test_permutation_importance_scorers_match_frozen_metric_direction():
    from sklearn.dummy import DummyClassifier, DummyRegressor

    x = pd.DataFrame({"x": [0, 1, 2, 3]})

    y_binary = pd.Series([False, False, True, True])
    clf = DummyClassifier(strategy="most_frequent").fit(x, y_binary)
    binary_score = _metric_scorer("secondary_polarization_binary")(clf, x, y_binary)
    assert binary_score == pytest.approx(0.5)

    y_reg = pd.Series([1.0, 2.0, 3.0, 4.0])
    reg = DummyRegressor(strategy="mean").fit(x, y_reg)
    regression_score = _metric_scorer("secondary_score_gap_regression")(reg, x, y_reg)
    assert regression_score == pytest.approx(-1.0)

def test_permutation_importance_stability():
    imp = pd.DataFrame([
        {"period": "validation_2015_2018", "task_id": "t", "feature": "a", "importance_mean_primary_metric_decrease": .2, "rank_within_period_task": 1},
        {"period": "validation_2015_2018", "task_id": "t", "feature": "b", "importance_mean_primary_metric_decrease": .1, "rank_within_period_task": 2},
        {"period": "final_test_2019_2023", "task_id": "t", "feature": "a", "importance_mean_primary_metric_decrease": .05, "rank_within_period_task": 2},
        {"period": "final_test_2019_2023", "task_id": "t", "feature": "b", "importance_mean_primary_metric_decrease": .3, "rank_within_period_task": 1},
    ])
    out = permutation_importance_stability_v01(imp)
    a = out.loc[out.feature.eq("a")].iloc[0]
    assert a.test_minus_validation_importance == pytest.approx(-0.15)
    assert a.absolute_rank_change == 1


def test_sensitivity_registry_preserves_primary_result():
    reg = sensitivity_registry_v01()
    primary = reg.loc[reg.analysis.eq("locked_primary_T10")].iloc[0]
    assert primary.status == "reference_only"
    assert "never replaced" in primary.definition


def test_phase3b_model_fit_accounting():
    c = phase3b_design_compliance_v01(
        sensitivity_model_fits=4,
        interpretive_model_fits=6,
        permutation_repeats=20,
        figure_count=13,
    )
    assert c["post_primary_model_fits_total"] == PHASE3B_V01_POST_PRIMARY_MODEL_FITS == 10
    assert c["primary_model_specifications_changed"] is False
    assert c["critic_review_support_used_as_model_predictor"] is False


def test_generate_figures_smoke(tmp_path: Path):
    timeline = pd.DataFrame([
        {"task_id": "primary_gap_direction_t10", "stage": "phase2a_inner_temporal_validation", "primary_metric_value": .42},
        {"task_id": "primary_gap_direction_t10", "stage": "phase2b_validation_checkpoint", "primary_metric_value": .47},
        {"task_id": "primary_gap_direction_t10", "stage": "phase2c_final_test", "primary_metric_value": .42},
    ])
    per_class = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10"] * 3,
        "class_label": ["critic_higher", "similar_reception", "audience_higher"],
        "recall": [.7, .3, .3], "f1": [.5, .3, .4],
    })
    conf = pd.DataFrame([
        {"actual_class": a, "predicted_class": p, "row_rate": 1/3}
        for a in ["critic_higher", "similar_reception", "audience_higher"]
        for p in ["critic_higher", "similar_reception", "audience_higher"]
    ])
    outcome = pd.DataFrame([
        {"measure": "gap_direction_class_rate", "level": level, "period": period, "value": value}
        for level, value in [("critic_higher", .34), ("similar_reception", .34), ("audience_higher", .32)]
        for period in ["validation_2015_2018", "final_test_2019_2023"]
    ])
    cat = pd.DataFrame({
        "feature": ["tmdb_release_pattern"] * 3,
        "level": ["limited_and_theatrical", "limited_only", "theatrical_only"],
        "validation_rate": [.06, .30, .64], "final_test_rate": [.05, .54, .41],
    })
    residual = pd.DataFrame({
        "group": ["overall", "2019", "2020", "2021", "2022", "2023"],
        "mae": [19, 18, 18, 18, 20, 24], "mean_error_bias": [-5, -5, 0, -3, -8, -13],
    })
    confidence = pd.DataFrame({
        "confidence_bin": ["<0.40", "0.40-0.49"], "mean_predicted_confidence": [.38, .45], "accuracy": [.37, .42]
    })
    pol = pd.DataFrame({
        "film_count": [100, 100], "mean_predicted_probability": [.2, .5], "observed_polarization_rate": [.3, .4]
    })
    thresh = pd.DataFrame({
        "period": ["validation_2015_2018"] * 3 + ["final_test_2019_2023"] * 3,
        "threshold_points": [5, 10, 15, 5, 10, 15], "macro_f1": [.4, .47, .5, .38, .42, .45]
    })
    imp_rows = []
    for task in ["primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"]:
        for rank, feature in enumerate(["runtime_minutes", "genre_action", "tmdb_release_pattern"], start=1):
            imp_rows.append({"task_id": task, "period": "final_test_2019_2023", "feature": feature, "importance_mean_primary_metric_decrease": .1 / rank, "rank_within_period_task": rank})
    importance = pd.DataFrame(imp_rows)
    paths = generate_phase3b_figures_v01(
        figure_dir=tmp_path,
        timeline=timeline,
        per_class=per_class,
        primary_confusion=conf,
        outcome_shift=outcome,
        categorical_shift=cat,
        residual_summary=residual,
        confidence_bins=confidence,
        polarization_bins=pol,
        threshold_sensitivity=thresh,
        permutation_importance=importance,
    )
    assert len(paths) == 26
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_gap_threshold_sensitivity_uses_predeclared_thresholds_without_retuning():
    from dmc_thesis.phase3b import run_gap_threshold_sensitivity_v01
    from dmc_thesis.phase1c import PRIMARY_GAP_CLASSES
    from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

    rows = []
    assignment_rows = []
    outcome_rows = []
    film_num = 0
    for split, years, n in [
        ("train", [2010, 2011, 2012, 2013, 2014], 45),
        ("validation", [2015, 2016, 2017, 2018], 30),
        ("test", [2019, 2020, 2021, 2022, 2023], 30),
    ]:
        for i in range(n):
            gap = [-25.0, 0.0, 25.0][i % 3]
            year = years[i % len(years)]
            film_id = f"s{film_num}"
            rows.append({
                "film_id": film_id,
                "imdb_id": f"tt{film_num:07d}",
                "release_year_us": year,
                "runtime_minutes": 80 + (i % 40),
                "genre_action": int(i % 2 == 0),
                "language_english": int(i % 4 != 0),
                "mpa_rating_group": ["R", "PG-13", "PG"][i % 3],
                "release_day_of_week_us": "Friday",
                "tmdb_release_pattern": ["theatrical_only", "limited_only"][i % 2],
            })
            assignment_rows.append({
                "film_id": film_id,
                "split": split,
                "release_year_us": year,
                "release_date_us": f"{year}-06-{(i % 20)+1:02d}",
            })
            outcome_rows.append({
                "film_id": film_id,
                "gap_direction_class": str(classify_gap_direction([gap], 10)[0]),
                "score_gap": gap,
                "is_polarized": bool(i % 2),
            })
            film_num += 1
    core = pd.DataFrame(rows)
    assignments = pd.DataFrame(assignment_rows)
    outcomes = pd.DataFrame(outcome_rows)
    specs = _final_specs()
    primary = specs["selected_specifications"]["primary_gap_direction_t10"]
    config = ModelConfig(
        task_id="primary_gap_direction_t10",
        model_id=primary["model_id"],
        config_id=primary["config_id"],
        params=primary["params"],
    )
    roles = core_feature_roles_v01(core.columns)
    train, val = build_phase2b_train_validation_frames_v01(core, assignments, outcomes)
    dev, test = build_phase2c_development_test_frames_v01(core, assignments, outcomes)

    def score(fit, ev):
        model = _pipeline_for_config(config, roles)
        model.fit(_coerce_predictors(fit, roles), fit["gap_direction_class"].astype(str))
        pred = model.predict(_coerce_predictors(ev, roles)).astype(str)
        y = ev["gap_direction_class"].astype(str)
        return {
            "task_id": "primary_gap_direction_t10",
            "model_id": config.model_id,
            "config_id": config.config_id,
            "primary_metric_value": f1_score(y, pred, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0),
            "macro_f1": f1_score(y, pred, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "accuracy": accuracy_score(y, pred),
        }

    p2b = pd.DataFrame([score(train, val)])
    p2c = pd.DataFrame([score(dev, test)])
    scores, per_class, warnings = run_gap_threshold_sensitivity_v01(
        core, assignments, outcomes, specs, p2b, p2c, sensitivity_thresholds=[5, 15]
    )
    assert set(scores["threshold_points"]) == {5, 10, 15}
    assert len(scores) == 6
    assert scores.loc[scores.threshold_points.eq(10), "post_primary_sensitivity"].eq(False).all()
    assert scores.loc[scores.threshold_points.isin([5, 15]), "post_primary_sensitivity"].eq(True).all()
    assert set(per_class["threshold_points"]) == {5, 15}
    assert warnings.empty
    assert scores[[f"{c}_count" for c in PRIMARY_GAP_CLASSES]].gt(0).all().all()
