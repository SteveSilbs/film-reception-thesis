from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase2a import ModelConfig
from dmc_thesis.phase5a import TemporalFold
from dmc_thesis.phase5b import feature_lists_v01, feature_type_map_v01
from dmc_thesis.phase5c import (
    PHASE5C_RARE_CATEGORY_MIN_TRAINING_ROWS,
    SELECTION_CANDIDATES,
    _eligible_release_experts,
    aggregate_candidate_metrics_v01,
    paired_development_comparison_v01,
    phase5c_candidate_grid_v01,
    phase5c_protocol_v01,
    prepare_candidate_frames_v01,
    run_phase5c_competition_v01,
    select_phase5c_winners_v01,
    selected_prediction_subset_v01,
    validate_phase5c_handoff_v01,
)

ROOT = Path(__file__).resolve().parents[1]


def _registry() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / "phase1b" / "phase1b_v01_predictor_eligibility_registry.csv")


def _frame(n_per_year: int = 5) -> pd.DataFrame:
    registry = _registry()
    _, _, features = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    years = np.repeat(np.arange(1970, 2019), n_per_year)
    n = len(years)
    rng = np.random.default_rng(51)
    frame = pd.DataFrame({
        "film_id": [f"p5c_{i:05d}" for i in range(n)],
        "imdb_id": [f"tt9{i:06d}" for i in range(n)],
        "release_year_us": years,
    })
    for feature in features:
        if feature in frame:
            continue
        typ = types[feature]
        if feature == "mpa_rating_group":
            frame[feature] = np.resize(np.array(["G", "PG", "PG-13", "R", "unrated_or_missing"], dtype=object), n)
        elif feature == "tmdb_release_pattern":
            frame[feature] = np.resize(np.array(["limited_only", "theatrical_only", "limited_and_theatrical"], dtype=object), n)
        elif feature == "language_base":
            frame[feature] = np.resize(np.array(["English", "French", "Spanish", "German"], dtype=object), n)
        elif feature == "distributor":
            frame[feature] = np.resize(np.array(["Studio A", "Studio B", "Studio C", "Tiny Label"], dtype=object), n)
        elif typ == "categorical":
            frame[feature] = np.resize(np.array(["a", "b", "c"], dtype=object), n)
        elif typ == "binary":
            frame[feature] = rng.integers(0, 2, size=n)
        else:
            frame[feature] = rng.normal(2.0, 1.0, size=n)
    # Replace specific bounded/structured variables with sensible values.
    frame["runtime_minutes"] = rng.normal(105, 15, size=n)
    if "runtime_minutes_squared" in frame:
        frame["runtime_minutes_squared"] = frame["runtime_minutes"] ** 2
    genre_cols = [c for c in features if c.startswith("genre_") and c != "genre_count"]
    frame["genre_count"] = frame[genre_cols].sum(axis=1)
    labels = np.array(["audience_higher", "similar_reception", "critic_higher"], dtype=object)
    frame["gap_direction_class"] = np.resize(labels, n)
    frame["is_polarized"] = (np.arange(n) % 2 == 0)
    frame["score_gap"] = (
        0.15 * (frame["runtime_minutes"] - 105)
        + 7.0 * pd.to_numeric(frame["genre_documentary"], errors="coerce").fillna(0)
        + rng.normal(0, 5, size=n)
    )
    frame["critic_score"] = np.clip(65 - frame["score_gap"] / 2, 0, 100)
    frame["audience_score"] = np.clip(frame["critic_score"] + frame["score_gap"], 0, 100)
    return frame


def _final_specs(max_iter: int = 5) -> dict:
    params = {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": max_iter}
    return {"selected_specifications": {
        "primary_gap_direction_t10": {"model_id": "hist_gradient_boosting", "config_id": "m0_primary", "params": params},
        "secondary_score_gap_regression": {"model_id": "hist_gradient_boosting", "config_id": "m0_reg", "params": params},
        "secondary_polarization_binary": {"model_id": "hist_gradient_boosting", "config_id": "m0_pol", "params": params},
    }}


def test_phase5c_handoff_requires_closed_development_only_phase5b():
    validate_phase5c_handoff_v01(
        phase5a_summary={"design_frozen": True, "selection_data_end_year": 2018, "historical_benchmark_eligible_for_v2_selection": False},
        phase5a_compliance={"v2_candidate_selection_may_access_2019_2023": False},
        phase5b_summary={"development_year_end": 2018, "historical_benchmark_2019_2023_rows_materialized": 0, "model_v2_candidate_selection_performed": False, "model_v2_selection_eligible_candidate_fits": 0},
        phase5b_compliance={"reception_atlas_executed": False},
        predictor_registry=_registry(),
    )
    with pytest.raises(ValueError, match="2019-2023"):
        validate_phase5c_handoff_v01(
            phase5a_summary={"design_frozen": True, "selection_data_end_year": 2018, "historical_benchmark_eligible_for_v2_selection": False},
            phase5a_compliance={"v2_candidate_selection_may_access_2019_2023": True},
            phase5b_summary={"development_year_end": 2018, "historical_benchmark_2019_2023_rows_materialized": 0, "model_v2_candidate_selection_performed": False, "model_v2_selection_eligible_candidate_fits": 0},
            phase5b_compliance={"reception_atlas_executed": False},
            predictor_registry=_registry(),
        )


def test_candidate_grid_is_exactly_eight_configs_per_task_candidate():
    grid = phase5c_candidate_grid_v01()
    assert len(grid) == 3 * 4 * 8
    assert set(grid["candidate_id"]) == set(SELECTION_CANDIDATES)
    counts = grid.groupby(["task_id", "candidate_id"]).size()
    assert counts.eq(8).all()


def test_p2_interactions_are_fold_local_and_p3_prunes_redundancy():
    frame = _frame(4)
    fit = frame.loc[frame["release_year_us"].le(2008)].copy()
    evaluate = frame.loc[frame["release_year_us"].between(2009, 2011)].copy()
    p2 = prepare_candidate_frames_v01(fit, evaluate, _registry(), "M2_interaction_hgb")
    assert len(p2.interaction_features) > 20
    assert all(c.startswith("int__") for c in p2.interaction_features)
    assert set(p2.interaction_features).issubset(p2.x_fit.columns)
    _, _, expanded = feature_lists_v01(_registry())
    precomputed = [f for f in expanded if f != "runtime_minutes_squared"]
    p3 = prepare_candidate_frames_v01(
        fit, evaluate, _registry(), "M3_redundancy_controlled_hgb",
        p3_base_retained=precomputed,
    )
    assert len(p3.retained_features) <= len(p2.retained_features)
    assert "runtime_minutes" in p3.retained_features
    assert "runtime_minutes_squared" in p3.dropped_features


def test_high_cardinality_mapping_uses_training_count_and_maps_unseen():
    frame = _frame(3)
    fit = frame.iloc[:80].copy(); evaluate = frame.iloc[80:100].copy()
    fit["distributor"] = ["Common"] * 79 + ["Rare"]
    evaluate["distributor"] = ["Never Seen"] * len(evaluate)
    p1 = prepare_candidate_frames_v01(fit, evaluate, _registry(), "M1_expanded_hgb")
    assert set(p1.x_eval["distributor"].astype(str)) == {"<rare_or_unseen>"}
    record = next(r for r in p1.rare_level_records if r["feature"] == "distributor")
    assert record["min_training_count"] == PHASE5C_RARE_CATEGORY_MIN_TRAINING_ROWS
    assert record["evaluation_unseen_or_rare_rows"] == len(evaluate)


def test_release_expert_support_requires_500_rows_and_class_support():
    frame = _frame(15)  # 735 rows
    frame["tmdb_release_pattern"] = "limited_only"
    eligibility = _eligible_release_experts(frame, "primary_gap_direction_t10")
    assert eligibility["limited_only"]
    small = frame.iloc[:200].copy()
    eligibility_small = _eligible_release_experts(small, "secondary_score_gap_regression")
    assert not eligibility_small["limited_only"]


def test_selection_uses_metric_then_sd_and_frozen_candidate_tie_order():
    rows = []
    for task_id, metric, direction in [
        ("primary_gap_direction_t10", "macro_f1", "maximize"),
        ("secondary_score_gap_regression", "mae", "minimize"),
        ("secondary_polarization_binary", "balanced_accuracy", "maximize"),
    ]:
        for candidate in SELECTION_CANDIDATES:
            value = 0.5 if direction == "maximize" else 15.0
            rows.append({"task_id": task_id, "candidate_id": candidate, "predictor_set_id": "P", "config_id": candidate + "__a", "params_json": "{}", "primary_metric_name": metric, "temporal_folds": 5, "mean_primary_metric": value, "sd_primary_metric": 0.1, "min_primary_metric": value, "max_primary_metric": value, "selection_eligible": True})
    aggregate = pd.DataFrame(rows)
    _, winners = select_phase5c_winners_v01(aggregate)
    assert set(winners["candidate_id"]) == {"M1_expanded_hgb"}


def test_small_competition_runs_m0_and_selection_candidates_without_future_rows():
    frame = _frame(4)
    # One compact fold and one compact config per candidate keeps the unit test fast.
    fold = TemporalFold("test_fold", 1970, 1999, 2000, 2004)
    tiny = ModelConfig("placeholder", "hist_gradient_boosting", "tiny", {"learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0, "max_iter": 5})
    overrides = {candidate: [tiny] for candidate in SELECTION_CANDIDATES}
    _, _, expanded = feature_lists_v01(_registry())
    metrics, predictions, _, _, counts = run_phase5c_competition_v01(
        frame, _registry(), _final_specs(), grid_overrides=overrides, folds=[fold],
        p3_base_selection_by_fold={"test_fold": expanded},
    )
    assert metrics["candidate_id"].nunique() == 5
    assert metrics["task_id"].nunique() == 3
    assert counts["m0_reference_fits"] == 3
    assert counts["selection_eligible_pooled_fits"] == 12
    assert predictions["release_year_us"].max() <= 2004
    assert metrics.loc[metrics["candidate_id"].eq("M0_v1_exact_reference"), "selection_eligible"].eq(False).all()


def test_aggregate_selection_and_paired_comparison_are_consistent():
    # Synthetic metrics/predictions are enough to test deterministic selection and paired delta semantics.
    metric_rows = []
    pred_rows = []
    for task_id in ["primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"]:
        primary = {"primary_gap_direction_t10": "macro_f1", "secondary_score_gap_regression": "mae", "secondary_polarization_binary": "balanced_accuracy"}[task_id]
        for candidate in ["M0_v1_exact_reference", *SELECTION_CANDIDATES]:
            configs = ["m0"] if candidate.startswith("M0") else [candidate + "__cfg"]
            for config in configs:
                for fold_i in range(1, 6):
                    value = 0.5
                    if task_id == "secondary_score_gap_regression": value = 15.0 - (0.2 if candidate == "M1_expanded_hgb" else 0.0)
                    elif candidate == "M1_expanded_hgb": value = 0.52
                    metric_rows.append({"task_id": task_id, "candidate_id": candidate, "predictor_set_id": "P", "config_id": config, "params_json": "{}", "fold_id": f"v2_fold_{fold_i}", "primary_metric_name": primary, "primary_metric_value": value, "selection_eligible": not candidate.startswith("M0")})
        # Pairable prediction rows for M0/M1 only.
        for i in range(30):
            fold_id = f"v2_fold_{(i % 5) + 1}"
            if task_id == "secondary_score_gap_regression":
                actual, m0_pred, v2_pred = float(i % 9), float(i % 9 + 2), float(i % 9 + 1)
            elif task_id == "primary_gap_direction_t10":
                labels = ["audience_higher", "similar_reception", "critic_higher"]
                actual = labels[i % 3]; m0_pred = labels[(i + 1) % 3]; v2_pred = actual
            else:
                actual = str(bool(i % 2)); m0_pred = str(bool((i + 1) % 2)); v2_pred = actual
            for cand, cfg, pred in [("M0_v1_exact_reference", "m0", m0_pred), ("M1_expanded_hgb", "M1_expanded_hgb__cfg", v2_pred)]:
                pred_rows.append({"film_id": f"f{i}", "fold_id": fold_id, "task_id": task_id, "candidate_id": cand, "config_id": cfg, "actual": actual, "predicted": pred})
    aggregate = aggregate_candidate_metrics_v01(pd.DataFrame(metric_rows))
    _, winners = select_phase5c_winners_v01(aggregate)
    assert set(winners["candidate_id"]) == {"M1_expanded_hgb"}
    selected = selected_prediction_subset_v01(pd.DataFrame(pred_rows), winners)
    comparison, fold = paired_development_comparison_v01(selected, winners, bootstrap_replicates=50)
    assert len(comparison) == 3
    assert (comparison["improvement_positive_delta"] > 0).all()
    assert len(fold) == 15


def test_phase5c_protocol_freezes_no_benchmark_access_and_480_base_v2_fits():
    protocol = phase5c_protocol_v01()
    assert not protocol["historical_benchmark_2019_2023_access_for_selection"]
    assert protocol["base_selection_eligible_pooled_fits_expected"] == 480
    assert protocol["candidate_tie_order"] == ["M1", "M3", "M2", "M4"]
    assert not protocol["reception_atlas_executed"]
