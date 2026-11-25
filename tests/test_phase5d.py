from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase2a import TASK_SPECS, _evaluate_predictions
from dmc_thesis.phase5b import feature_lists_v01, feature_type_map_v01
from dmc_thesis.phase5d import (
    HISTORICAL_BENCHMARK_LABEL,
    PHASE5D_EXPECTED_BENCHMARK_ROWS,
    build_phase5d_development_benchmark_frames_v01,
    canonical_phase2c_v1_predictions_v01,
    frozen_v2_configs_v01,
    full_development_p3_base_selection_v01,
    paired_historical_comparison_v01,
    phase5d_protocol_v01,
    run_frozen_v2_historical_benchmark_v01,
    validate_canonical_v1_reference_v01,
    validate_phase5d_handoff_v01,
)

ROOT = Path(__file__).resolve().parents[1]


def _registry() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / "phase1b" / "phase1b_v01_predictor_eligibility_registry.csv")


def _frozen_v2(candidate_by_task: dict[str, str] | None = None, max_iter: int = 5) -> dict:
    candidates = candidate_by_task or {task: "M1_expanded_hgb" for task in TASK_SPECS}
    specs = {}
    for task_id, candidate in candidates.items():
        predictor = {
            "M1_expanded_hgb": "P1_expanded64",
            "M2_interaction_hgb": "P2_expanded64_interactions",
            "M3_redundancy_controlled_hgb": "P3_redundancy_controlled",
            "M4_release_regime_experts_hgb": "P1_expanded64",
        }[candidate]
        specs[task_id] = {
            "candidate_id": candidate,
            "predictor_set_id": predictor,
            "model_id": "hist_gradient_boosting",
            "config_id": f"{candidate}__tiny",
            "params": {
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "l2_regularization": 0.0,
                "max_iter": max_iter,
            },
            "historical_2019_2023_benchmark_viewed": False,
        }
    return {
        "status": "model_v2_task_specific_specifications_frozen_before_historical_benchmark",
        "historical_benchmark_viewed_for_phase5c_selection": False,
        "retuning_after_phase5d_historical_benchmark_allowed": False,
        "selected_specifications": specs,
    }


def _feature_frame(years: np.ndarray, prefix: str = "p5d") -> pd.DataFrame:
    registry = _registry()
    _, _, features = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    n = len(years)
    rng = np.random.default_rng(77)
    frame = pd.DataFrame({
        "film_id": [f"{prefix}_{i:05d}" for i in range(n)],
        "imdb_id": [f"tt8{i:06d}" for i in range(n)],
        "release_year_us": years.astype(int),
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
            frame[feature] = np.resize(np.array(["English", "French", "Spanish"], dtype=object), n)
        elif feature == "distributor":
            frame[feature] = np.resize(np.array(["Studio A", "Studio B", "Studio C"], dtype=object), n)
        elif typ == "categorical":
            frame[feature] = np.resize(np.array(["a", "b", "c"], dtype=object), n)
        elif typ == "binary":
            frame[feature] = rng.integers(0, 2, size=n)
        else:
            frame[feature] = rng.normal(2.0, 1.0, size=n)
    frame["runtime_minutes"] = rng.normal(105, 12, size=n)
    if "runtime_minutes_squared" in frame:
        frame["runtime_minutes_squared"] = frame["runtime_minutes"] ** 2
    genre_cols = [c for c in features if c.startswith("genre_") and c != "genre_count"]
    frame["genre_count"] = frame[genre_cols].sum(axis=1)
    return frame


def _outcomes(features: pd.DataFrame) -> pd.DataFrame:
    n = len(features)
    rng = np.random.default_rng(78)
    labels = np.resize(np.array(["critic_higher", "similar_reception", "audience_higher"], dtype=object), n)
    score_gap = 0.1 * (pd.to_numeric(features["runtime_minutes"]) - 105) + rng.normal(0, 6, n)
    critic = np.clip(65 - score_gap / 2, 0, 100)
    audience = np.clip(critic + score_gap, 0, 100)
    return pd.DataFrame({
        "film_id": features["film_id"].astype(str),
        "critic_score": critic,
        "audience_score": audience,
        "score_gap": score_gap,
        "gap_direction_class": labels,
        "is_polarized": np.arange(n) % 2 == 0,
    })


def test_phase5d_handoff_requires_frozen_v2_and_no_retuning():
    base_summary = {
        "historical_benchmark_2019_2023_rows_materialized": 0,
        "historical_benchmark_2019_2023_used_for_selection": False,
        "model_v2_candidate_selection_performed": True,
        "v2_specification_frozen": True,
        "retuning_after_phase5d_historical_benchmark_allowed": False,
    }
    base_compliance = {
        "v2_specification_frozen_before_phase5d": True,
        "candidate_selection_uses_only_1970_2018": True,
        "reception_atlas_executed": False,
    }
    p2c_summary = {"primary_test_consumed": True, "final_test_rows_used": 1881, "development_rows_used_for_refit": 11299}
    p2c_compliance = {"primary_test_consumed": True}
    validate_phase5d_handoff_v01(
        phase5c_summary=base_summary,
        phase5c_compliance=base_compliance,
        frozen_v2=_frozen_v2(),
        phase2c_summary=p2c_summary,
        phase2c_compliance=p2c_compliance,
    )
    contaminated = dict(base_summary)
    contaminated["retuning_after_phase5d_historical_benchmark_allowed"] = True
    with pytest.raises(ValueError, match="retuning"):
        validate_phase5d_handoff_v01(
            phase5c_summary=contaminated,
            phase5c_compliance=base_compliance,
            frozen_v2=_frozen_v2(),
            phase2c_summary=p2c_summary,
            phase2c_compliance=p2c_compliance,
        )


def test_frozen_v2_configs_reconstruct_exact_task_specific_candidates():
    frozen = _frozen_v2({
        "primary_gap_direction_t10": "M2_interaction_hgb",
        "secondary_score_gap_regression": "M1_expanded_hgb",
        "secondary_polarization_binary": "M3_redundancy_controlled_hgb",
    })
    configs = frozen_v2_configs_v01(frozen)
    assert configs["primary_gap_direction_t10"].candidate_id == "M2_interaction_hgb"
    assert configs["secondary_score_gap_regression"].candidate_id == "M1_expanded_hgb"
    assert configs["secondary_polarization_binary"].candidate_id == "M3_redundancy_controlled_hgb"
    assert all(c.config.model_id == "hist_gradient_boosting" for c in configs.values())


def test_full_development_p3_selection_requires_64_rows():
    registry = _registry()
    _, _, expanded = feature_lists_v01(registry)
    selection = pd.DataFrame({"feature": expanded, "selected": [True] * len(expanded)})
    retained = full_development_p3_base_selection_v01(selection)
    assert retained == expanded
    with pytest.raises(ValueError, match="64"):
        full_development_p3_base_selection_v01(selection.iloc[:-1])


def test_phase5d_frame_builder_preserves_frozen_split_counts_and_chronology():
    train_years = np.resize(np.arange(1970, 2015), 9002)
    val_years = np.resize(np.arange(2015, 2019), 2297)
    test_years = np.resize(np.arange(2019, 2024), 1881)
    years = np.concatenate([train_years, val_years, test_years])
    features = _feature_frame(years, prefix="full")
    assignments = pd.DataFrame({
        "film_id": features["film_id"],
        "split": ["train"] * 9002 + ["validation"] * 2297 + ["test"] * 1881,
        "release_year_us": years,
    })
    outcomes = _outcomes(features)
    development, benchmark = build_phase5d_development_benchmark_frames_v01(features, assignments, outcomes, _registry())
    assert len(development) == 11299
    assert len(benchmark) == PHASE5D_EXPECTED_BENCHMARK_ROWS
    assert development["release_year_us"].max() == 2018
    assert set(benchmark["release_year_us"]) == {2019, 2020, 2021, 2022, 2023}


def test_small_frozen_v2_benchmark_runs_three_pooled_fits_without_v1_refit():
    dev = _feature_frame(np.resize(np.arange(1970, 2019), 160), prefix="dev")
    bench = _feature_frame(np.resize(np.arange(2019, 2024), 60), prefix="bench")
    dev = dev.merge(_outcomes(dev), on="film_id", validate="one_to_one")
    bench = bench.merge(_outcomes(bench), on="film_id", validate="one_to_one")
    scores, classes, predictions, warnings, support, retained, counts = run_frozen_v2_historical_benchmark_v01(
        dev, bench, _registry(), _frozen_v2(max_iter=3)
    )
    assert len(scores) == 3
    assert scores["evaluation_rows"].eq(len(bench)).all()
    assert predictions["film_id"].nunique() == len(bench)
    assert counts["v2_pooled_fits"] == 3
    assert counts["v1_refits"] == 0
    assert counts["v2_m4_expert_fits"] == 0
    assert support.empty
    assert len(retained) == 3
    assert scores["benchmark_status"].eq(HISTORICAL_BENCHMARK_LABEL).all()


def _canonical_phase2c_prediction_table(n: int = 1881) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = [f"b_{i:04d}" for i in range(n)]
    years = np.resize(np.arange(2019, 2024), n)
    gap_labels = np.resize(np.array(["critic_higher", "similar_reception", "audience_higher"], dtype=object), n)
    pol = np.arange(n) % 2 == 0
    gap = (np.arange(n) % 21 - 10).astype(float)
    rows = []
    for task_id in TASK_SPECS:
        for i in range(n):
            rec = {
                "film_id": ids[i], "imdb_id": f"tt7{i:06d}", "release_year_us": int(years[i]),
                "task_id": task_id, "model_id": "hist_gradient_boosting", "config_id": f"v1_{task_id}",
                "actual_gap_direction": "", "predicted_gap_direction": "", "actual_score_gap": np.nan,
                "predicted_score_gap": np.nan, "actual_is_polarized": "", "predicted_is_polarized": "",
                "prob_critic_higher": np.nan, "prob_similar_reception": np.nan, "prob_audience_higher": np.nan,
                "prob_polarized": np.nan,
            }
            if task_id == "primary_gap_direction_t10":
                rec["actual_gap_direction"] = gap_labels[i]
                rec["predicted_gap_direction"] = gap_labels[i]
                rec["prob_critic_higher"] = 0.05 if gap_labels[i] != "critic_higher" else 0.90
                rec["prob_similar_reception"] = 0.05 if gap_labels[i] != "similar_reception" else 0.90
                rec["prob_audience_higher"] = 0.05 if gap_labels[i] != "audience_higher" else 0.90
            elif task_id == "secondary_polarization_binary":
                rec["actual_is_polarized"] = str(bool(pol[i])).lower()
                rec["predicted_is_polarized"] = str(bool(pol[i])).lower()
                rec["prob_polarized"] = 0.9 if pol[i] else 0.1
            else:
                rec["actual_score_gap"] = gap[i]
                rec["predicted_score_gap"] = gap[i]
            rows.append(rec)
    phase2c = pd.DataFrame(rows)
    normalized = canonical_phase2c_v1_predictions_v01(phase2c)
    score_rows = []
    for task_id in TASK_SPECS:
        work = normalized.loc[normalized["task_id"].eq(task_id)]
        if task_id == "secondary_score_gap_regression":
            metric = float(np.mean(np.abs(pd.to_numeric(work["predicted"]) - pd.to_numeric(work["actual"]))))
        elif task_id == "primary_gap_direction_t10":
            metric = 1.0
        else:
            metric = 1.0
        score_rows.append({"task_id": task_id, "primary_metric_value": metric})
    benchmark = pd.DataFrame({
        "film_id": ids,
        "gap_direction_class": gap_labels,
        "score_gap": gap,
        "is_polarized": pol,
    })
    return phase2c, pd.DataFrame(score_rows), benchmark


def test_canonical_phase2c_reference_replays_official_metrics_and_actuals():
    raw, scores, benchmark = _canonical_phase2c_prediction_table()
    normalized = canonical_phase2c_v1_predictions_v01(raw)
    audit = validate_canonical_v1_reference_v01(normalized, scores, benchmark)
    assert len(audit) == 3
    assert audit["absolute_difference"].eq(0).all()
    assert audit["v1_refit_performed_in_phase5d"].eq(False).all()


def test_paired_historical_comparison_positive_means_v2_better_for_all_tasks():
    raw, _, _ = _canonical_phase2c_prediction_table()
    v1 = canonical_phase2c_v1_predictions_v01(raw)
    # Degrade V1 synthetically, then use the perfect canonical rows as V2 so every task improves.
    degraded = v1.copy()
    for task_id in TASK_SPECS:
        mask = degraded["task_id"].eq(task_id)
        idx = degraded.index[mask][::4]
        if task_id == "secondary_score_gap_regression":
            degraded.loc[idx, "predicted"] = pd.to_numeric(degraded.loc[idx, "actual"]) + 5.0
            degraded.loc[mask, "signed_error"] = pd.to_numeric(degraded.loc[mask, "predicted"]) - pd.to_numeric(degraded.loc[mask, "actual"])
            degraded.loc[mask, "absolute_error"] = degraded.loc[mask, "signed_error"].abs()
        elif task_id == "primary_gap_direction_t10":
            mapping = {"critic_higher": "audience_higher", "audience_higher": "similar_reception", "similar_reception": "critic_higher"}
            degraded.loc[idx, "predicted"] = degraded.loc[idx, "actual"].map(mapping)
            degraded.loc[mask, "correct"] = degraded.loc[mask, "actual"].astype(str).eq(degraded.loc[mask, "predicted"].astype(str))
        else:
            degraded.loc[idx, "predicted"] = degraded.loc[idx, "actual"].astype(str).map({"True": "False", "False": "True"})
            degraded.loc[mask, "correct"] = degraded.loc[mask, "actual"].astype(str).eq(degraded.loc[mask, "predicted"].astype(str))
    v2 = v1.copy()
    v2["candidate_id"] = "M1_expanded_hgb"
    v2["config_id"] = "M1_expanded_hgb__tiny"
    overall, annual, changes = paired_historical_comparison_v01(degraded, v2, _frozen_v2(), bootstrap_replicates=30)
    assert len(overall) == 3
    assert (overall["improvement_positive_delta"] > 0).all()
    assert len(annual) == 15
    assert len(changes) == 3


def test_phase5d_protocol_forbids_selection_retuning_and_independent_test_claim():
    protocol = phase5d_protocol_v01()
    assert protocol["v1_refits_in_phase5d"] == 0
    assert not protocol["hyperparameter_search_performed"]
    assert not protocol["candidate_selection_performed"]
    assert not protocol["post_benchmark_retuning_allowed"]
    assert not protocol["benchmark_result_may_reopen_phase5c_selection"]
    assert not protocol["reception_atlas_executed"]
    assert not protocol["new_independent_test_claim_allowed_from_2019_2023"]
    assert protocol["new_independent_test_claim_requires_prospective_data"]


def test_phase5d_runner_handles_actual_phase5c_winner_architecture_pattern():
    dev = _feature_frame(np.resize(np.arange(1970, 2019), 180), prefix="mixdev")
    bench = _feature_frame(np.resize(np.arange(2019, 2024), 75), prefix="mixbench")
    dev = dev.merge(_outcomes(dev), on="film_id", validate="one_to_one")
    bench = bench.merge(_outcomes(bench), on="film_id", validate="one_to_one")
    frozen = _frozen_v2({
        "primary_gap_direction_t10": "M2_interaction_hgb",
        "secondary_score_gap_regression": "M1_expanded_hgb",
        "secondary_polarization_binary": "M3_redundancy_controlled_hgb",
    }, max_iter=3)
    _, _, _, _, _, realized, counts = run_frozen_v2_historical_benchmark_v01(
        dev, bench, _registry(), frozen,
        p3_base_retained=feature_lists_v01(_registry())[2],
    )
    assert counts["v2_pooled_fits"] == 3
    selected = realized.set_index("task_id")["candidate_id"].to_dict()
    assert selected == {
        "primary_gap_direction_t10": "M2_interaction_hgb",
        "secondary_polarization_binary": "M3_redundancy_controlled_hgb",
        "secondary_score_gap_regression": "M1_expanded_hgb",
    }
