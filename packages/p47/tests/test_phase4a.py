from pathlib import Path

import pandas as pd
import pytest

from dmc_thesis.phase4a import (
    APPENDIX_FIGURE_KEYS,
    MAIN_FIGURE_KEYS,
    figure_selection_registry_v01,
    interpretation_guide_markdown_v01,
    limitations_registry_v01,
    locked_final_performance_table_v01,
    methods_analysis_audit_table_v01,
    phase4a_compliance_v01,
    population_temporal_design_table_v01,
    primary_class_performance_table_v01,
    probability_decision_closeout_table_v01,
    research_question_evidence_matrix_v01,
    results_registry_v01,
    stable_predictive_characteristics_table_v01,
    validate_phase4a_handoff_v01,
)


def test_phase4a_handoff_requires_closed_modeling_and_phase2c_authority():
    p3b = {"locked_primary_phase2c_results_remain_authoritative": True}
    p3c = {"locked_phase2c_results_remain_authoritative": True, "future_model_development_status": "closed", "estimator_model_refits_performed": 0}
    summary = {"official_phase2c_results_remain_authoritative": True, "modeling_development_status_after_phase3c": "closed"}
    validate_phase4a_handoff_v01(p3b, p3c, summary)
    p3c_bad = dict(p3c, future_model_development_status="open")
    with pytest.raises(ValueError, match="closed"):
        validate_phase4a_handoff_v01(p3b, p3c_bad, summary)


def test_population_temporal_design_is_frozen_and_sums_exactly():
    out = population_temporal_design_table_v01(corpus_rows=13180, validation_rows=2297, final_test_rows=1881)
    assert out.loc[out.component.eq("training"), "film_rows"].iloc[0] == 9002
    assert out.loc[out.component.eq("final_test"), "film_rows"].iloc[0] == 1881
    with pytest.raises(ValueError):
        population_temporal_design_table_v01(corpus_rows=13179, validation_rows=2297, final_test_rows=1881)


def test_locked_final_performance_requires_three_phase2c_rows_and_secondary_metrics():
    primary = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10", "secondary_polarization_binary", "secondary_score_gap_regression"],
        "model_id": ["hist_gradient_boosting"] * 3,
        "config_id": ["p", "z", "r"],
        "stage": ["phase2c_final_test"] * 3,
        "primary_metric_name": ["macro_f1", "balanced_accuracy", "mae"],
        "primary_metric_value": [0.42, 0.52, 19.27],
        "percentile_95_ci_lower": [0.39, 0.50, 18.5],
        "percentile_95_ci_upper": [0.44, 0.53, 20.0],
        "status": ["locked_primary_final_test"] * 3,
    })
    final = pd.DataFrame({
        "task_id": primary["task_id"],
        "model_id": primary["model_id"],
        "config_id": primary["config_id"],
        "macro_f1": [0.42, 0.478, None],
        "balanced_accuracy": [0.444, 0.52, None],
        "accuracy": [0.447, 0.684, None],
        "multiclass_log_loss": [1.066, None, None],
        "roc_auc": [None, 0.563, None],
        "average_precision": [None, 0.363, None],
        "log_loss": [None, 0.636, None],
        "brier_score": [None, 0.219, None],
        "mae": [None, None, 19.27],
        "rmse": [None, None, 25.12],
        "r2": [None, None, 0.106],
    })
    out = locked_final_performance_table_v01(primary, final)
    assert len(out) == 3
    assert set(out.reporting_status) == {"canonical_locked_final_result"}
    assert out.loc[out.task_id.eq("secondary_score_gap_regression"), "rmse"].iloc[0] == pytest.approx(25.12)
    assert out.loc[out.task_id.eq("secondary_polarization_binary"), "roc_auc"].iloc[0] == pytest.approx(0.563)
    assert out.loc[out.task_id.eq("primary_gap_direction_t10"), "multiclass_log_loss"].iloc[0] == pytest.approx(1.066)

def test_primary_class_table_requires_three_directional_classes():
    df = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10"] * 3,
        "class_label": ["critic_higher", "similar_reception", "audience_higher"],
        "precision": [0.4, 0.4, 0.5],
        "recall": [0.7, 0.3, 0.3],
        "f1": [0.5, 0.3, 0.4],
        "support": [639, 643, 599],
    })
    out = primary_class_performance_table_v01(df)
    assert len(out) == 3
    assert out.support.sum() == 1881


def test_stable_features_require_positive_importance_in_both_eras():
    df = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10"] * 4,
        "feature": ["mpa", "release", "unstable", "negative"],
        "validation_importance": [0.04, 0.02, 0.01, -0.01],
        "validation_rank": [1, 3, 6, 30],
        "final_test_importance": [0.03, 0.015, -0.002, 0.01],
        "final_test_rank": [1, 3, 35, 10],
        "test_minus_validation_importance": [-0.01, -0.005, -0.012, 0.02],
        "absolute_rank_change": [0, 0, 29, 20],
    })
    out = stable_predictive_characteristics_table_v01(df)
    assert list(out.feature) == ["mpa", "release"]


def _figure_registry(stems, prefix):
    return pd.DataFrame({
        "figure_number": list(range(1, len(stems) + 1)),
        "figure_stem": stems,
        "png_path": [f"reports/figures/{prefix}/{s}.png" for s in stems],
        "svg_path": [f"reports/figures/{prefix}/{s}.svg" for s in stems],
        "status": ["post_primary"] * len(stems),
        "primary_result_redefinition_allowed": [False] * len(stems),
    })


def test_figure_selection_accounts_for_all_17_once():
    p3b_stems = [s for s in MAIN_FIGURE_KEYS + APPENDIX_FIGURE_KEYS if s.startswith("phase3b_")]
    p3c_stems = [s for s in MAIN_FIGURE_KEYS + APPENDIX_FIGURE_KEYS if s.startswith("phase3c_")]
    out = figure_selection_registry_v01(_figure_registry(p3b_stems, "phase3b"), _figure_registry(p3c_stems, "phase3c"))
    assert len(out) == 17
    assert (out.reporting_role == "main_text").sum() == len(MAIN_FIGURE_KEYS)
    assert (out.reporting_role == "appendix").sum() == len(APPENDIX_FIGURE_KEYS)
    assert out.figure_stem.is_unique


def test_methods_audit_closes_modeling_and_phase4a_has_zero_fits():
    out = methods_analysis_audit_table_v01()
    assert len(out) == 12
    row = out.loc[out.stage.eq("Phase 4A")].iloc[0]
    assert row.estimator_fits == 0
    assert out.loc[out.stage.eq("Phase 3C"), "status"].iloc[0] == "closed"
    assert row.status == "reporting_freeze_closed"


def test_limitations_registry_contains_core_reporting_constraints():
    out = limitations_registry_v01()
    assert len(out) >= 10
    assert {"predictive_not_causal", "temporal_drift", "calibration_transport", "snapshot_semantics"}.issubset(set(out.category))
    assert out.limitation_id.is_unique


def test_rq_matrix_operationalizes_proposal_goal_without_claiming_causality():
    out = research_question_evidence_matrix_v01()
    assert len(out) == 5
    assert set(out.rq_id) == {"RQ1", "RQ2", "RQ3", "RQ4", "RQ5"}
    assert "causal" in out.loc[out.rq_id.eq("RQ4"), "supported_conclusion"].iloc[0].lower()
    rq1 = out.loc[out.rq_id.eq("RQ1"), "operational_research_question"].iloc[0].lower()
    assert "target-free film and release metadata" in rq1
    assert "pre-release" not in rq1


def test_interpretation_guide_is_explicitly_not_submission_ready_prose():
    text = interpretation_guide_markdown_v01().lower()
    assert "not submission-ready thesis prose" in text
    assert "predictive association" in text
    assert "do not say" in text or "avoid" in text


def test_phase4a_compliance_has_no_modeling_actions():
    out = phase4a_compliance_v01(source_hashes={"x": "a" * 64}, main_figures=8, appendix_figures=9)
    assert out["estimator_model_fits_performed"] == 0
    assert out["probability_transformations_fitted"] == 0
    assert out["threshold_searches_performed"] == 0
    assert out["total_phase3b_phase3c_figures_accounted_for"] == 17
    assert out["model_development_status"] == "closed"


def test_probability_threshold_statuses_distinguish_official_default_from_transport():
    cal = pd.DataFrame({
        "period": ["final_test_2019_2023"],
        "task_id": ["primary_gap_direction_t10"],
        "probability_state": ["uncalibrated_frozen"],
        "log_loss": [1.0],
        "brier_score": [0.6],
        "ece_10_bin": [0.1],
    })
    th = pd.DataFrame({
        "period": ["final_test_2019_2023", "final_test_2019_2023"],
        "threshold": [0.5, 0.31],
        "threshold_policy": ["locked_default_0.5", "validation_selected_transport"],
        "balanced_accuracy": [0.52, 0.542],
        "macro_f1": [0.478, 0.534],
        "recall_polarized": [0.089, 0.466],
        "specificity_nonpolarized": [0.951, 0.619],
        "official_phase2c_result_replaced": [False, False],
    })
    out = probability_decision_closeout_table_v01(cal, th)
    threshold_rows = out.loc[out.analysis.eq("polarization_threshold_transport")]
    statuses = dict(zip(threshold_rows.state_or_policy, threshold_rows.reporting_status))
    assert statuses["locked_default_0.5"] == "official_phase2c_locked_default"
    assert statuses["validation_selected_transport"] == "post_primary_validation_selected_transport"


def test_results_registry_adds_locked_secondary_metrics_and_clear_threshold_statuses():
    primary = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10", "secondary_polarization_binary", "secondary_score_gap_regression"],
        "model_id": ["hist_gradient_boosting"] * 3,
        "config_id": ["p", "z", "r"],
        "stage": ["phase2c_final_test"] * 3,
        "primary_metric_name": ["macro_f1", "balanced_accuracy", "mae"],
        "primary_metric_value": [0.42, 0.52, 19.27],
        "percentile_95_ci_lower": [0.39, 0.50, 18.5],
        "percentile_95_ci_upper": [0.44, 0.53, 20.0],
        "status": ["locked_primary_final_test"] * 3,
    })
    final = pd.DataFrame({
        "task_id": primary.task_id, "model_id": primary.model_id, "config_id": primary.config_id,
        "macro_f1": [0.42, 0.478, None], "balanced_accuracy": [0.444, 0.52, None],
        "accuracy": [0.447, 0.684, None], "multiclass_log_loss": [1.066, None, None],
        "roc_auc": [None, 0.563, None], "average_precision": [None, 0.363, None],
        "log_loss": [None, 0.636, None], "brier_score": [None, 0.219, None],
        "mae": [None, None, 19.27], "rmse": [None, None, 25.12], "r2": [None, None, 0.106],
    })
    locked = locked_final_performance_table_v01(primary, final)
    classes = pd.DataFrame({
        "task_id": ["primary_gap_direction_t10"] * 3,
        "class_label": ["critic_higher", "similar_reception", "audience_higher"],
        "recall": [0.7, 0.3, 0.3], "f1": [0.5, 0.3, 0.4],
    })
    thresholds = pd.DataFrame({
        "period": ["final_test_2019_2023"], "threshold_points": [10], "macro_f1": [0.42],
    })
    stable = pd.DataFrame({"feature": ["mpa"], "final_test_importance": [0.03]})
    cal = pd.DataFrame({
        "period": ["final_test_2019_2023"], "task_id": ["primary_gap_direction_t10"],
        "probability_state": ["uncalibrated_frozen"], "ece_10_bin": [0.1],
    })
    transport = pd.DataFrame({
        "period": ["final_test_2019_2023", "final_test_2019_2023"],
        "threshold_policy": ["locked_default_0.5", "validation_selected_transport"],
        "balanced_accuracy": [0.52, 0.542], "recall_polarized": [0.089, 0.466],
    })
    registry, _ = results_registry_v01(
        locked_final=locked, primary_classes=classes, threshold_robustness=thresholds,
        stable_features=stable, calibration_metrics=cal, threshold_transport=transport,
    )
    keys = set(registry.result_key)
    assert "secondary_score_gap_regression.rmse" in keys
    assert "secondary_score_gap_regression.r2" in keys
    assert "secondary_polarization_binary.roc_auc" in keys
    assert "secondary_polarization_binary.average_precision" in keys
    assert "primary_gap_direction_t10.multiclass_log_loss" in keys
    status_by_key = dict(zip(registry.result_key, registry.reporting_status))
    assert status_by_key["polarization.locked_default_0.5.balanced_accuracy"] == "official_phase2c_locked_default"
    assert status_by_key["polarization.validation_selected_transport.balanced_accuracy"] == "post_primary_validation_selected_transport"
