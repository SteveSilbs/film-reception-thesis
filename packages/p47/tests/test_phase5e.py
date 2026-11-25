import pandas as pd

from dmc_thesis.phase5e import (
    HISTORICAL_BENCHMARK_LABEL,
    diagnostic_findings_registry_v01,
    frozen_specification_table_v01,
    limitations_registry_v01,
    merge_limitations_registries_v01,
    methods_analysis_audit_v01,
    model_v2_final_performance_table_v01,
    research_question_evidence_matrix_v01,
    results_registry_v01,
    statistical_results_interpretation_guide_v01,
    validate_phase5e_handoff_v01,
)


def _paired_tables():
    tasks = ["primary_gap_direction_t10", "secondary_polarization_binary", "secondary_score_gap_regression"]
    metrics = ["macro_f1", "balanced_accuracy", "mae"]
    c = pd.DataFrame({
        "task_id": tasks, "primary_metric_name": metrics,
        "m0_primary_metric": [0.44, 0.51, 15.4], "v2_primary_metric": [0.45, 0.52, 15.1],
        "improvement_positive_delta": [0.01, 0.01, 0.3],
        "improvement_ci95_low": [-0.01, -0.01, 0.05], "improvement_ci95_high": [0.03, 0.03, 0.55],
    })
    d = pd.DataFrame({
        "task_id": tasks, "primary_metric_name": metrics,
        "v1_primary_metric": [0.42, 0.52, 19.27], "v2_primary_metric": [0.43, 0.518, 19.06],
        "improvement_positive_delta": [0.01, -0.002, 0.21],
        "improvement_ci95_low": [-0.01, -0.02, -0.01], "improvement_ci95_high": [0.03, 0.01, 0.44],
    })
    return c, d


def test_phase5e_handoff_requires_post_freeze_atlas_and_no_retuning():
    validate_phase5e_handoff_v01(
        {"historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL, "retuning_after_historical_benchmark_allowed": False, "phase5c_frozen_specifications_changed": False, "prospective_future_data_required_for_new_independent_v2_test": True},
        {"hyperparameter_search_performed": False, "candidate_reselection_performed": False, "phase5c_frozen_v2_specifications_modified": False},
        {"reception_atlas_executed_after_model_v2_freeze": True, "reception_atlas_influenced_model_v2_selection": False},
        {"production_company_substituted_with_distributor": False},
    )


def test_final_performance_preserves_three_tasks_and_labels_historical_benchmark():
    c, d = _paired_tables()
    out = model_v2_final_performance_table_v01(c, d)
    assert len(out) == 3
    assert set(out.historical_benchmark_status) == {HISTORICAL_BENCHMARK_LABEL}
    assert not out.new_independent_test_claim_allowed.any()
    pol = out.loc[out.task_id.eq("secondary_polarization_binary")].iloc[0]
    assert not bool(pol.development_direction_preserved_on_historical_benchmark)


def test_frozen_specification_table_is_three_task_no_retuning_registry():
    payload = {"selected_specifications": {
        "primary_gap_direction_t10": {"candidate_id": "M2_interaction_hgb", "predictor_set_id": "P2", "model_id": "hist_gradient_boosting", "config_id": "x", "params": {"learning_rate": .05, "max_leaf_nodes": 31, "l2_regularization": 0, "max_iter": 150, "early_stopping": False}},
        "secondary_polarization_binary": {"candidate_id": "M3_redundancy_controlled_hgb", "predictor_set_id": "P3", "model_id": "hist_gradient_boosting", "config_id": "y", "params": {"learning_rate": .1, "max_leaf_nodes": 31, "l2_regularization": 0, "max_iter": 150, "early_stopping": False}},
        "secondary_score_gap_regression": {"candidate_id": "M1_expanded_hgb", "predictor_set_id": "P1", "model_id": "hist_gradient_boosting", "config_id": "z", "params": {"learning_rate": .05, "max_leaf_nodes": 31, "l2_regularization": 0, "max_iter": 150, "early_stopping": False}},
    }}
    out = frozen_specification_table_v01(payload)
    assert len(out) == 3
    assert not out.post_benchmark_retuning_allowed.any()


def test_methods_audit_closes_selection_after_phase5d_and_has_zero_phase5e_fits():
    out = methods_analysis_audit_v01()
    assert out.loc[out.stage.eq("Phase 5E"), "estimator_fits"].iloc[0] == 0
    assert out.loc[out.stage.eq("Phase 5E-R"), "selection_eligible_fits"].iloc[0] == 0


def test_limitations_cover_model_v2_and_atlas_specific_constraints():
    out = limitations_registry_v01()
    cats = set(out.category)
    assert {"historical_benchmark_exposure", "polarization_ceiling", "production_company_enrichment", "ranking_uncertainty", "principal_cast_scope"}.issubset(cats)


def test_rq_matrix_includes_reception_atlas_and_v2_supersession_question():
    out = research_question_evidence_matrix_v01()
    assert set(out.rq_id) == {"RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"}
    assert "Atlas" in out.loc[out.rq_id.eq("RQ5"), "primary_evidence"].iloc[0]


def test_results_registry_includes_model_and_three_atlas_families():
    c, d = _paired_tables()
    perf = model_v2_final_performance_table_v01(c, d)
    specs = pd.DataFrame({"task_id": perf.task_id, "candidate_id": ["M2", "M3", "M1"]})
    rankings = pd.DataFrame({
        "entity_type": ["actor", "actor", "actor"], "entity_name": ["A", "B", "C"],
        "divisiveness_rank": [1,2,3], "highest_joint_rank": [2,1,3], "lowest_joint_rank": [3,2,1],
        "adjusted_mean_absolute_gap": [20,18,16], "adjusted_joint_min_score": [80,85,75], "adjusted_joint_mean_score": [82,86,70],
    })
    registry, payload = results_registry_v01(perf, specs, rankings)
    assert {"model_v2_performance", "atlas_divisiveness", "atlas_highest_joint_reception", "atlas_lowest_joint_reception"}.issubset(set(registry.result_family))
    assert payload["historical_benchmark_status"] == HISTORICAL_BENCHMARK_LABEL


def test_interpretation_guide_is_not_submission_ready_and_guards_causality():
    text = statistical_results_interpretation_guide_v01().lower()
    assert "not submission-ready thesis prose" in text
    assert "previously exposed post-primary historical benchmark" in text
    assert "production company" in text
    assert "causal" in text


def test_diagnostic_registry_uses_phase5b_summary_fields_and_phase5d_transport():
    _, d = _paired_tables()
    s = {"predictor_association_pairs": 2016, "largest_mean_temporal_interaction_mae_improvement": 0.07, "rarity_regression_error_spearman_rho": -0.06, "parametric_core37_r2": .11, "parametric_high_cooks_d_rows": 489, "mixed_effects_support_status": "eligible"}
    out = diagnostic_findings_registry_v01(s, d)
    assert len(out) == 9
    assert out.loc[out.finding.eq("predictor_redundancy_audited"), "value"].iloc[0] == 2016


def test_limitations_merge_preserves_phase4a_reporting_columns_and_phase5e_fields():
    old = pd.DataFrame([{
        "limitation_id": "L01", "category": "old_scope", "limitation": "Old limitation",
        "reporting_implication": "Keep old wording", "primary_evidence_source": "old.csv", "severity": "material",
    }])
    new = limitations_registry_v01()
    out = merge_limitations_registries_v01(old, new)
    required = {"limitation_id", "category", "limitation", "reporting_implication", "primary_evidence_source", "severity", "source_phase"}
    assert required.issubset(out.columns)
    old_row = out.loc[out.category.eq("old_scope")].iloc[0]
    assert old_row.reporting_implication == "Keep old wording"
    assert old_row.source_phase == "Phase4A"
    assert out.loc[out.source_phase.eq("Phase5E"), "reporting_implication"].notna().all()
