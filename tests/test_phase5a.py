import pandas as pd
import pytest

from dmc_thesis.phase5a import (
    candidate_model_registry_v01,
    design_freeze_payload_v01,
    diagnostic_analysis_registry_v01,
    interaction_registry_v01,
    period_role_registry_v01,
    phase5a_compliance_v01,
    predictor_set_registry_v01,
    reception_atlas_plan_v01,
    redundancy_policy_v01,
    task_registry_v01,
    temporal_fold_registry_v01,
    validate_phase5a_handoff_v01,
)


def _registry():
    rows = []
    for i in range(37):
        rows.append({"feature": f"core_{i}", "feature_family": "x", "modeling_status": "core_predictor", "leakage_risk": "low", "preprocessing_fit_scope": "training_fold_only"})
    for i in range(27):
        rows.append({"feature": f"secondary_{i}", "feature_family": "x", "modeling_status": "secondary_predictor", "leakage_risk": "low", "preprocessing_fit_scope": "training_fold_only"})
    return pd.DataFrame(rows)


def test_phase5a_handoff_requires_closed_v1_chain_and_expected_feature_counts():
    kwargs = {
        "phase4a_compliance": {"primary_phase2c_results_remain_authoritative": True, "model_development_status": "closed", "estimator_model_fits_performed": 0},
        "phase4a_summary": {"locked_phase2c_results_remain_authoritative": True},
        "phase1b_summary": {"core_predictor_features": 37, "secondary_predictor_features": 27},
        "phase1c_design": {"design_frozen": True, "preferred_temporal_split": {"test_start_year": 2019, "test_end_year": 2023}},
    }
    validate_phase5a_handoff_v01(**kwargs)
    bad = dict(kwargs)
    bad["phase4a_compliance"] = dict(kwargs["phase4a_compliance"], model_development_status="open")
    with pytest.raises(ValueError, match="closed"):
        validate_phase5a_handoff_v01(**bad)


def test_temporal_folds_are_expanding_ordered_and_stop_before_exposed_benchmark():
    df = temporal_fold_registry_v01()
    assert len(df) == 5
    assert list(df.evaluation_year_end) == [2004, 2008, 2011, 2014, 2018]
    assert (df.fit_year_start == 1970).all()
    assert (df.fit_year_end < df.evaluation_year_start).all()
    assert df.evaluation_year_end.max() == 2018
    assert not df.future_rows_allowed_in_fit.any()


def test_period_registry_never_labels_2019_2023_as_new_independent_test():
    df = period_role_registry_v01()
    row = df.loc[df.period_id.eq("previously_exposed_historical_benchmark")].iloc[0]
    assert row.year_start == 2019
    assert row.year_end == 2023
    assert not bool(row.eligible_for_v2_selection)
    assert not bool(row.eligible_for_final_claim_of_new_independent_test)


def test_task_metrics_preserve_original_three_task_hierarchy():
    df = task_registry_v01()
    assert set(df.task_id) == {"primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"}
    assert df.loc[df.task_id.eq("primary_gap_direction_t10"), "primary_metric"].iloc[0] == "macro_f1"
    assert df.loc[df.task_id.eq("secondary_score_gap_regression"), "primary_metric"].iloc[0] == "mae"
    assert df.loc[df.task_id.eq("secondary_polarization_binary"), "primary_metric"].iloc[0] == "balanced_accuracy"


def test_predictor_sets_freeze_37_core_27_secondary_and_no_target_screen():
    df = predictor_set_registry_v01(_registry())
    assert len(df) == 4
    assert df.loc[df.predictor_set_id.eq("P0_core37"), "base_feature_count"].iloc[0] == 37
    assert df.loc[df.predictor_set_id.eq("P1_expanded64"), "base_feature_count"].iloc[0] == 64
    assert not df.target_derived_selection_allowed.any()


def test_interactions_are_predeclared_as_complete_unscreened_families():
    df = interaction_registry_v01()
    assert len(df) == 7
    assert set(df.interaction_family) == {
        "mpa_x_genre", "release_pattern_x_genre", "release_pattern_x_language",
        "mpa_x_release_pattern", "runtime_x_genre", "release_year_x_release_pattern",
        "documentary_x_language",
    }
    assert df.included_as_complete_family.all()
    assert not df.outcome_screening_allowed.any()


def test_redundancy_policy_is_training_fold_only_and_high_threshold():
    df = redundancy_policy_v01()
    assert (df.fit_scope == "training_fold_only").all()
    assert all(value == pytest.approx(0.90) for value in df.absolute_pruning_threshold)


def test_candidate_registry_has_v1_reference_and_four_selection_eligible_hgb_candidates():
    df = candidate_model_registry_v01()
    assert "M0_v1_exact_reference" in set(df.candidate_id)
    eligible = df.loc[df.selection_eligible]
    assert set(eligible.candidate_id) == {"M1_expanded_hgb", "M2_interaction_hgb", "M3_redundancy_controlled_hgb", "M4_release_regime_experts_hgb"}
    assert set(eligible.model_family) == {"hist_gradient_boosting"}


def test_diagnostic_registry_contains_requested_textbook_derived_methods():
    df = diagnostic_analysis_registry_v01()
    assert len(df) == 8
    required = {"predictor_redundancy", "explicit_interaction_analysis", "feature_space_rarity_and_crossfit_error", "formal_subgroup_error_comparison", "robust_nonparametric_error_analysis", "covariate_adjusted_explanatory_models"}
    assert required.issubset(set(df.analysis))


def test_reception_atlas_has_three_ranking_families_for_five_entity_types_and_is_post_freeze_only():
    df = reception_atlas_plan_v01()
    assert len(df) == 15
    assert set(df.entity_type) == {"actor", "genre", "writer", "director", "production_company"}
    assert set(df.ranking_family) == {"divisiveness", "highest_joint_reception", "lowest_joint_reception"}
    assert not df.eligible_to_influence_v2_selection.any()
    assert (df.phase == "5E_R_after_v2_freeze").all()


def test_compliance_and_freeze_explicitly_prohibit_test_reuse_for_selection():
    hashes = {"x": "a" * 64}
    compliance = phase5a_compliance_v01(source_hashes=hashes)
    assert compliance["phase5a_estimator_model_fits_performed"] == 0
    assert compliance["v2_candidate_selection_rows_end_year"] == 2018
    assert not compliance["v2_candidate_selection_may_access_2019_2023"]
    assert not compliance["historical_2019_2023_benchmark_is_independent_test"]
    assert compliance["prospective_confirmation_required_for_new_independent_v2_test_claim"]
    freeze = design_freeze_payload_v01(source_hashes=hashes)
    assert freeze["design_frozen"]
    assert not freeze["historical_benchmark_policy"]["access_before_phase5c_model_freeze"]
    assert not freeze["reception_atlas_policy"]["may_influence_predictors_hyperparameters_models_or_selection"]
