from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

PHASE5A_V01_VERSION = "diagnostic_driven_model_v2_experimental_design_freeze_v0.1"
PHASE5A_EXPECTED_CORPUS_ROWS = 13_180
PHASE5A_EXPECTED_DEVELOPMENT_ROWS = 11_299
PHASE5A_EXPECTED_EXPOSED_BENCHMARK_ROWS = 1_881
PHASE5A_CORE_FEATURES = 37
PHASE5A_SECONDARY_FEATURES = 27
PHASE5A_EXPANDED_FEATURES = PHASE5A_CORE_FEATURES + PHASE5A_SECONDARY_FEATURES

ALLOWED_PREDICTOR_STATUSES = {"core_predictor", "secondary_predictor"}


@dataclass(frozen=True)
class TemporalFold:
    fold_id: str
    fit_start_year: int
    fit_end_year: int
    evaluation_start_year: int
    evaluation_end_year: int


V2_TEMPORAL_FOLDS = (
    TemporalFold("v2_fold_1", 1970, 1999, 2000, 2004),
    TemporalFold("v2_fold_2", 1970, 2004, 2005, 2008),
    TemporalFold("v2_fold_3", 1970, 2008, 2009, 2011),
    TemporalFold("v2_fold_4", 1970, 2011, 2012, 2014),
    TemporalFold("v2_fold_5", 1970, 2014, 2015, 2018),
)

INTERACTION_FAMILIES = (
    ("I01", "mpa_x_genre", "mpa_rating_group", "all_core_genre_indicators", "categorical_by_binary"),
    ("I02", "release_pattern_x_genre", "tmdb_release_pattern", "all_core_genre_indicators", "categorical_by_binary"),
    ("I03", "release_pattern_x_language", "tmdb_release_pattern", "language_base", "categorical_by_categorical"),
    ("I04", "mpa_x_release_pattern", "mpa_rating_group", "tmdb_release_pattern", "categorical_by_categorical"),
    ("I05", "runtime_x_genre", "runtime_minutes", "all_core_genre_indicators", "numeric_by_binary"),
    ("I06", "release_year_x_release_pattern", "release_year_us", "tmdb_release_pattern", "numeric_by_categorical"),
    ("I07", "documentary_x_language", "genre_documentary", "language_base", "binary_by_categorical"),
)


def validate_phase5a_handoff_v01(
    *,
    phase4a_compliance: dict,
    phase4a_summary: dict,
    phase1b_summary: dict,
    phase1c_design: dict,
) -> None:
    """Validate that Model V2 starts only after the original evidentiary chain is frozen."""
    if not bool(phase4a_compliance.get("primary_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 5A requires Phase 2C primary/final-test results to remain authoritative")
    if phase4a_compliance.get("model_development_status") != "closed":
        raise ValueError("Phase 5A requires the original Phase 0-4A model-development chain to be closed")
    if int(phase4a_compliance.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 5A expected Phase 4A estimator fits to equal zero")
    if not bool(phase4a_summary.get("locked_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 5A requires the Phase 4A summary to preserve Phase 2C authority")
    if int(phase1b_summary.get("core_predictor_features", -1)) != PHASE5A_CORE_FEATURES:
        raise ValueError("Phase 5A expected 37 Phase 1B core predictors")
    if int(phase1b_summary.get("secondary_predictor_features", -1)) != PHASE5A_SECONDARY_FEATURES:
        raise ValueError("Phase 5A expected 27 Phase 1B secondary predictors")
    if not bool(phase1c_design.get("design_frozen")):
        raise ValueError("Phase 5A requires the original Phase 1C design freeze")
    split = phase1c_design.get("preferred_temporal_split", {})
    if (split.get("test_start_year"), split.get("test_end_year")) != (2019, 2023):
        raise ValueError("Phase 5A expected the already-consumed historical test period to be 2019-2023")


def validate_predictor_registry_v01(registry: pd.DataFrame) -> None:
    required = {"feature", "feature_family", "modeling_status", "leakage_risk", "preprocessing_fit_scope"}
    missing = required - set(registry.columns)
    if missing:
        raise ValueError(f"Phase 1B predictor registry missing columns: {sorted(missing)}")
    if registry["feature"].duplicated().any():
        raise ValueError("Phase 1B predictor registry contains duplicate feature names")
    counts = registry["modeling_status"].value_counts().to_dict()
    if int(counts.get("core_predictor", 0)) != PHASE5A_CORE_FEATURES:
        raise ValueError("Phase 5A expected exactly 37 core predictors")
    if int(counts.get("secondary_predictor", 0)) != PHASE5A_SECONDARY_FEATURES:
        raise ValueError("Phase 5A expected exactly 27 secondary predictors")


def temporal_fold_registry_v01() -> pd.DataFrame:
    rows = []
    previous_eval_end = None
    for fold in V2_TEMPORAL_FOLDS:
        if fold.fit_start_year != 1970:
            raise ValueError("All Phase 5 V2 folds must use expanding windows starting in 1970")
        if fold.fit_end_year >= fold.evaluation_start_year:
            raise ValueError("V2 temporal folds must fit strictly before their evaluation block")
        if previous_eval_end is not None and fold.evaluation_start_year != previous_eval_end + 1:
            raise ValueError("V2 temporal evaluation blocks must be contiguous")
        previous_eval_end = fold.evaluation_end_year
        rows.append({
            "fold_id": fold.fold_id,
            "fit_year_start": fold.fit_start_year,
            "fit_year_end": fold.fit_end_year,
            "evaluation_year_start": fold.evaluation_start_year,
            "evaluation_year_end": fold.evaluation_end_year,
            "selection_eligible": True,
            "random_kfold_allowed": False,
            "future_rows_allowed_in_fit": False,
        })
    if rows[-1]["evaluation_year_end"] != 2018:
        raise ValueError("V2 candidate selection must stop at 2018")
    return pd.DataFrame(rows)


def period_role_registry_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "period_id": "v2_development_population",
            "year_start": 1970,
            "year_end": 2018,
            "expected_rows_from_existing_frozen_population": PHASE5A_EXPECTED_DEVELOPMENT_ROWS,
            "role": "candidate_development_selection_and_internal_temporal_evaluation",
            "eligible_for_v2_selection": True,
            "eligible_for_final_claim_of_new_independent_test": False,
        },
        {
            "period_id": "previously_exposed_historical_benchmark",
            "year_start": 2019,
            "year_end": 2023,
            "expected_rows_from_existing_frozen_population": PHASE5A_EXPECTED_EXPOSED_BENCHMARK_ROWS,
            "role": "phase5d_only_paired_historical_comparison_after_v2_freeze",
            "eligible_for_v2_selection": False,
            "eligible_for_final_claim_of_new_independent_test": False,
        },
        {
            "period_id": "future_prospective_confirmation",
            "year_start": pd.NA,
            "year_end": pd.NA,
            "expected_rows_from_existing_frozen_population": 0,
            "role": "genuinely_new_post_design_data_required_for_confirmatory_v2_test",
            "eligible_for_v2_selection": False,
            "eligible_for_final_claim_of_new_independent_test": True,
        },
    ])


def task_registry_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "task_id": "primary_gap_direction_t10",
            "outcome": "three_class_audience_minus_critic_gap_at_plus_minus_10_points",
            "primary_metric": "macro_f1",
            "selection_direction": "maximize",
            "secondary_metrics": "balanced_accuracy|accuracy|multiclass_log_loss|per_class_precision_recall_f1",
            "primary_status": "v2_primary",
        },
        {
            "task_id": "secondary_score_gap_regression",
            "outcome": "continuous_audience_minus_critic_score_gap",
            "primary_metric": "mae",
            "selection_direction": "minimize",
            "secondary_metrics": "rmse|r2|median_absolute_error|trimmed_error_summaries",
            "primary_status": "v2_secondary",
        },
        {
            "task_id": "secondary_polarization_binary",
            "outcome": "opposite_sides_of_60_point_positive_threshold",
            "primary_metric": "balanced_accuracy",
            "selection_direction": "maximize",
            "secondary_metrics": "macro_f1|roc_auc|average_precision|log_loss|brier_score",
            "primary_status": "v2_secondary",
        },
    ])


def predictor_set_registry_v01(registry: pd.DataFrame) -> pd.DataFrame:
    validate_predictor_registry_v01(registry)
    core = registry.loc[registry["modeling_status"].eq("core_predictor"), "feature"].astype(str).tolist()
    secondary = registry.loc[registry["modeling_status"].eq("secondary_predictor"), "feature"].astype(str).tolist()
    if len(core) != PHASE5A_CORE_FEATURES or len(secondary) != PHASE5A_SECONDARY_FEATURES:
        raise ValueError("Unexpected Phase 1B predictor counts")
    return pd.DataFrame([
        {
            "predictor_set_id": "P0_core37",
            "base_feature_count": len(core),
            "interaction_family_count": 0,
            "feature_source": "phase1b_core_predictors",
            "feature_names": "|".join(core),
            "selection_rule": "exact_frozen_phase1b_core_set",
            "target_derived_selection_allowed": False,
            "training_fold_only_fitted_preprocessing": True,
        },
        {
            "predictor_set_id": "P1_expanded64",
            "base_feature_count": len(core) + len(secondary),
            "interaction_family_count": 0,
            "feature_source": "phase1b_core_plus_secondary_predictors",
            "feature_names": "|".join(core + secondary),
            "selection_rule": "all_phase1b_core_and_secondary_predictors_no_outcome_screen",
            "target_derived_selection_allowed": False,
            "training_fold_only_fitted_preprocessing": True,
        },
        {
            "predictor_set_id": "P2_expanded64_interactions",
            "base_feature_count": len(core) + len(secondary),
            "interaction_family_count": len(INTERACTION_FAMILIES),
            "feature_source": "P1_plus_predeclared_target_blind_interaction_families",
            "feature_names": "P1_expanded64_plus_interaction_registry",
            "selection_rule": "all_predeclared_interaction_families_included_as_a_block_no_significance_screen",
            "target_derived_selection_allowed": False,
            "training_fold_only_fitted_preprocessing": True,
        },
        {
            "predictor_set_id": "P3_redundancy_controlled",
            "base_feature_count": len(core) + len(secondary),
            "interaction_family_count": len(INTERACTION_FAMILIES),
            "feature_source": "P2_with_fold_local_unsupervised_redundancy_pruning",
            "feature_names": "derived_within_each_training_fold_only",
            "selection_rule": "absolute_association_ge_0.90_then_priority_core_over_secondary_over_interaction_then_lower_missingness_then_lexicographic",
            "target_derived_selection_allowed": False,
            "training_fold_only_fitted_preprocessing": True,
        },
    ])


def interaction_registry_v01() -> pd.DataFrame:
    rows = []
    for interaction_id, name, left, right, kind in INTERACTION_FAMILIES:
        rows.append({
            "interaction_id": interaction_id,
            "interaction_family": name,
            "left_component": left,
            "right_component": right,
            "interaction_type": kind,
            "strong_hierarchy_required_for_parametric_models": True,
            "included_as_complete_family": True,
            "outcome_screening_allowed": False,
            "construction_fit_scope": "training_fold_only_for_any_vocabulary_or_level_grouping",
        })
    return pd.DataFrame(rows)


def redundancy_policy_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {"pair_type": "numeric_or_binary", "association_measure": "spearman_or_phi_as_applicable", "absolute_pruning_threshold": 0.90, "fit_scope": "training_fold_only"},
        {"pair_type": "categorical", "association_measure": "cramers_v", "absolute_pruning_threshold": 0.90, "fit_scope": "training_fold_only"},
        {"pair_type": "mixed", "association_measure": "appropriate_target_free_mixed_type_association", "absolute_pruning_threshold": 0.90, "fit_scope": "training_fold_only"},
    ])


def candidate_model_registry_v01() -> pd.DataFrame:
    common_grid = "learning_rate=[0.05,0.1];max_leaf_nodes=[15,31];l2_regularization=[0.0,1.0];max_iter=150;early_stopping=false"
    return pd.DataFrame([
        {
            "candidate_id": "M0_v1_exact_reference",
            "model_family": "hist_gradient_boosting",
            "predictor_set_id": "P0_core37",
            "role": "reference_reproduction",
            "hyperparameter_policy": "reuse_task_specific_frozen_phase2b_v1_parameters_no_retuning",
            "selection_eligible": False,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "M1_expanded_hgb",
            "model_family": "hist_gradient_boosting",
            "predictor_set_id": "P1_expanded64",
            "role": "test_incremental_target_free_signal",
            "hyperparameter_policy": common_grid,
            "selection_eligible": True,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "M2_interaction_hgb",
            "model_family": "hist_gradient_boosting",
            "predictor_set_id": "P2_expanded64_interactions",
            "role": "test_predeclared_conditional_structure",
            "hyperparameter_policy": common_grid,
            "selection_eligible": True,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "M3_redundancy_controlled_hgb",
            "model_family": "hist_gradient_boosting",
            "predictor_set_id": "P3_redundancy_controlled",
            "role": "test_simplification_and_temporal_stability",
            "hyperparameter_policy": common_grid,
            "selection_eligible": True,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "M4_release_regime_experts_hgb",
            "model_family": "hist_gradient_boosting",
            "predictor_set_id": "P1_expanded64",
            "role": "test_release_regime_heterogeneity",
            "hyperparameter_policy": common_grid,
            "selection_eligible": True,
            "regime_policy": "pooled_fallback_plus_tmdb_release_pattern_experts;expert_min_training_rows=500;classification_expert_min_rows_per_class=50;otherwise_pooled_prediction",
        },
        {
            "candidate_id": "P_AIC_parametric_companion",
            "model_family": "likelihood_based_parametric",
            "predictor_set_id": "P2_expanded64_interactions",
            "role": "interpretable_companion_not_automatic_primary_replacement",
            "hyperparameter_policy": "AIC_selection_with_strong_hierarchy_inside_each_training_fold_only",
            "selection_eligible": False,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "P_BIC_parametric_companion",
            "model_family": "likelihood_based_parametric",
            "predictor_set_id": "P2_expanded64_interactions",
            "role": "sparse_interpretable_companion_not_automatic_primary_replacement",
            "hyperparameter_policy": "BIC_selection_with_strong_hierarchy_inside_each_training_fold_only",
            "selection_eligible": False,
            "regime_policy": "pooled",
        },
        {
            "candidate_id": "R1_robust_regression_companion",
            "model_family": "robust_regression",
            "predictor_set_id": "P1_expanded64",
            "role": "secondary_score_gap_robustness_benchmark_only",
            "hyperparameter_policy": "frozen_implementation_to_be_declared_before_phase5c_execution_no_test_use",
            "selection_eligible": False,
            "regime_policy": "pooled",
        },
    ])


def diagnostic_analysis_registry_v01() -> pd.DataFrame:
    return pd.DataFrame([
        {"analysis_id": "D01", "analysis": "predictor_redundancy", "phase": "5B", "selection_role": "diagnostic_and_P3_fold_local_unsupervised_pruning", "outcome_access": "not_required_for_pruning", "multiplicity_policy": "not_applicable"},
        {"analysis_id": "D02", "analysis": "explicit_interaction_analysis", "phase": "5B", "selection_role": "interpretive_plus_predeclared_P2_block_evaluation", "outcome_access": "development_rows_only", "multiplicity_policy": "benjamini_hochberg_fdr_screen_holm_for_predeclared_followups"},
        {"analysis_id": "D03", "analysis": "feature_space_rarity_and_crossfit_error", "phase": "5B", "selection_role": "diagnostic_only", "outcome_access": "development_rows_crossfit_only", "multiplicity_policy": "report_effect_sizes_and_bootstrap_intervals"},
        {"analysis_id": "D04", "analysis": "parametric_influence_leverage_cooks_d", "phase": "5B", "selection_role": "parametric_companion_diagnostic_only", "outcome_access": "development_rows_only", "multiplicity_policy": "not_ranked_as_hgb_influence"},
        {"analysis_id": "D05", "analysis": "formal_subgroup_error_comparison", "phase": "5B", "selection_role": "diagnostic_only", "outcome_access": "development_crossfit_predictions_only", "multiplicity_policy": "holm_for_predeclared_pairwise_followups"},
        {"analysis_id": "D06", "analysis": "robust_nonparametric_error_analysis", "phase": "5B", "selection_role": "diagnostic_and_secondary_regression_context", "outcome_access": "development_crossfit_predictions_only", "multiplicity_policy": "bootstrap_intervals_and_rank_based_tests_as_applicable"},
        {"analysis_id": "D07", "analysis": "covariate_adjusted_explanatory_models", "phase": "5B", "selection_role": "explanatory_companion_only_noncausal", "outcome_access": "development_rows_only", "multiplicity_policy": "predeclared_terms_with_adjusted_intervals"},
        {"analysis_id": "D08", "analysis": "mixed_effects_eligibility_and_limited_models", "phase": "5B", "selection_role": "exploratory_companion_only", "outcome_access": "development_rows_only", "multiplicity_policy": "no_primary_predictive_claim"},
    ])


def reception_atlas_plan_v01() -> pd.DataFrame:
    entity_types = ["actor", "genre", "writer", "director", "production_company"]
    rows = []
    for entity in entity_types:
        rows.extend([
            {
                "entity_type": entity,
                "ranking_family": "divisiveness",
                "principal_statistic": "reliability_adjusted_mean_absolute_audience_minus_critic_gap",
                "support_policy": "minimum_support_frozen_before_rankings_are_viewed; raw_and_shrinkage_estimates_both_reported",
                "phase": "5E_R_after_v2_freeze",
                "eligible_to_influence_v2_selection": False,
                "principal_plot": "critic_audience_dumbbell_top_ranked",
            },
            {
                "entity_type": entity,
                "ranking_family": "highest_joint_reception",
                "principal_statistic": "joint_min_of_mean_critic_and_mean_audience_with_joint_mean_secondary",
                "support_policy": "minimum_support_frozen_before_rankings_are_viewed; bootstrap_rank_stability_reported",
                "phase": "5E_R_after_v2_freeze",
                "eligible_to_influence_v2_selection": False,
                "principal_plot": "critic_vs_audience_reception_plane_upper_right",
            },
            {
                "entity_type": entity,
                "ranking_family": "lowest_joint_reception",
                "principal_statistic": "joint_mean_with_joint_max_as_stringent_both_low_diagnostic",
                "support_policy": "minimum_support_frozen_before_rankings_are_viewed; bootstrap_rank_stability_reported",
                "phase": "5E_R_after_v2_freeze",
                "eligible_to_influence_v2_selection": False,
                "principal_plot": "critic_vs_audience_reception_plane_lower_left",
            },
        ])
    return pd.DataFrame(rows)


def selection_policy_v01() -> dict:
    return {
        "candidate_selection_period": "1970-2018_only_via_five_expanding_temporal_evaluation_folds",
        "primary_task": {"metric": "macro_f1", "direction": "maximize"},
        "secondary_score_gap_regression": {"metric": "mae", "direction": "minimize"},
        "secondary_polarization_binary": {"metric": "balanced_accuracy", "direction": "maximize"},
        "secondary_metrics_may_override_primary_metric": False,
        "paired_v1_v2_comparisons": True,
        "paired_bootstrap_required": True,
        "candidate_complexity_tie_break": "if_mean_primary_metric_exactly_tied_to_12_decimals_choose_lower_temporal_fold_sd_then_simpler_candidate_order_M1_M3_M2_M4_then_config_id",
        "practical_equivalence_margin": "not_used_for_selection_in_v0.1_to_avoid_unjustified_arbitrary_threshold",
        "test_period_access_for_selection": False,
        "2019_2023_status": "previously_exposed_post_primary_historical_benchmark",
        "post_2019_2023_retuning_allowed": False,
    }


def phase5a_compliance_v01(*, source_hashes: dict[str, str]) -> dict:
    if not source_hashes:
        raise ValueError("Phase 5A compliance requires source hashes")
    return {
        "phase": PHASE5A_V01_VERSION,
        "analysis_status": "new_separately_versioned_post_primary_model_v2_design_freeze",
        "original_phase2c_results_remain_authoritative_for_model_v1": True,
        "original_phase0_through_phase4a_artifacts_mutated": False,
        "phase5a_estimator_model_fits_performed": 0,
        "phase5a_probability_transformations_fitted": 0,
        "phase5a_threshold_searches_performed": 0,
        "phase5a_target_based_feature_selection_performed": False,
        "v2_candidate_selection_rows_end_year": 2018,
        "v2_candidate_selection_may_access_2019_2023": False,
        "historical_2019_2023_benchmark_is_independent_test": False,
        "prospective_confirmation_required_for_new_independent_v2_test_claim": True,
        "reception_atlas_may_influence_v2_selection": False,
        "random_kfold_allowed": False,
        "target_encoding_allowed": False,
        "global_frequency_grouping_allowed": False,
        "training_fold_only_preprocessing_required": True,
        "source_hashes": source_hashes,
    }


def design_freeze_payload_v01(*, source_hashes: dict[str, str]) -> dict:
    folds = temporal_fold_registry_v01().to_dict(orient="records")
    return {
        "phase": PHASE5A_V01_VERSION,
        "design_frozen": True,
        "model_v2_status": "design_frozen_no_fitting_yet",
        "relationship_to_model_v1": "separate_post_primary_research_experiment_model_v1_results_not_redefined",
        "population": {
            "existing_provisional_corpus_rows": PHASE5A_EXPECTED_CORPUS_ROWS,
            "development_1970_2018_rows_from_existing_freeze": PHASE5A_EXPECTED_DEVELOPMENT_ROWS,
            "previously_exposed_2019_2023_rows_from_existing_freeze": PHASE5A_EXPECTED_EXPOSED_BENCHMARK_ROWS,
            "scope_status": "inherits_provisional_existing_population_unless_separately_versioned_scope_rebuild_occurs",
        },
        "temporal_folds": folds,
        "selection_policy": selection_policy_v01(),
        "predictor_counts": {
            "core": PHASE5A_CORE_FEATURES,
            "secondary": PHASE5A_SECONDARY_FEATURES,
            "expanded_base": PHASE5A_EXPANDED_FEATURES,
            "predeclared_interaction_families": len(INTERACTION_FAMILIES),
        },
        "preprocessing": {
            "fit_scope": "training_fold_only",
            "numeric_imputation": "median_training_fold_only",
            "linear_model_scaling": "training_fold_only",
            "categorical_vocabulary": "training_fold_only",
            "high_cardinality_min_training_count": 20,
            "unseen_categories": "ignored_or_mapped_with_frozen_training_schema",
            "target_encoding_allowed": False,
            "global_top_n_or_rare_level_grouping_allowed": False,
        },
        "historical_benchmark_policy": {
            "period": "2019-2023",
            "label": "previously_exposed_post_primary_historical_benchmark",
            "access_before_phase5c_model_freeze": False,
            "paired_v1_v2_evaluation_after_freeze": True,
            "retuning_after_benchmark": False,
            "may_be_called_new_independent_final_test": False,
        },
        "reception_atlas_policy": {
            "phase": "5E_R_after_v2_freeze",
            "target_derived": True,
            "may_influence_predictors_hyperparameters_models_or_selection": False,
            "entity_types": ["actor", "genre", "writer", "director", "production_company"],
            "production_company_must_not_be_relabelled_distributor": True,
        },
        "source_hashes": source_hashes,
        "next_stage": "Phase_5B_development_only_diagnostics_under_frozen_design",
    }
