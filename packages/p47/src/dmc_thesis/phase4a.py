from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd

from .reproducibility import sha256_file, write_csv_deterministic, write_json_deterministic

PHASE4A_V01_VERSION = "definitive_analysis_package_reporting_freeze_v0.1.1"
PHASE4A_EXPECTED_CORPUS_ROWS = 13_180
PHASE4A_EXPECTED_TRAIN_ROWS = 9_002
PHASE4A_EXPECTED_VALIDATION_ROWS = 2_297
PHASE4A_EXPECTED_FINAL_TEST_ROWS = 1_881

MAIN_FIGURE_KEYS = (
    "phase3b_fig01_primary_performance_timeline",
    "phase3b_fig02_primary_confusion_matrix",
    "phase3b_fig04_outcome_class_shift",
    "phase3b_fig05_release_pattern_shift",
    "phase3b_fig06_regression_mae_by_year",
    "phase3b_fig11_primary_gap_direction_t10_permutation_importance",
    "phase3c_fig01_primary_final_test_reliability",
    "phase3c_fig04_polarization_threshold_transport",
)

APPENDIX_FIGURE_KEYS = (
    "phase3b_fig03_primary_per_class",
    "phase3b_fig07_regression_bias_by_year",
    "phase3b_fig08_primary_confidence_accuracy",
    "phase3b_fig09_polarization_probability_diagnostic",
    "phase3b_fig10_gap_threshold_sensitivity",
    "phase3b_fig12_secondary_score_gap_regression_permutation_importance",
    "phase3b_fig13_secondary_polarization_binary_permutation_importance",
    "phase3c_fig02_polarization_final_test_reliability",
    "phase3c_fig03_polarization_validation_threshold_curve",
)

FIGURE_RATIONALES = {
    "phase3b_fig01_primary_performance_timeline": "Shows temporal model-development, validation, and locked final-test performance in one panel.",
    "phase3b_fig02_primary_confusion_matrix": "Most compact visualization of the primary classifier's asymmetric error structure.",
    "phase3b_fig03_primary_per_class": "Detailed class-wise precision/recall/F1 retained for appendix support.",
    "phase3b_fig04_outcome_class_shift": "Documents outcome-distribution shift between validation and final-test eras.",
    "phase3b_fig05_release_pattern_shift": "Documents the largest ordinary categorical covariate shift and a repeatedly important predictor.",
    "phase3b_fig06_regression_mae_by_year": "Shows temporal deterioration in exact score-gap prediction.",
    "phase3b_fig07_regression_bias_by_year": "Supports the critic-favoring/audience-underprediction residual-bias interpretation.",
    "phase3b_fig08_primary_confidence_accuracy": "Diagnostic evidence for overconfidence prior to Phase 3C calibration.",
    "phase3b_fig09_polarization_probability_diagnostic": "Diagnostic evidence for weakly calibrated polarization probabilities prior to recalibration.",
    "phase3b_fig10_gap_threshold_sensitivity": "Shows robustness to the predeclared ±5 and ±15 target definitions.",
    "phase3b_fig11_primary_gap_direction_t10_permutation_importance": "Primary interpretability figure identifying stable predictive associations.",
    "phase3b_fig12_secondary_score_gap_regression_permutation_importance": "Secondary interpretability detail retained for appendix.",
    "phase3b_fig13_secondary_polarization_binary_permutation_importance": "Shows the small feature contributions underlying weak polarization discrimination.",
    "phase3c_fig01_primary_final_test_reliability": "Shows the final-test improvement from validation-trained temperature scaling without changing class predictions.",
    "phase3c_fig02_polarization_final_test_reliability": "Shows the final-test improvement from monotonic probability recalibration.",
    "phase3c_fig03_polarization_validation_threshold_curve": "Documents that the 0.31 threshold was selected on validation only; appendix because it is selection-process evidence.",
    "phase3c_fig04_polarization_threshold_transport": "Shows the transported threshold's recall/specificity tradeoff without redefining the Phase 2C result.",
}


def validate_phase4a_handoff_v01(phase3b_compliance: dict, phase3c_compliance: dict, phase3c_summary: dict) -> None:
    if not bool(phase3b_compliance.get("locked_primary_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 4A requires the locked Phase 2C results to remain authoritative")
    if not bool(phase3c_compliance.get("locked_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 4A requires Phase 3C to preserve the locked Phase 2C results")
    if phase3c_compliance.get("future_model_development_status") != "closed":
        raise ValueError("Phase 4A requires model development to be formally closed")
    if int(phase3c_compliance.get("estimator_model_refits_performed", -1)) != 0:
        raise ValueError("Phase 4A expected Phase 3C estimator refits to equal zero")
    if not bool(phase3c_summary.get("official_phase2c_results_remain_authoritative")):
        raise ValueError("Phase 4A found a Phase 3C summary that does not preserve Phase 2C authority")
    if phase3c_summary.get("modeling_development_status_after_phase3c") != "closed":
        raise ValueError("Phase 4A requires the Phase 3C modeling closeout status to be closed")


def population_temporal_design_table_v01(*, corpus_rows: int, validation_rows: int, final_test_rows: int) -> pd.DataFrame:
    train_rows = int(corpus_rows) - int(validation_rows) - int(final_test_rows)
    if (corpus_rows, train_rows, validation_rows, final_test_rows) != (
        PHASE4A_EXPECTED_CORPUS_ROWS,
        PHASE4A_EXPECTED_TRAIN_ROWS,
        PHASE4A_EXPECTED_VALIDATION_ROWS,
        PHASE4A_EXPECTED_FINAL_TEST_ROWS,
    ):
        raise ValueError("Phase 4A population/split counts differ from the frozen experiment")
    return pd.DataFrame([
        {"component": "provisional_modeling_corpus", "year_start": 1970, "year_end": 2023, "film_rows": corpus_rows, "role": "frozen_primary_experiment_population"},
        {"component": "training", "year_start": 1970, "year_end": 2014, "film_rows": train_rows, "role": "model_development_and_inner_temporal_validation"},
        {"component": "validation", "year_start": 2015, "year_end": 2018, "film_rows": validation_rows, "role": "frozen_family_checkpoint_and_post_primary_parameter_selection_source"},
        {"component": "final_test", "year_start": 2019, "year_end": 2023, "film_rows": final_test_rows, "role": "one_time_primary_final_test_then_labeled_post_primary_diagnostics_only"},
    ])


def locked_final_performance_table_v01(primary_results: pd.DataFrame, final_test_metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"task_id", "model_id", "config_id", "stage", "primary_metric_name", "primary_metric_value", "percentile_95_ci_lower", "percentile_95_ci_upper", "status"}
    missing = required - set(primary_results.columns)
    if missing:
        raise ValueError(f"Primary results table missing columns: {sorted(missing)}")
    metric_columns = [
        "macro_f1", "balanced_accuracy", "accuracy", "multiclass_log_loss",
        "roc_auc", "average_precision", "log_loss", "brier_score",
        "mae", "rmse", "r2",
    ]
    final_required = {"task_id", "model_id", "config_id", *metric_columns}
    missing_final = final_required - set(final_test_metrics.columns)
    if missing_final:
        raise ValueError(f"Final-test metrics table missing columns: {sorted(missing_final)}")

    out = primary_results.loc[primary_results["stage"].astype(str).eq("phase2c_final_test")].copy()
    if len(out) != 3:
        raise ValueError("Expected exactly three locked Phase 2C final-test task rows")
    final = final_test_metrics.loc[:, ["task_id", "model_id", "config_id", *metric_columns]].copy()
    if len(final) != 3 or not final["task_id"].is_unique:
        raise ValueError("Expected exactly three unique Phase 2C final-test metric rows")
    out = out.merge(final, on=["task_id", "model_id", "config_id"], how="left", validate="one_to_one")
    if out[metric_columns].isna().all(axis=1).any():
        raise ValueError("Phase 4A could not attach secondary locked metrics for every task")

    primary_metric_column = {
        "primary_gap_direction_t10": "macro_f1",
        "secondary_polarization_binary": "balanced_accuracy",
        "secondary_score_gap_regression": "mae",
    }
    for r in out.itertuples(index=False):
        metric_col = primary_metric_column.get(str(r.task_id))
        if metric_col is None:
            raise ValueError(f"Unexpected Phase 2C task in final performance table: {r.task_id}")
        metric_value = getattr(r, metric_col)
        if pd.isna(metric_value) or abs(float(metric_value) - float(r.primary_metric_value)) > 1e-9:
            raise ValueError(f"Locked primary metric does not match Phase 3A final-test metrics for {r.task_id}")

    out["reporting_status"] = "canonical_locked_final_result"
    return out.reset_index(drop=True)

def primary_class_performance_table_v01(per_class: pd.DataFrame) -> pd.DataFrame:
    required = {"task_id", "class_label", "precision", "recall", "f1", "support"}
    missing = required - set(per_class.columns)
    if missing:
        raise ValueError(f"Per-class metrics missing columns: {sorted(missing)}")
    out = per_class.loc[per_class["task_id"].astype(str).eq("primary_gap_direction_t10")].copy()
    if len(out) != 3:
        raise ValueError("Expected three primary directional classes")
    out["reporting_status"] = "canonical_primary_error_profile"
    return out.reset_index(drop=True)


def key_drift_table_v01(key_drift: pd.DataFrame) -> pd.DataFrame:
    required = {"diagnostic_family", "feature_or_measure", "validation_value", "final_test_value", "test_minus_validation", "interpretation_status"}
    missing = required - set(key_drift.columns)
    if missing:
        raise ValueError(f"Key drift table missing columns: {sorted(missing)}")
    priorities = {
        ("outcome_shift", "audience_score_mean"),
        ("outcome_shift", "critic_score_mean"),
        ("outcome_shift", "score_gap_mean"),
        ("outcome_shift", "gap_direction_class_rate"),
        ("categorical_distribution_shift", "tmdb_release_pattern"),
        ("categorical_level_shift", "tmdb_release_pattern"),
        ("categorical_level_shift", "mpa_rating_group"),
    }
    mask = [
        (str(r.diagnostic_family), str(r.feature_or_measure)) in priorities
        for r in key_drift.itertuples(index=False)
    ]
    out = key_drift.loc[mask].copy().reset_index(drop=True)
    out["reporting_status"] = "canonical_temporal_drift_evidence"
    return out


def target_definition_robustness_table_v01(scores: pd.DataFrame) -> pd.DataFrame:
    required = {"threshold_points", "period", "macro_f1", "balanced_accuracy", "accuracy", "post_primary_sensitivity"}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"Threshold-sensitivity scores missing columns: {sorted(missing)}")
    out = scores.loc[:, [
        "threshold_points", "period", "macro_f1", "balanced_accuracy", "accuracy",
        "critic_higher_rate", "similar_reception_rate", "audience_higher_rate", "post_primary_sensitivity"
    ]].copy()
    out["is_primary_definition"] = out["threshold_points"].astype(float).eq(10.0)
    out["reporting_status"] = out["is_primary_definition"].map({True: "locked_primary_reference", False: "predeclared_post_primary_sensitivity"})
    return out.sort_values(["period", "threshold_points"], kind="mergesort").reset_index(drop=True)


def review_support_reliability_table_v01(review_support: pd.DataFrame) -> pd.DataFrame:
    required = {"period", "task_id", "minimum_archived_critic_reviews", "film_count", "pct_period_retained", "primary_metric_name", "primary_metric_value", "difference_vs_all_positive_is_better"}
    missing = required - set(review_support.columns)
    if missing:
        raise ValueError(f"Review-support sensitivity missing columns: {sorted(missing)}")
    out = review_support.copy()
    out["reporting_status"] = "post_primary_reliability_sensitivity_not_predictor_effect"
    return out.sort_values(["task_id", "period", "minimum_archived_critic_reviews"], kind="mergesort").reset_index(drop=True)


def stable_predictive_characteristics_table_v01(stability: pd.DataFrame, *, top_n: int = 10) -> pd.DataFrame:
    required = {"task_id", "feature", "validation_importance", "validation_rank", "final_test_importance", "final_test_rank", "absolute_rank_change"}
    missing = required - set(stability.columns)
    if missing:
        raise ValueError(f"Permutation stability table missing columns: {sorted(missing)}")
    primary = stability.loc[stability["task_id"].astype(str).eq("primary_gap_direction_t10")].copy()
    primary = primary.loc[(primary["validation_importance"] > 0) & (primary["final_test_importance"] > 0)].copy()
    primary["worst_rank"] = primary[["validation_rank", "final_test_rank"]].max(axis=1)
    primary["mean_importance"] = primary[["validation_importance", "final_test_importance"]].mean(axis=1)
    primary = primary.sort_values(["worst_rank", "absolute_rank_change", "mean_importance"], ascending=[True, True, False], kind="mergesort").head(int(top_n))
    primary["reporting_status"] = "post_primary_predictive_association_not_causal_effect"
    return primary.reset_index(drop=True)


def probability_decision_closeout_table_v01(calibration_metrics: pd.DataFrame, threshold_transport: pd.DataFrame) -> pd.DataFrame:
    cal_required = {"period", "task_id", "probability_state", "log_loss", "brier_score", "ece_10_bin"}
    th_required = {"period", "threshold", "threshold_policy", "balanced_accuracy", "macro_f1", "recall_polarized", "specificity_nonpolarized", "official_phase2c_result_replaced"}
    if cal_required - set(calibration_metrics.columns):
        raise ValueError("Calibration metrics missing required columns")
    if th_required - set(threshold_transport.columns):
        raise ValueError("Threshold transport missing required columns")

    rows: list[dict] = []
    for r in calibration_metrics.itertuples(index=False):
        rows.append({
            "analysis": "probability_calibration",
            "period": r.period,
            "task_id": r.task_id,
            "state_or_policy": r.probability_state,
            "metric_1_name": "log_loss",
            "metric_1_value": r.log_loss,
            "metric_2_name": "brier_score",
            "metric_2_value": r.brier_score,
            "metric_3_name": "ece_10_bin",
            "metric_3_value": r.ece_10_bin,
            "official_result_replaced": False,
            "reporting_status": "post_primary_probability_sensitivity",
        })
    for r in threshold_transport.itertuples(index=False):
        rows.append({
            "analysis": "polarization_threshold_transport",
            "period": r.period,
            "task_id": "secondary_polarization_binary",
            "state_or_policy": r.threshold_policy,
            "metric_1_name": "threshold",
            "metric_1_value": r.threshold,
            "metric_2_name": "balanced_accuracy",
            "metric_2_value": r.balanced_accuracy,
            "metric_3_name": "recall_polarized",
            "metric_3_value": r.recall_polarized,
            "official_result_replaced": bool(r.official_phase2c_result_replaced),
            "reporting_status": (
                "official_phase2c_locked_default"
                if str(r.period) == "final_test_2019_2023" and str(r.threshold_policy) == "locked_default_0.5"
                else "locked_default_threshold_reference"
                if str(r.threshold_policy) == "locked_default_0.5"
                else "post_primary_validation_selected_transport"
            ),
        })
    return pd.DataFrame(rows)


def methods_analysis_audit_table_v01() -> pd.DataFrame:
    rows = [
        ("Phase 0", "candidate-corpus and target audit", 0, "targets_defined_and_audited", "none", "closed"),
        ("Phase 0B", "identity and provisional US-theatrical scope", 0, "target_free_identity_and_scope", "none", "provisional_scope_closed_for_primary_experiment"),
        ("Phase 1A", "metadata backbone", 0, "target_free", "none", "closed"),
        ("Phase 1B", "feature engineering", 0, "target_free", "none", "closed"),
        ("Phase 1C", "temporal design freeze", 0, "outcomes_attached_after_feature_freeze", "none", "closed"),
        ("Phase 2A", "inner temporal model development", 156, "training_era_only", "no_2015_2023_model_selection", "closed"),
        ("Phase 2B", "frozen-family validation", 9, "2015_2018_validation", "2019_2023_unused", "closed"),
        ("Phase 2C", "one-time locked final test", 3, "1970_2018_refit_then_2019_2023_test", "primary_final_test_consumed_once", "closed"),
        ("Phase 3A", "final-results diagnostics", 0, "frozen_predictions_only", "post_primary_descriptive_test_reuse", "closed"),
        ("Phase 3B", "interpretability and robustness", 10, "explicit_post_primary_refits_and_sensitivities", "post_primary_interpretive_test_reuse", "closed"),
        ("Phase 3C", "probability and decision closeout", 0, "two_validation_fitted_probability_transformations", "transport_only_no_final_test_selection", "closed"),
        ("Phase 4A", "definitive reporting freeze", 0, "consolidation_only", "no_new_model_or_parameter_selection", "reporting_freeze_closed"),
    ]
    return pd.DataFrame(rows, columns=["stage", "purpose", "estimator_fits", "target_or_model_use", "final_test_policy", "status"])


def limitations_registry_v01() -> pd.DataFrame:
    rows = [
        ("L01", "population_scope", "The 13,180-film primary modeling population remains provisional because Phase 0B retained unresolved identity/scope cases outside the modeled cohort.", "Any completed adjudication requires a separate versioned population-reproducibility analysis; it cannot silently replace the primary experiment.", "reports/phase3c/phase3c_v01_closeout_registry.csv", "material"),
        ("L02", "snapshot_semantics", "Rotten Tomatoes scores are point-in-time measurements from an approximately April 12, 2023 source snapshot, not release-week scores.", "Interpret results as associations with snapshot reception rather than contemporaneous opening-week reception.", "reports/phase0/phase0_snapshot_boundary_summary.csv", "material"),
        ("L03", "population_definition", "The operational population represents participation in the U.S. theatrical marketplace, not films produced in the United States.", "Use 'U.S.-theatrical' or equivalent wording rather than equating scope with production nationality.", "docs/phase0b_provisional_scope_v0_7.md", "material"),
        ("L04", "missing_target_selection", "A substantial share of date-eligible Rotten Tomatoes titles lacked one or both usable target scores, and score availability varied by era and metadata completeness.", "Do not claim the score-complete sample is missing completely at random or fully representative of all theatrical films.", "reports/phase0/phase0_score_availability_summary.csv", "material"),
        ("L05", "measurement_reliability", "Critic-review support is available, but an equivalent audience-rating count is not available for symmetric precision analysis.", "Review-support sensitivity can be described only as critic-side reliability evidence.", "reports/phase3b/phase3b_v01_review_support_sensitivity.csv", "material"),
        ("L06", "temporal_drift", "Outcome distributions and important predictors changed between 2015-2018 and 2019-2023, including a large release-pattern shift.", "Treat validation-to-test degradation and changing feature importance as evidence of temporal instability.", "reports/phase3b/phase3b_v01_key_drift_table.csv", "material"),
        ("L07", "predictive_not_causal", "Permutation importance and model performance quantify predictive association, not causal effects of film characteristics on reception.", "Avoid causal verbs such as 'caused' or prescriptive claims that changing a feature would change audience/critic response.", "reports/phase3b/phase3b_v01_design_compliance.json", "critical_interpretive"),
        ("L08", "moderate_discrimination", "The primary classifier has moderate rather than high final-test discrimination; exact gap regression and polarization are weaker.", "Frame the model as informative at aggregate/probabilistic level rather than a reliable individual-film forecasting engine.", "reports/phase3b/phase3b_v01_primary_results_table.csv", "material"),
        ("L09", "extreme_errors", "The largest regression errors and high-confidence classification errors are enriched among films with lower archived critic-review support.", "Discuss measurement support as one plausible contributor to extreme errors without asserting causation.", "reports/phase3b/phase3b_v01_top_error_review_support_enrichment.csv", "interpretive"),
        ("L10", "calibration_transport", "Phase 3C calibration/threshold parameters were selected on validation predictions from a 1970-2014 fit and transported to predictions from the same specification refitted through 2018.", "Describe calibration as validation-trained transport sensitivity, not as a prospectively untouched calibration set for the exact final fitted estimator.", "reports/phase3c/phase3c_v01_design_compliance.json", "material"),
        ("L11", "partial_2023_coverage", "The 2023 portion of the final-test era is truncated by the April 2023 source snapshot.", "Avoid treating 2023 as a complete calendar-year cohort.", "reports/phase0/phase0_snapshot_boundary_summary.csv", "material"),
        ("L12", "feature_scope", "The primary model intentionally used a frozen 37-feature metadata set and did not add post-release review language or tune features after the final test.", "Conclusions apply to the information represented by the frozen metadata design, not to every potentially available film signal.", "reports/phase3b/phase3b_v01_design_compliance.json", "interpretive"),
    ]
    return pd.DataFrame(rows, columns=["limitation_id", "category", "limitation", "reporting_implication", "primary_evidence_source", "severity"])


def research_question_evidence_matrix_v01() -> pd.DataFrame:
    rows = [
        ("RQ1", "Can target-free film and release metadata distinguish critic-higher, similar-reception, and audience-higher films?", "primary_gap_direction_t10", "Phase 2C final macro-F1 plus bootstrap CI; Phase 3A class metrics/confusion; Phase 3B ±5/±15 robustness", "Supported with moderate predictive signal; performance is asymmetric by class and temporally weaker than validation.", "reports/phase3b/phase3b_v01_primary_results_table.csv; reports/phase3a/phase3a_v01_final_test_per_class_metrics.csv; reports/phase3b/phase3b_v01_gap_threshold_sensitivity_scores.csv"),
        ("RQ2", "How accurately can the continuous audience-minus-critic score gap be predicted?", "secondary_score_gap_regression", "Phase 2C final MAE/RMSE/R2; Phase 3A residual/year diagnostics", "Only modestly; final MAE is large and later years show stronger critic-favoring underprediction bias.", "reports/phase3a/phase3a_v01_final_test_metrics.csv; reports/phase3a/phase3a_v01_regression_residual_summary.csv"),
        ("RQ3", "Can metadata identify genuinely polarized films where critics and audiences fall on opposite sides of the 60% boundary?", "secondary_polarization_binary", "Locked Phase 2C balanced accuracy/AUC plus Phase 3C validation-selected threshold transport", "Weak discrimination; the default 0.50 threshold suppressed recall, while a validation-selected 0.31 threshold improves recall and balanced accuracy without creating strong discrimination.", "reports/phase3a/phase3a_v01_final_test_metrics.csv; reports/phase3c/phase3c_v01_polarization_threshold_transport.csv"),
        ("RQ4", "Which film characteristics carry the most stable predictive information about critic-audience disagreement?", "interpretability", "Phase 3B permutation-importance stability across validation and final-test eras", "MPA rating group, release pattern, documentary status, and English-language status are the clearest stable predictive associations; importance is not causal.", "reports/phase3b/phase3b_v01_permutation_importance_stability.csv"),
        ("RQ5", "How robust are the conclusions to target definition, review support, calibration, and temporal change?", "robustness_and_generalization", "Phase 3A drift diagnostics; Phase 3B threshold/review-support sensitivities; Phase 3C calibration/threshold transport", "The central directional-classification conclusion survives predeclared target thresholds, but performance and feature relationships vary over time and improve in higher critic-support subsets; calibration transports better than discrimination.", "reports/phase3b/phase3b_v01_key_drift_table.csv; reports/phase3b/phase3b_v01_review_support_sensitivity.csv; reports/phase3c/phase3c_v01_probability_calibration_metrics.csv"),
    ]
    return pd.DataFrame(rows, columns=["rq_id", "operational_research_question", "analysis_component", "canonical_evidence", "supported_conclusion", "source_reports"])


def figure_selection_registry_v01(phase3b_registry: pd.DataFrame, phase3c_registry: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for phase, frame in [("phase3b", phase3b_registry), ("phase3c", phase3c_registry)]:
        required = {"figure_number", "figure_stem", "png_path", "svg_path"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{phase} figure registry missing columns: {sorted(missing)}")
        tmp = frame.copy()
        tmp["source_phase"] = phase
        frames.append(tmp)
    out = pd.concat(frames, ignore_index=True, sort=False)
    expected = set(MAIN_FIGURE_KEYS) | set(APPENDIX_FIGURE_KEYS)
    observed = set(out["figure_stem"].astype(str))
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(f"Expected exactly the 17 Phase 3B/3C figures; missing={missing}, extra={extra}")
    role = {key: "main_text" for key in MAIN_FIGURE_KEYS}
    role.update({key: "appendix" for key in APPENDIX_FIGURE_KEYS})
    main_order = {key: i + 1 for i, key in enumerate(MAIN_FIGURE_KEYS)}
    appendix_order = {key: i + 1 for i, key in enumerate(APPENDIX_FIGURE_KEYS)}
    out["reporting_role"] = out["figure_stem"].map(role)
    out["role_order"] = [main_order.get(k, appendix_order.get(k)) for k in out["figure_stem"]]
    out["selection_rationale"] = out["figure_stem"].map(FIGURE_RATIONALES)
    out["primary_result_redefinition_allowed"] = False
    return out.sort_values(["reporting_role", "role_order", "source_phase"], key=lambda s: s.map({"main_text": 0, "appendix": 1}) if s.name == "reporting_role" else s, kind="mergesort").reset_index(drop=True)


def copy_selected_figures_v01(registry: pd.DataFrame, root: Path, package_figures_dir: Path) -> list[Path]:
    output_paths: list[Path] = []
    for row in registry.itertuples(index=False):
        role = str(row.reporting_role)
        role_dir = package_figures_dir / role
        role_dir.mkdir(parents=True, exist_ok=True)
        for fmt, source_rel in [("png", row.png_path), ("svg", row.svg_path)]:
            source = root / str(source_rel)
            if not source.is_file():
                raise FileNotFoundError(source)
            dest = role_dir / f"{int(row.role_order):02d}_{row.figure_stem}.{fmt}"
            shutil.copyfile(source, dest)
            if sha256_file(source) != sha256_file(dest):
                raise ValueError(f"Figure copy hash mismatch: {source} -> {dest}")
            output_paths.append(dest)
    return output_paths


def results_registry_v01(
    *,
    locked_final: pd.DataFrame,
    primary_classes: pd.DataFrame,
    threshold_robustness: pd.DataFrame,
    stable_features: pd.DataFrame,
    calibration_metrics: pd.DataFrame,
    threshold_transport: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []

    def add(section: str, key: str, value, unit: str, status: str, source: str) -> None:
        rows.append({"section": section, "result_key": key, "value": value, "unit_or_metric": unit, "reporting_status": status, "source_report": source})

    secondary_locked_metrics = {
        "primary_gap_direction_t10": ["balanced_accuracy", "accuracy", "multiclass_log_loss"],
        "secondary_polarization_binary": ["macro_f1", "accuracy", "roc_auc", "average_precision", "log_loss", "brier_score"],
        "secondary_score_gap_regression": ["rmse", "r2"],
    }
    metric_units = {
        "multiclass_log_loss": "multiclass_log_loss",
        "average_precision": "average_precision",
        "brier_score": "brier_score",
    }

    for r in locked_final.itertuples(index=False):
        add("locked_final_performance", f"{r.task_id}.{r.primary_metric_name}", r.primary_metric_value, r.primary_metric_name, "official_phase2c_locked", "reports/phase3b/phase3b_v01_primary_results_table.csv")
        if pd.notna(r.percentile_95_ci_lower):
            add("locked_final_performance", f"{r.task_id}.bootstrap_ci_lower", r.percentile_95_ci_lower, "95pct_percentile_ci", "post_primary_descriptive_uncertainty", "reports/phase3b/phase3b_v01_primary_results_table.csv")
            add("locked_final_performance", f"{r.task_id}.bootstrap_ci_upper", r.percentile_95_ci_upper, "95pct_percentile_ci", "post_primary_descriptive_uncertainty", "reports/phase3b/phase3b_v01_primary_results_table.csv")
        for metric in secondary_locked_metrics[str(r.task_id)]:
            value = getattr(r, metric)
            if pd.notna(value):
                add(
                    "locked_final_performance",
                    f"{r.task_id}.{metric}",
                    value,
                    metric_units.get(metric, metric),
                    "official_phase2c_locked_secondary_metric",
                    "reports/phase3a/phase3a_v01_final_test_metrics.csv",
                )

    for r in primary_classes.itertuples(index=False):
        add("primary_class_performance", f"{r.class_label}.recall", r.recall, "recall", "locked_final_error_profile", "reports/phase3a/phase3a_v01_final_test_per_class_metrics.csv")
        add("primary_class_performance", f"{r.class_label}.f1", r.f1, "f1", "locked_final_error_profile", "reports/phase3a/phase3a_v01_final_test_per_class_metrics.csv")
    for r in threshold_robustness.loc[threshold_robustness["period"].astype(str).eq("final_test_2019_2023")].itertuples(index=False):
        add("target_definition_robustness", f"T{int(r.threshold_points)}.macro_f1", r.macro_f1, "macro_f1", "locked_primary_or_predeclared_sensitivity", "reports/phase3b/phase3b_v01_gap_threshold_sensitivity_scores.csv")
    for r in stable_features.head(6).itertuples(index=False):
        add("stable_predictive_characteristics", f"{r.feature}.final_test_importance", r.final_test_importance, "primary_metric_decrease_on_permutation", "post_primary_association_not_causal", "reports/phase3b/phase3b_v01_permutation_importance_stability.csv")
    final_cal = calibration_metrics.loc[calibration_metrics["period"].astype(str).eq("final_test_2019_2023")]
    for r in final_cal.itertuples(index=False):
        add("probability_closeout", f"{r.task_id}.{r.probability_state}.ece", r.ece_10_bin, "ece_10_bin", "post_primary_probability_sensitivity", "reports/phase3c/phase3c_v01_probability_calibration_metrics.csv")
    final_th = threshold_transport.loc[threshold_transport["period"].astype(str).eq("final_test_2019_2023")]
    for r in final_th.itertuples(index=False):
        status = "official_phase2c_locked_default" if str(r.threshold_policy) == "locked_default_0.5" else "post_primary_validation_selected_transport"
        add("decision_closeout", f"polarization.{r.threshold_policy}.balanced_accuracy", r.balanced_accuracy, "balanced_accuracy", status, "reports/phase3c/phase3c_v01_polarization_threshold_transport.csv")
        add("decision_closeout", f"polarization.{r.threshold_policy}.recall", r.recall_polarized, "recall_polarized", status, "reports/phase3c/phase3c_v01_polarization_threshold_transport.csv")

    df = pd.DataFrame(rows)
    nested: dict[str, dict[str, object]] = {}
    for r in df.itertuples(index=False):
        nested.setdefault(str(r.section), {})[str(r.result_key)] = {
            "value": None if pd.isna(r.value) else r.value,
            "unit_or_metric": r.unit_or_metric,
            "reporting_status": r.reporting_status,
            "source_report": r.source_report,
        }
    return df, nested

def interpretation_guide_markdown_v01() -> str:
    return """# Phase 4A Statistical-Results Interpretation Guide\n\n**Purpose:** analytical scaffold only. This is not submission-ready thesis prose. Draft final narrative independently unless the thesis committee has explicitly authorized generative-AI writing within a defined scope.\n\n## Primary directional classification\n- Supported wording: the frozen metadata model contains **moderate predictive signal** for whether critics score a film higher, audiences score it higher, or reception is similar.\n- Avoid: “the model reliably predicts how any individual movie will be received.”\n- Report the locked Phase 2C final-test macro-F1 and its post-primary bootstrap interval; do not replace it with Phase 3B/3C sensitivities.\n- Note the asymmetric class error pattern: critic-higher recall is materially stronger than similar-reception and audience-higher recall.\n\n## Continuous score-gap regression\n- Supported wording: exact audience-minus-critic gap magnitude is only **modestly predictable** and shows temporal instability.\n- Avoid: implying that a roughly 19-point MAE is sufficiently precise for individual-film forecasting.\n- When discussing later-year degradation, distinguish descriptive temporal drift from a causal explanation.\n\n## Polarization\n- Supported wording: the frozen model has **weak but nonzero discrimination** for polarization.\n- The locked 0.50 threshold remains the official Phase 2C result.\n- The validation-selected 0.31 threshold is a post-primary transport sensitivity showing that poor positive recall was partly a decision-threshold issue, not evidence of strong underlying discrimination.\n- ROC AUC/ranking metrics are unchanged by monotonic recalibration.\n\n## Film characteristics / interpretability\n- Use “predictive association,” “importance to the frozen model,” or “carried predictive information.”\n- Do not say a feature “caused” critic-audience disagreement.\n- The strongest stable primary-model characteristics are those positive and highly ranked in both validation and final-test permutation analyses; MPA rating group, release pattern, documentary status, and English-language status are the clearest examples.\n\n## Temporal generalization\n- State that outcome distributions, release patterns, and some feature importances changed over time.\n- Do not attribute final-test degradation to one variable alone. Release pattern is noteworthy because it both shifted substantially and remained an important predictor, but Phase 3A/3B did not establish causality.\n\n## Review-support sensitivity\n- Supported wording: extreme errors and weaker performance are concentrated among lower archived critic-review-support films.\n- Avoid: “more critic reviews cause better prediction.” Filtering also changes the film population.\n- Audience-rating support is unavailable, so measurement precision cannot be assessed symmetrically.\n\n## Calibration\n- Temperature scaling and binary logistic recalibration improved final-test probability reliability when transported from validation.\n- Describe this as a **validation-trained calibration transport sensitivity** because the final estimator was refitted through 2018 after the calibration-source model had been fitted through 2014.\n- Calibration improved probability quality; it did not create additional discrimination.\n\n## Population and scope\n- The primary experiment uses a **provisional 13,180-film U.S.-theatrical-market population**.\n- Do not equate this operational definition with U.S. production nationality.\n- A future completed scope adjudication must be a separate versioned reproducibility analysis and cannot silently replace the locked primary experiment.\n\n## Snapshot semantics\n- Scores are April-2023 snapshot measurements, not release-week Rotten Tomatoes scores.\n- 2023 coverage is partial because the snapshot occurs in April.\n\n## Claim hierarchy\n1. **Primary confirmatory result:** locked Phase 2C final-test metrics.\n2. **Post-primary descriptive uncertainty/error analysis:** Phase 3A.\n3. **Post-primary interpretability and robustness:** Phase 3B.\n4. **Post-primary calibration/decision sensitivity:** Phase 3C.\n5. **No further model development:** Phase 4A consolidates evidence only.\n"""


def phase4a_compliance_v01(*, source_hashes: dict[str, str], main_figures: int, appendix_figures: int) -> dict:
    return {
        "phase": PHASE4A_V01_VERSION,
        "analysis_status": "definitive_reporting_consolidation_only",
        "estimator_model_fits_performed": 0,
        "probability_transformations_fitted": 0,
        "threshold_searches_performed": 0,
        "new_feature_selection_performed": False,
        "new_hypothesis_driven_statistical_analysis_performed": False,
        "primary_phase2c_results_remain_authoritative": True,
        "phase3a_phase3b_phase3c_results_reclassified_as_primary": False,
        "final_test_used_for_new_parameter_selection": False,
        "model_development_status": "closed",
        "main_text_figures_selected": int(main_figures),
        "appendix_figures_selected": int(appendix_figures),
        "total_phase3b_phase3c_figures_accounted_for": int(main_figures + appendix_figures),
        "ai_writing_policy": "interpretation_guide_is_analytical_scaffold_not_submission_ready_thesis_prose",
        "future_scope_corrected_analysis": "separate_versioned_population_reproducibility_only",
        "input_hashes": source_hashes,
    }
