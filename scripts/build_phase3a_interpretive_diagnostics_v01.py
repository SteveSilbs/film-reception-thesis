from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase3a import (
    PHASE3A_V01_BOOTSTRAP_REPLICATES,
    PHASE3A_V01_EXPECTED_CORE_FEATURES,
    PHASE3A_V01_EXPECTED_TEST_ROWS,
    PHASE3A_V01_EXPECTED_VALIDATION_ROWS,
    PHASE3A_V01_MIN_SUBGROUP_ROWS,
    PHASE3A_V01_TOP_ERROR_ROWS,
    assert_recomputed_matches_phase2c_scores_v01,
    bootstrap_final_primary_metrics_v01,
    confusion_with_rates_v01,
    core_predictor_shift_v01,
    diagnostic_scope_registry_v01,
    outcome_shift_validation_to_test_v01,
    per_class_metrics_from_predictions_v01,
    phase3a_design_compliance_v01,
    polarization_probability_bins_v01,
    primary_confidence_diagnostics_v01,
    regression_residual_diagnostics_v01,
    results_timeline_v01,
    selected_validation_predictions_v01,
    subgroup_performance_v01,
    validate_final_test_predictions_v01,
    validate_phase2c_post_test_lock_v01,
    validation_test_change_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _cfg() -> dict:
    payload = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return payload["phase3a"]["interpretive_diagnostics_v01"]


def _round_report(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(12)
    return out


def _read_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def main() -> None:
    cfg = _cfg()

    phase1a_manifest = ROOT / cfg["phase1a_output_hash_manifest"]
    phase1b_manifest = ROOT / cfg["phase1b_output_hash_manifest"]
    phase1c_manifest = ROOT / cfg["phase1c_output_hash_manifest"]
    phase2a_manifest = ROOT / cfg["phase2a_output_hash_manifest"]
    phase2b_manifest = ROOT / cfg["phase2b_output_hash_manifest"]
    phase2c_manifest = ROOT / cfg["phase2c_output_hash_manifest"]

    # Phase 3A is interpretive only. Verify the entire locked history before reading results.
    for manifest in [
        phase1a_manifest,
        phase1b_manifest,
        phase1c_manifest,
        phase2a_manifest,
        phase2b_manifest,
        phase2c_manifest,
    ]:
        verify_output_hash_manifest(manifest, relative_to=ROOT)

    consumption = _read_json(cfg["input_primary_test_consumption"])
    phase2c_compliance = _read_json(cfg["input_phase2c_compliance"])
    final_specs = _read_json(cfg["input_final_model_specifications"])
    validate_phase2c_post_test_lock_v01(consumption, phase2c_compliance)

    backbone_path = ROOT / cfg["input_metadata_backbone"]
    core_path = ROOT / cfg["input_core_predictor_matrix"]
    assignments_path = ROOT / cfg["input_split_assignments"]
    outcomes_path = ROOT / cfg["input_outcomes"]
    phase2a_selected_path = ROOT / cfg["input_phase2a_selected_summary"]
    phase2b_scores_path = ROOT / cfg["input_phase2b_validation_scores"]
    phase2b_predictions_path = ROOT / cfg["input_phase2b_validation_predictions"]
    phase2c_scores_path = ROOT / cfg["input_phase2c_final_scores"]
    phase2c_predictions_path = ROOT / cfg["input_phase2c_final_predictions"]

    backbone = pd.read_parquet(backbone_path)
    core = pd.read_parquet(core_path)
    assignments = pd.read_parquet(assignments_path)
    outcomes = pd.read_parquet(outcomes_path)
    phase2a_selected = pd.read_csv(phase2a_selected_path)
    phase2b_scores = pd.read_csv(phase2b_scores_path)
    phase2b_predictions = pd.read_csv(phase2b_predictions_path, compression="gzip")
    phase2c_scores = pd.read_csv(phase2c_scores_path)
    phase2c_predictions = pd.read_csv(phase2c_predictions_path, compression="gzip")

    expected_rows = int(cfg.get("expected_film_rows", 13_180))
    if len(backbone) != expected_rows or len(core) != expected_rows or len(assignments) != expected_rows or len(outcomes) != expected_rows:
        raise ValueError(
            "Phase 3A frozen corpus row count changed: "
            f"backbone={len(backbone)}, core={len(core)}, assignments={len(assignments)}, outcomes={len(outcomes)}"
        )
    if len([c for c in core.columns if c not in {"film_id", "imdb_id"}]) != int(
        cfg.get("expected_core_predictor_features", PHASE3A_V01_EXPECTED_CORE_FEATURES)
    ):
        raise ValueError("Phase 3A core predictor count changed")

    selected_validation = selected_validation_predictions_v01(phase2b_predictions, final_specs)
    final_predictions = validate_final_test_predictions_v01(phase2c_predictions, final_specs)
    assert_recomputed_matches_phase2c_scores_v01(final_predictions, phase2c_scores)

    timeline = results_timeline_v01(phase2a_selected, phase2b_scores, phase2c_scores, final_specs)
    change = validation_test_change_v01(timeline)
    final_per_class = per_class_metrics_from_predictions_v01(final_predictions)
    primary_confusion = confusion_with_rates_v01(final_predictions, "primary_gap_direction_t10")
    polarization_confusion = confusion_with_rates_v01(final_predictions, "secondary_polarization_binary")
    confidence_bins, high_conf_errors = primary_confidence_diagnostics_v01(
        final_predictions,
        outcomes,
        backbone,
        core,
        top_n=int(cfg.get("top_error_rows", PHASE3A_V01_TOP_ERROR_ROWS)),
    )
    polarization_bins = polarization_probability_bins_v01(final_predictions)
    residual_summary, _, largest_regression_errors = regression_residual_diagnostics_v01(
        final_predictions,
        outcomes,
        backbone,
        core,
        top_n=int(cfg.get("top_error_rows", PHASE3A_V01_TOP_ERROR_ROWS)),
    )
    outcome_shift = outcome_shift_validation_to_test_v01(selected_validation, final_predictions, outcomes)
    predictor_shift, categorical_shift = core_predictor_shift_v01(core, assignments)
    subgroup, genre = subgroup_performance_v01(
        final_predictions,
        core,
        min_rows=int(cfg.get("minimum_subgroup_rows", PHASE3A_V01_MIN_SUBGROUP_ROWS)),
    )
    bootstrap = bootstrap_final_primary_metrics_v01(
        final_predictions,
        replicates=int(cfg.get("bootstrap_replicates", PHASE3A_V01_BOOTSTRAP_REPLICATES)),
        seed=int(cfg.get("bootstrap_seed", 750)),
    )
    scope_registry = diagnostic_scope_registry_v01()
    compliance = phase3a_design_compliance_v01(
        final_test_rows=PHASE3A_V01_EXPECTED_TEST_ROWS,
        validation_rows=PHASE3A_V01_EXPECTED_VALIDATION_ROWS,
        core_features=PHASE3A_V01_EXPECTED_CORE_FEATURES,
        bootstrap_replicates=int(cfg.get("bootstrap_replicates", PHASE3A_V01_BOOTSTRAP_REPLICATES)),
    )

    report_dir = ROOT / "reports" / "phase3a"
    report_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase3a_v01_results_timeline.csv": timeline,
        "phase3a_v01_validation_to_test_change.csv": change,
        "phase3a_v01_final_test_metrics.csv": phase2c_scores,
        "phase3a_v01_final_test_per_class_metrics.csv": final_per_class,
        "phase3a_v01_primary_confusion_with_rates.csv": primary_confusion,
        "phase3a_v01_polarization_confusion_with_rates.csv": polarization_confusion,
        "phase3a_v01_primary_confidence_bins.csv": confidence_bins,
        "phase3a_v01_primary_high_confidence_errors.csv": high_conf_errors,
        "phase3a_v01_polarization_probability_bins.csv": polarization_bins,
        "phase3a_v01_regression_residual_summary.csv": residual_summary,
        "phase3a_v01_regression_largest_errors.csv": largest_regression_errors,
        "phase3a_v01_outcome_shift_validation_to_test.csv": outcome_shift,
        "phase3a_v01_core_predictor_shift_validation_to_test.csv": predictor_shift,
        "phase3a_v01_categorical_level_shift_validation_to_test.csv": categorical_shift,
        "phase3a_v01_subgroup_performance.csv": subgroup,
        "phase3a_v01_genre_performance.csv": genre,
        "phase3a_v01_final_metric_bootstrap_ci.csv": bootstrap,
        "phase3a_v01_diagnostic_scope_registry.csv": scope_registry,
    }
    report_paths: list[Path] = []
    for filename, table in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round_report(table), path)
        report_paths.append(path)

    input_hashes = {
        "phase1a_output_hash_manifest_sha256": sha256_file(phase1a_manifest),
        "phase1b_output_hash_manifest_sha256": sha256_file(phase1b_manifest),
        "phase1c_output_hash_manifest_sha256": sha256_file(phase1c_manifest),
        "phase2a_output_hash_manifest_sha256": sha256_file(phase2a_manifest),
        "phase2b_output_hash_manifest_sha256": sha256_file(phase2b_manifest),
        "phase2c_output_hash_manifest_sha256": sha256_file(phase2c_manifest),
        "phase2c_primary_test_consumption_sha256": sha256_file(ROOT / cfg["input_primary_test_consumption"]),
        "phase2b_final_model_specifications_sha256": sha256_file(ROOT / cfg["input_final_model_specifications"]),
    }
    compliance["input_hashes"] = input_hashes
    compliance_path = report_dir / "phase3a_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    report_paths.append(compliance_path)

    score_map = {
        str(row.task_id): {
            "model_id": str(row.model_id),
            "config_id": str(row.config_id),
            "primary_metric": str(row.primary_metric_name),
            "final_test_primary_metric": float(row.primary_metric_value),
        }
        for row in phase2c_scores.itertuples(index=False)
    }
    change_map = {
        str(row.task_id): {
            "validation_primary_metric": float(row.validation_value),
            "final_test_primary_metric": float(row.final_test_value),
            "change_positive_is_better": float(row.change_positive_is_better),
        }
        for row in change.itertuples(index=False)
    }
    bootstrap_map = {
        str(row.task_id): {
            "ci_lower": float(row.percentile_95_ci_lower),
            "ci_upper": float(row.percentile_95_ci_upper),
        }
        for row in bootstrap.itertuples(index=False)
    }
    summary = {
        "phase": "Phase_3A_v0.1_final_results_consolidation_error_analysis_and_interpretive_diagnostics",
        "film_rows_in_provisional_corpus": int(len(core)),
        "validation_rows_analyzed": PHASE3A_V01_EXPECTED_VALIDATION_ROWS,
        "final_test_rows_analyzed": PHASE3A_V01_EXPECTED_TEST_ROWS,
        "core_predictor_features_available_for_diagnostics": PHASE3A_V01_EXPECTED_CORE_FEATURES,
        "primary_test_consumed_before_phase3a": True,
        "primary_model_specifications_changed": False,
        "model_fits_performed": 0,
        "final_results": score_map,
        "validation_to_test_change": change_map,
        "post_primary_bootstrap_95_ci": bootstrap_map,
        "primary_high_confidence_errors_reported": int(len(high_conf_errors)),
        "regression_largest_errors_reported": int(len(largest_regression_errors)),
        "subgroup_metric_rows": int(len(subgroup)),
        "genre_metric_rows": int(len(genre)),
        "predictor_shift_rows": int(len(predictor_shift)),
        "categorical_level_shift_rows": int(len(categorical_shift)),
        "post_primary_subgroup_results_are_exploratory": True,
        "probability_bins_are_diagnostic_not_calibration": True,
        "future_model_changes_must_be_labeled_sensitivity_or_exploratory": True,
        "input_hashes": input_hashes,
        "next_stage": "Phase_3B_interpretive_figures_tables_and_post_primary_sensitivity_plan",
    }
    summary_path = report_dir / "phase3a_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    report_paths.append(summary_path)

    hash_manifest = report_dir / "phase3a_v01_output_hashes.json"
    write_output_hash_manifest(report_paths, hash_manifest, relative_to=ROOT)

    print("PASS — Phase 3A v0.1 final-results consolidation & interpretive diagnostics complete.")
    print(f"Validation rows analyzed: {PHASE3A_V01_EXPECTED_VALIDATION_ROWS:,} (2015-2018 selected frozen families)")
    print(f"Final-test rows analyzed: {PHASE3A_V01_EXPECTED_TEST_ROWS:,} (2019-2023 locked predictions)")
    print(f"Core predictors examined for descriptive shift/subgroups: {PHASE3A_V01_EXPECTED_CORE_FEATURES}")
    print("Frozen final-test primary metrics:")
    for row in phase2c_scores.itertuples(index=False):
        print(f"  {row.task_id}: {row.primary_metric_name}={float(row.primary_metric_value):.6f}")
    print(f"Bootstrap replicates per primary metric: {int(cfg.get('bootstrap_replicates', PHASE3A_V01_BOOTSTRAP_REPLICATES)):,}")
    print(f"Post-primary subgroup rows generated: {len(subgroup):,}")
    print(f"Post-primary genre rows generated: {len(genre):,}")
    print("Model fits performed in Phase 3A: 0")
    print("Hyperparameter/model-family/feature selection performed: NO")
    print("Threshold tuning performed: NO")
    print("Probability calibration fitted: NO")
    print("Primary model specifications changed after final test: NO")
    print("Subgroup and drift diagnostics labeled post-primary exploratory/descriptive: YES")
    print("Future model changes remain sensitivity/exploratory only: YES")


if __name__ == "__main__":
    main()
