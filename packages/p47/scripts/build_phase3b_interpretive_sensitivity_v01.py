from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase3a import selected_validation_predictions_v01, validate_final_test_predictions_v01
from dmc_thesis.phase3b import (
    PHASE3B_V01_EXPECTED_CORE_FEATURES,
    PHASE3B_V01_EXPECTED_ROWS,
    PHASE3B_V01_EXPECTED_TEST_ROWS,
    PHASE3B_V01_EXPECTED_VALIDATION_ROWS,
    PHASE3B_V01_PERMUTATION_REPEATS,
    PHASE3B_V01_POST_PRIMARY_MODEL_FITS,
    generate_phase3b_figures_v01,
    key_drift_table_v01,
    permutation_importance_stability_v01,
    permutation_importance_v01,
    phase3b_design_compliance_v01,
    primary_results_table_v01,
    review_support_sensitivity_v01,
    run_gap_threshold_sensitivity_v01,
    sensitivity_registry_v01,
    top_error_review_support_enrichment_v01,
    validate_post_primary_handoff_v01,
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
    return payload["phase3b"]["interpretive_sensitivity_v01"]


def _read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _round(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(12)
    return out


def main() -> None:
    cfg = _cfg()

    manifests = [
        ROOT / cfg["phase0_output_hash_manifest"],
        ROOT / cfg["phase1b_output_hash_manifest"],
        ROOT / cfg["phase1c_output_hash_manifest"],
        ROOT / cfg["phase2a_output_hash_manifest"],
        ROOT / cfg["phase2b_output_hash_manifest"],
        ROOT / cfg["phase2c_output_hash_manifest"],
        ROOT / cfg["phase3a_output_hash_manifest"],
    ]
    for manifest in manifests:
        verify_output_hash_manifest(manifest, relative_to=ROOT)

    consumption = _read_json(cfg["input_primary_test_consumption"])
    phase2c_compliance = _read_json(cfg["input_phase2c_compliance"])
    phase3a_compliance = _read_json(cfg["input_phase3a_compliance"])
    final_specs = _read_json(cfg["input_final_model_specifications"])
    validate_post_primary_handoff_v01(consumption, phase2c_compliance, phase3a_compliance)

    core = pd.read_parquet(ROOT / cfg["input_core_predictor_matrix"])
    assignments = pd.read_parquet(ROOT / cfg["input_split_assignments"])
    outcomes = pd.read_parquet(ROOT / cfg["input_outcomes"])
    phase0 = pd.read_parquet(ROOT / cfg["input_phase0_candidate_cohort"])
    phase2b_scores = pd.read_csv(ROOT / cfg["input_phase2b_validation_scores"])
    phase2b_predictions = pd.read_csv(ROOT / cfg["input_phase2b_validation_predictions"], compression="gzip")
    phase2c_scores = pd.read_csv(ROOT / cfg["input_phase2c_final_scores"])
    phase2c_predictions = pd.read_csv(ROOT / cfg["input_phase2c_final_predictions"], compression="gzip")

    if len(core) != int(cfg.get("expected_film_rows", PHASE3B_V01_EXPECTED_ROWS)):
        raise ValueError("Phase 3B core corpus row count changed")
    if len([c for c in core.columns if c not in {"film_id", "imdb_id"}]) != int(
        cfg.get("expected_core_predictor_features", PHASE3B_V01_EXPECTED_CORE_FEATURES)
    ):
        raise ValueError("Phase 3B core feature count changed")

    selected_validation = selected_validation_predictions_v01(phase2b_predictions, final_specs)
    final_predictions = validate_final_test_predictions_v01(phase2c_predictions, final_specs)
    if len(selected_validation) != PHASE3B_V01_EXPECTED_VALIDATION_ROWS * 3:
        raise ValueError("Phase 3B selected validation prediction count changed")
    if len(final_predictions) != PHASE3B_V01_EXPECTED_TEST_ROWS * 3:
        raise ValueError("Phase 3B final prediction count changed")

    # Existing Phase 3A reports are the only source for primary descriptive figures/tables.
    p3a = ROOT / "reports" / "phase3a"
    timeline = pd.read_csv(p3a / "phase3a_v01_results_timeline.csv")
    bootstrap = pd.read_csv(p3a / "phase3a_v01_final_metric_bootstrap_ci.csv")
    per_class = pd.read_csv(p3a / "phase3a_v01_final_test_per_class_metrics.csv")
    primary_confusion = pd.read_csv(p3a / "phase3a_v01_primary_confusion_with_rates.csv")
    outcome_shift = pd.read_csv(p3a / "phase3a_v01_outcome_shift_validation_to_test.csv")
    predictor_shift = pd.read_csv(p3a / "phase3a_v01_core_predictor_shift_validation_to_test.csv")
    categorical_shift = pd.read_csv(p3a / "phase3a_v01_categorical_level_shift_validation_to_test.csv")
    residual_summary = pd.read_csv(p3a / "phase3a_v01_regression_residual_summary.csv")
    confidence_bins = pd.read_csv(p3a / "phase3a_v01_primary_confidence_bins.csv")
    polarization_bins = pd.read_csv(p3a / "phase3a_v01_polarization_probability_bins.csv")
    high_conf_errors = pd.read_csv(p3a / "phase3a_v01_primary_high_confidence_errors.csv")
    largest_regression_errors = pd.read_csv(p3a / "phase3a_v01_regression_largest_errors.csv")

    result_table = primary_results_table_v01(timeline, bootstrap)
    drift_table = key_drift_table_v01(outcome_shift, predictor_shift, categorical_shift)

    threshold_scores, threshold_per_class, threshold_warnings = run_gap_threshold_sensitivity_v01(
        core,
        assignments,
        outcomes,
        final_specs,
        phase2b_scores,
        phase2c_scores,
        sensitivity_thresholds=cfg.get("gap_threshold_sensitivity_points", [5, 15]),
    )

    review_sensitivity, review_bands = review_support_sensitivity_v01(
        phase0,
        selected_validation,
        final_predictions,
        thresholds=cfg.get("critic_review_support_min_counts", [5, 10, 20, 40]),
    )
    error_support = top_error_review_support_enrichment_v01(
        phase0,
        high_conf_errors,
        largest_regression_errors,
        final_predictions,
    )

    importance, interpretive_refits = permutation_importance_v01(
        core,
        assignments,
        outcomes,
        final_specs,
        phase2b_scores,
        phase2c_scores,
        repeats=int(cfg.get("permutation_repeats", PHASE3B_V01_PERMUTATION_REPEATS)),
        seed=int(cfg.get("random_seed", 750)),
    )
    importance_stability = permutation_importance_stability_v01(importance)
    registry = sensitivity_registry_v01()

    report_dir = ROOT / "reports" / "phase3b"
    figure_dir = ROOT / "reports" / "figures" / "phase3b"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase3b_v01_primary_results_table.csv": result_table,
        "phase3b_v01_key_drift_table.csv": drift_table,
        "phase3b_v01_gap_threshold_sensitivity_scores.csv": threshold_scores,
        "phase3b_v01_gap_threshold_sensitivity_per_class.csv": threshold_per_class,
        "phase3b_v01_gap_threshold_sensitivity_warnings.csv": threshold_warnings,
        "phase3b_v01_review_support_sensitivity.csv": review_sensitivity,
        "phase3b_v01_review_support_band_performance.csv": review_bands,
        "phase3b_v01_top_error_review_support_enrichment.csv": error_support,
        "phase3b_v01_permutation_importance.csv": importance,
        "phase3b_v01_permutation_importance_stability.csv": importance_stability,
        "phase3b_v01_interpretive_refit_reproduction.csv": interpretive_refits,
        "phase3b_v01_sensitivity_registry.csv": registry,
    }
    output_paths: list[Path] = []
    for filename, frame in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round(frame), path)
        output_paths.append(path)

    figure_paths = generate_phase3b_figures_v01(
        figure_dir=figure_dir,
        timeline=timeline,
        per_class=per_class,
        primary_confusion=primary_confusion,
        outcome_shift=outcome_shift,
        categorical_shift=categorical_shift,
        residual_summary=residual_summary,
        confidence_bins=confidence_bins,
        polarization_bins=polarization_bins,
        threshold_sensitivity=threshold_scores,
        permutation_importance=importance,
    )
    output_paths.extend(figure_paths)

    figure_records = []
    stems = sorted({p.stem for p in figure_paths})
    for i, stem in enumerate(stems, start=1):
        figure_records.append({
            "figure_number": i,
            "figure_stem": stem,
            "png_path": f"reports/figures/phase3b/{stem}.png",
            "svg_path": f"reports/figures/phase3b/{stem}.svg",
            "status": "publication_oriented_post_primary",
            "primary_result_redefinition_allowed": False,
        })
    figure_registry = pd.DataFrame(figure_records)
    figure_registry_path = report_dir / "phase3b_v01_figure_registry.csv"
    write_csv_deterministic(figure_registry, figure_registry_path)
    output_paths.append(figure_registry_path)

    compliance = phase3b_design_compliance_v01(
        sensitivity_model_fits=4,
        interpretive_model_fits=6,
        permutation_repeats=int(cfg.get("permutation_repeats", PHASE3B_V01_PERMUTATION_REPEATS)),
        figure_count=len(figure_paths) // 2,
    )
    if compliance["post_primary_model_fits_total"] != PHASE3B_V01_POST_PRIMARY_MODEL_FITS:
        raise AssertionError("Phase 3B model-fit accounting changed")
    compliance["input_hashes"] = {
        "phase0_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase0_output_hash_manifest"]),
        "phase1b_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase1b_output_hash_manifest"]),
        "phase1c_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase1c_output_hash_manifest"]),
        "phase2a_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase2a_output_hash_manifest"]),
        "phase2b_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase2b_output_hash_manifest"]),
        "phase2c_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase2c_output_hash_manifest"]),
        "phase3a_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase3a_output_hash_manifest"]),
        "phase2b_final_model_specifications_sha256": sha256_file(ROOT / cfg["input_final_model_specifications"]),
        "phase2c_primary_test_consumption_sha256": sha256_file(ROOT / cfg["input_primary_test_consumption"]),
    }
    compliance_path = report_dir / "phase3b_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    output_paths.append(compliance_path)

    # Compact machine-readable summary; no thesis prose is generated.
    t_final = threshold_scores.loc[threshold_scores["period"].eq("final_test_2019_2023")].set_index("threshold_points")
    primary_importance = importance.loc[
        importance["task_id"].eq("primary_gap_direction_t10")
        & importance["period"].eq("final_test_2019_2023")
    ].nsmallest(10, "rank_within_period_task")
    summary = {
        "phase": "Phase_3B_v0.1_interpretive_figures_tables_and_post_primary_sensitivity",
        "primary_phase2c_result_remains_authoritative": True,
        "post_primary_model_fits_total": PHASE3B_V01_POST_PRIMARY_MODEL_FITS,
        "sensitivity_model_fits": 4,
        "interpretive_exact_refits": 6,
        "publication_figures": len(figure_paths) // 2,
        "gap_threshold_sensitivity_final_test_macro_f1": {
            str(int(t)): float(t_final.loc[t, "macro_f1"]) for t in sorted(t_final.index)
        },
        "top_primary_final_test_permutation_features": primary_importance["feature"].astype(str).tolist(),
        "critic_review_support_is_predictor": False,
        "audience_rating_count_available": False,
        "future_calibration_or_threshold_adjustment_status": "separately_versioned_post_primary_sensitivity_only",
        "future_scope_correction_status": "versioned_reproducibility_sensitivity_only",
        "input_hashes": compliance["input_hashes"],
        "next_stage": "Phase_3C_optional_post_primary_calibration_expanded_predictor_or_scope_sensitivities_then_final_reporting",
    }
    summary_path = report_dir / "phase3b_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    output_paths.append(summary_path)

    hash_manifest = report_dir / "phase3b_v01_output_hashes.json"
    write_output_hash_manifest(output_paths, hash_manifest, relative_to=ROOT)

    print("PASS — Phase 3B v0.1 interpretive figures/tables & post-primary sensitivity complete.")
    print(f"Frozen corpus rows preserved: {len(core):,}")
    print("Official Phase 2C primary results changed: NO")
    print("Predeclared gap-threshold sensitivities executed: T=5 and T=15")
    print("Gap-threshold hyperparameter retuning performed: NO")
    print("Critic-review support used as predictor: NO — reliability filters/diagnostics only")
    print("Audience-rating count available for symmetric reliability sensitivity: NO")
    print(f"Permutation-importance repeats per feature/era/task: {int(cfg.get('permutation_repeats', PHASE3B_V01_PERMUTATION_REPEATS))}")
    print("Exact frozen-specification interpretive refits: 6")
    print("Target-threshold sensitivity fits: 4")
    print(f"Total post-primary estimator fits in Phase 3B: {PHASE3B_V01_POST_PRIMARY_MODEL_FITS}")
    print(f"Publication figures generated: {len(figure_paths) // 2} (PNG + SVG each)")
    print("Probability calibration fitted: NO")
    print("Classification threshold tuning performed: NO")
    print("Model-family/hyperparameter/feature selection performed: NO")
    print("All model-based Phase 3B results labeled post-primary interpretive/sensitivity: YES")


if __name__ == "__main__":
    main()
