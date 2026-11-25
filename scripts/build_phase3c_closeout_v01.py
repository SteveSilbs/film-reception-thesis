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
from dmc_thesis.phase3c import (
    PHASE3C_V01_CALIBRATION_BINS,
    PHASE3C_V01_EXPECTED_TEST_ROWS,
    PHASE3C_V01_EXPECTED_VALIDATION_ROWS,
    PHASE3C_V01_THRESHOLD_GRID,
    generate_phase3c_figures_v01,
    phase3c_closeout_registry_v01,
    phase3c_design_compliance_v01,
    probability_calibration_analysis_v01,
    select_polarization_threshold_v01,
    threshold_transport_analysis_v01,
    validate_phase3c_handoff_v01,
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
    return payload["phase3c"]["closeout_v01"]


def _read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _round(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.select_dtypes(include=["float", "float64", "float32"]).columns:
        out[col] = out[col].round(12)
    return out



def _json_safe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        clean: dict[str, object] = {}
        for key, value in row.items():
            if pd.isna(value):
                clean[key] = None
            elif isinstance(value, (bool, str, int, float)):
                clean[key] = value
            elif hasattr(value, "item"):
                clean[key] = value.item()
            else:
                clean[key] = value
        records.append(clean)
    return records


def _baseline_probability_integrity(
    calibration_metrics: pd.DataFrame,
    phase2b_scores: pd.DataFrame,
    phase2c_scores: pd.DataFrame,
    final_specs: dict,
) -> None:
    """Ensure Phase 3C starts from the same locked probability metrics already recorded upstream."""
    final_models = final_specs["selected_specifications"]
    checks = [
        ("validation_2015_2018", phase2b_scores, "validation_2015_2018_primary_metric"),
        ("final_test_2019_2023", phase2c_scores, "final_test_2019_2023_primary_metric"),
    ]
    # Primary log loss and polarization log loss/Brier are checked where present in upstream tables.
    for period, scores, _ in checks:
        for task_id, metric_column in [
            ("primary_gap_direction_t10", "multiclass_log_loss"),
            ("secondary_polarization_binary", "log_loss"),
            ("secondary_polarization_binary", "brier_score"),
        ]:
            spec = final_models[task_id]
            upstream = scores.loc[
                scores["task_id"].astype(str).eq(task_id)
                & scores["model_id"].astype(str).eq(str(spec["model_id"]))
                & scores["config_id"].astype(str).eq(str(spec["config_id"]))
            ]
            if len(upstream) != 1 or metric_column not in upstream.columns or pd.isna(upstream.iloc[0][metric_column]):
                continue
            phase3c_metric = "brier_score" if metric_column == "brier_score" else "log_loss"
            observed = calibration_metrics.loc[
                calibration_metrics["period"].eq(period)
                & calibration_metrics["task_id"].eq(task_id)
                & calibration_metrics["probability_state"].eq("uncalibrated_frozen"),
                phase3c_metric,
            ]
            if len(observed) != 1:
                raise AssertionError(f"Phase 3C baseline metric row missing for {period} {task_id} {phase3c_metric}")
            expected = float(upstream.iloc[0][metric_column])
            actual = float(observed.iloc[0])
            if abs(expected - actual) > 1e-10:
                raise AssertionError(
                    f"Phase 3C frozen probability metric mismatch for {period} {task_id} {metric_column}: "
                    f"expected {expected}, observed {actual}"
                )


def main() -> None:
    cfg = _cfg()

    for relative in [
        cfg["phase2b_output_hash_manifest"],
        cfg["phase2c_output_hash_manifest"],
        cfg["phase3a_output_hash_manifest"],
        cfg["phase3b_output_hash_manifest"],
    ]:
        verify_output_hash_manifest(ROOT / relative, relative_to=ROOT)

    consumption = _read_json(cfg["input_primary_test_consumption"])
    phase3b_compliance = _read_json(cfg["input_phase3b_compliance"])
    final_specs = _read_json(cfg["input_final_model_specifications"])
    validate_phase3c_handoff_v01(consumption, phase3b_compliance)

    phase2b_predictions = pd.read_csv(ROOT / cfg["input_phase2b_validation_predictions"], compression="gzip")
    phase2c_predictions = pd.read_csv(ROOT / cfg["input_phase2c_final_predictions"], compression="gzip")
    phase2b_scores = pd.read_csv(ROOT / cfg["input_phase2b_validation_scores"])
    phase2c_scores = pd.read_csv(ROOT / cfg["input_phase2c_final_scores"])

    selected_validation = selected_validation_predictions_v01(phase2b_predictions, final_specs)
    final_predictions = validate_final_test_predictions_v01(phase2c_predictions, final_specs)
    if len(selected_validation) != int(cfg.get("expected_validation_rows", PHASE3C_V01_EXPECTED_VALIDATION_ROWS)) * 3:
        raise ValueError("Phase 3C selected validation prediction count changed")
    if len(final_predictions) != int(cfg.get("expected_final_test_rows", PHASE3C_V01_EXPECTED_TEST_ROWS)) * 3:
        raise ValueError("Phase 3C final prediction count changed")

    parameters, calibration_metrics, primary_bins, polarization_bins = probability_calibration_analysis_v01(
        selected_validation,
        final_predictions,
        bins=int(cfg.get("calibration_bins", PHASE3C_V01_CALIBRATION_BINS)),
    )
    _baseline_probability_integrity(calibration_metrics, phase2b_scores, phase2c_scores, final_specs)

    grid = cfg.get("polarization_threshold_grid", list(PHASE3C_V01_THRESHOLD_GRID))
    selected_threshold, threshold_curve = select_polarization_threshold_v01(selected_validation, grid=grid)
    threshold_transport = threshold_transport_analysis_v01(selected_validation, final_predictions, selected_threshold)

    # Integrity: locked default final balanced accuracy must still match Phase 2C exactly.
    official = phase2c_scores.loc[phase2c_scores["task_id"].eq("secondary_polarization_binary"), "balanced_accuracy"]
    if len(official) != 1:
        raise ValueError("Phase 3C expected exactly one locked Phase 2C polarization score")
    default_final = threshold_transport.loc[
        threshold_transport["period"].eq("final_test_2019_2023")
        & threshold_transport["threshold_policy"].eq("locked_default_0.5"),
        "balanced_accuracy",
    ]
    if len(default_final) != 1 or abs(float(default_final.iloc[0]) - float(official.iloc[0])) > 1e-12:
        raise AssertionError("Phase 3C default-threshold reconstruction does not reproduce locked Phase 2C balanced accuracy")

    registry = phase3c_closeout_registry_v01()
    compliance = phase3c_design_compliance_v01(selected_threshold=selected_threshold)
    compliance["input_hashes"] = {
        "phase2b_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase2b_output_hash_manifest"]),
        "phase2c_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase2c_output_hash_manifest"]),
        "phase3a_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase3a_output_hash_manifest"]),
        "phase3b_output_hash_manifest_sha256": sha256_file(ROOT / cfg["phase3b_output_hash_manifest"]),
        "phase2b_final_model_specifications_sha256": sha256_file(ROOT / cfg["input_final_model_specifications"]),
        "phase2c_primary_test_consumption_sha256": sha256_file(ROOT / cfg["input_primary_test_consumption"]),
    }

    report_dir = ROOT / "reports" / "phase3c"
    figure_dir = ROOT / "reports" / "figures" / "phase3c"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase3c_v01_calibration_parameters.csv": parameters,
        "phase3c_v01_probability_calibration_metrics.csv": calibration_metrics,
        "phase3c_v01_primary_reliability_bins.csv": primary_bins,
        "phase3c_v01_polarization_reliability_bins.csv": polarization_bins,
        "phase3c_v01_polarization_threshold_validation_curve.csv": threshold_curve,
        "phase3c_v01_polarization_threshold_transport.csv": threshold_transport,
        "phase3c_v01_closeout_registry.csv": registry,
    }
    output_paths: list[Path] = []
    for filename, frame in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round(frame), path)
        output_paths.append(path)

    figure_paths = generate_phase3c_figures_v01(
        figure_dir,
        primary_bins,
        polarization_bins,
        threshold_curve,
        threshold_transport,
    )
    output_paths.extend(figure_paths)

    figure_records = []
    stems = sorted({p.stem for p in figure_paths})
    for i, stem in enumerate(stems, start=1):
        figure_records.append({
            "figure_number": i,
            "figure_stem": stem,
            "png_path": f"reports/figures/phase3c/{stem}.png",
            "svg_path": f"reports/figures/phase3c/{stem}.svg",
            "status": "post_primary_closeout_sensitivity",
            "primary_result_redefinition_allowed": False,
        })
    figure_registry = pd.DataFrame(figure_records)
    figure_registry_path = report_dir / "phase3c_v01_figure_registry.csv"
    write_csv_deterministic(figure_registry, figure_registry_path)
    output_paths.append(figure_registry_path)

    compliance_path = report_dir / "phase3c_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    output_paths.append(compliance_path)

    final_cal = calibration_metrics.loc[calibration_metrics["period"].eq("final_test_2019_2023")].copy()
    final_threshold = threshold_transport.loc[threshold_transport["period"].eq("final_test_2019_2023")].copy()
    summary = {
        "phase": "Phase_3C_v0.1_post_primary_probability_and_decision_closeout",
        "official_phase2c_results_remain_authoritative": True,
        "estimator_model_refits": 0,
        "validation_fitted_probability_transformations": 2,
        "polarization_selected_threshold": float(selected_threshold),
        "polarization_threshold_selected_on": "2015-2018_validation_balanced_accuracy_only",
        "final_test_used_for_any_parameter_selection": False,
        "primary_temperature": float(parameters.loc[parameters["task_id"].eq("primary_gap_direction_t10"), "parameter_1_value"].iloc[0]),
        "polarization_recalibration_intercept": float(parameters.loc[parameters["task_id"].eq("secondary_polarization_binary"), "parameter_1_value"].iloc[0]),
        "polarization_recalibration_slope": float(parameters.loc[parameters["task_id"].eq("secondary_polarization_binary"), "parameter_2_value"].iloc[0]),
        "final_test_probability_metrics": _json_safe_records(final_cal),
        "final_test_threshold_comparison": _json_safe_records(final_threshold),
        "modeling_development_status_after_phase3c": "closed",
        "next_stage": "final_reporting_and_separate_versioned_population_reproducibility_analysis_only_if_scope_adjudication_is_completed",
        "input_hashes": compliance["input_hashes"],
    }
    summary_path = report_dir / "phase3c_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    output_paths.append(summary_path)

    manifest = report_dir / "phase3c_v01_output_hashes.json"
    write_output_hash_manifest(output_paths, manifest, relative_to=ROOT)

    final_default = final_threshold.loc[final_threshold["threshold_policy"].eq("locked_default_0.5")].iloc[0]
    final_selected = final_threshold.loc[final_threshold["threshold_policy"].eq("validation_selected_transport")].iloc[0]

    print("PASS — Phase 3C v0.1 post-primary probability/decision closeout complete.")
    print("Official Phase 2C primary/final-test results changed: NO")
    print("Estimator model refits performed: 0")
    print("Probability transformations fitted on validation only: 2")
    print("Calibration-method search performed: NO")
    print("Final test used for calibration parameter fitting: NO")
    print("Polarization threshold selected using: 2015-2018 validation balanced accuracy only")
    print(f"Validation-selected polarization threshold: {selected_threshold:.2f}")
    print("Final-test threshold curve/search performed: NO")
    print("Final test used for threshold selection: NO")
    print(f"Locked final-test polarization BA at 0.50: {float(final_default['balanced_accuracy']):.6f}")
    print(f"Post-primary transported-threshold final-test BA: {float(final_selected['balanced_accuracy']):.6f}")
    print(f"Post-primary transported-threshold polarized recall: {float(final_selected['recall_polarized']):.6f}")
    print("Hyperparameter/model-family/feature/class-weight search performed: NO")
    print("Additional model development after Phase 3C: CLOSED")
    print("Any future scope-corrected rerun: separate versioned reproducibility analysis only")


if __name__ == "__main__":
    main()
