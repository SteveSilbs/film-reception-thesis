from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase1a import assert_phase1a_v01_target_free_columns
from dmc_thesis.phase2c import (
    PHASE2C_V01_CORE_FEATURE_COUNT,
    PHASE2C_V01_EXPECTED_DEVELOPMENT_ROWS,
    PHASE2C_V01_EXPECTED_ROWS,
    PHASE2C_V01_EXPECTED_TEST_ROWS,
    build_phase2c_development_test_frames_v01,
    final_test_confusion_matrices_v01,
    frozen_final_spec_table_v01,
    frozen_phase2b_final_configs_v01,
    phase2c_design_compliance_v01,
    primary_test_consumption_record_v01,
    run_one_time_final_test_v01,
    validation_to_test_comparison_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _cfg() -> dict:
    payload = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return payload["phase2c"]["final_evaluation_v01"]


def _manifest_record(manifest_path: Path, relative_path: str) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {r["path"]: r for r in payload.get("files", [])}
    if relative_path not in records:
        raise ValueError(f"Manifest {manifest_path} does not contain required artifact: {relative_path}")
    return records[relative_path]


def _assert_manifest_input(manifest_path: Path, relative_path: str, stage_label: str) -> None:
    rec = _manifest_record(manifest_path, relative_path)
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    observed_hash = sha256_file(path)
    observed_size = path.stat().st_size
    if observed_hash != rec["sha256"] or observed_size != rec["bytes"]:
        raise ValueError(
            f"{stage_label} integrity mismatch for {relative_path}: "
            f"expected sha256={rec['sha256']} bytes={rec['bytes']}; "
            f"observed sha256={observed_hash} bytes={observed_size}."
        )


def _round_report(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    float_cols = out.select_dtypes(include=["float", "float64", "float32"]).columns
    for col in float_cols:
        out[col] = out[col].round(12)
    return out


def main() -> None:
    cfg = _cfg()

    core_rel = cfg.get("input_core_predictor_matrix", "data/processed/phase1b_core_predictor_matrix_v01.parquet")
    assignments_rel = cfg.get("input_split_assignments", "data/processed/phase1c_temporal_split_assignments_v01.parquet")
    outcomes_rel = cfg.get("input_outcomes", "data/processed/phase1c_outcomes_v01.parquet")
    design_freeze_rel = cfg.get("design_freeze", "reports/phase1c/phase1c_v01_design_freeze.json")
    phase1b_manifest_rel = cfg.get("phase1b_output_hash_manifest", "reports/phase1b/phase1b_v01_output_hashes.json")
    phase1c_manifest_rel = cfg.get("phase1c_output_hash_manifest", "reports/phase1c/phase1c_v01_output_hashes.json")
    phase2a_manifest_rel = cfg.get("phase2a_output_hash_manifest", "reports/phase2a/phase2a_v01_output_hashes.json")
    phase2b_manifest_rel = cfg.get("phase2b_output_hash_manifest", "reports/phase2b/phase2b_v01_output_hashes.json")
    final_specs_rel = cfg.get("input_final_model_specifications", "reports/phase2b/phase2b_v01_final_model_specifications.json")
    phase2b_compliance_rel = cfg.get("input_phase2b_compliance", "reports/phase2b/phase2b_v01_design_compliance.json")
    phase2b_summary_rel = cfg.get("input_phase2b_summary", "reports/phase2b/phase2b_v01_summary.json")

    phase1b_manifest = ROOT / phase1b_manifest_rel
    phase1c_manifest = ROOT / phase1c_manifest_rel
    phase2a_manifest = ROOT / phase2a_manifest_rel
    phase2b_manifest = ROOT / phase2b_manifest_rel

    # Verify all frozen upstream handoffs before the final test is opened.
    _assert_manifest_input(phase1b_manifest, core_rel, "Phase 1B")
    for rel in [assignments_rel, outcomes_rel, design_freeze_rel]:
        _assert_manifest_input(phase1c_manifest, rel, "Phase 1C")
    verify_output_hash_manifest(phase2a_manifest, relative_to=ROOT)
    verify_output_hash_manifest(phase2b_manifest, relative_to=ROOT)
    for rel in [final_specs_rel, phase2b_compliance_rel, phase2b_summary_rel]:
        _assert_manifest_input(phase2b_manifest, rel, "Phase 2B")

    freeze_path = ROOT / design_freeze_rel
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not bool(freeze.get("design_frozen")):
        raise ValueError("Phase 2C requires the frozen Phase 1C experimental design")

    phase2b_compliance = json.loads((ROOT / phase2b_compliance_rel).read_text(encoding="utf-8"))
    phase2b_summary = json.loads((ROOT / phase2b_summary_rel).read_text(encoding="utf-8"))
    if not bool(phase2b_compliance.get("final_model_specifications_frozen_for_phase2c")):
        raise ValueError("Phase 2C requires Phase 2B final model specifications to be frozen")
    contamination = {
        "test_performance": phase2b_compliance.get("test_2019_2023_model_performance_computed"),
        "test_predictions": phase2b_compliance.get("test_2019_2023_predictions_generated"),
        "hyperparameter_search": phase2b_compliance.get("hyperparameter_search_performed"),
        "threshold_tuning": phase2b_compliance.get("classification_threshold_tuned"),
        "calibration": phase2b_compliance.get("probability_calibration_performed"),
    }
    if any(bool(v) for v in contamination.values()):
        raise ValueError(f"Phase 2C found Phase 2B contamination before the final test: {contamination}")
    if int(phase2b_summary.get("final_test_rows_used_for_model_performance", -1)) != 0:
        raise ValueError("Phase 2C found prior final-test performance use in Phase 2B summary")
    if int(phase2b_summary.get("final_test_predictions_generated", -1)) != 0:
        raise ValueError("Phase 2C found prior final-test predictions in Phase 2B summary")

    core_path = ROOT / core_rel
    assignments_path = ROOT / assignments_rel
    outcomes_path = ROOT / outcomes_rel
    final_specs_path = ROOT / final_specs_rel

    core = pd.read_parquet(core_path)
    assignments = pd.read_parquet(assignments_path)
    outcomes = pd.read_parquet(outcomes_path)
    final_specs = json.loads(final_specs_path.read_text(encoding="utf-8"))
    assert_phase1a_v01_target_free_columns(core.columns)

    expected_rows = int(cfg.get("expected_film_rows", PHASE2C_V01_EXPECTED_ROWS))
    if len(core) != expected_rows or len(assignments) != expected_rows or len(outcomes) != expected_rows:
        raise ValueError(
            f"Phase 2C expected {expected_rows:,} rows in each frozen handoff; "
            f"core={len(core):,}, assignments={len(assignments):,}, outcomes={len(outcomes):,}."
        )
    expected_train = int(cfg.get("expected_train_rows", 9002))
    expected_validation = int(cfg.get("expected_validation_rows", 2297))
    expected_test = int(cfg.get("expected_test_rows", PHASE2C_V01_EXPECTED_TEST_ROWS))
    split_counts = assignments["split"].value_counts().to_dict()
    expected_counts = {"train": expected_train, "validation": expected_validation, "test": expected_test}
    if split_counts != expected_counts:
        raise ValueError(f"Phase 2C frozen split counts changed: expected={expected_counts}, observed={split_counts}")

    core_features = [c for c in core.columns if c not in {"film_id", "imdb_id"}]
    expected_core = int(cfg.get("expected_core_predictor_features", PHASE2C_V01_CORE_FEATURE_COUNT))
    if len(core_features) != expected_core:
        raise ValueError(f"Phase 2C expected {expected_core} core predictors; observed {len(core_features)}")

    configs = frozen_phase2b_final_configs_v01(final_specs)
    frozen_specs_table = frozen_final_spec_table_v01(final_specs)
    development, test = build_phase2c_development_test_frames_v01(core, assignments, outcomes)
    expected_development = int(cfg.get("expected_development_rows", PHASE2C_V01_EXPECTED_DEVELOPMENT_ROWS))
    if len(development) != expected_development or len(test) != expected_test:
        raise ValueError(
            f"Phase 2C modeling-frame counts changed: development={len(development):,}, test={len(test):,}"
        )

    # This call is the release's one primary analytic opening of 2019-2023.
    scores, per_class, predictions, warning_table = run_one_time_final_test_v01(
        development, test, core.columns, configs
    )
    if len(scores) != 3:
        raise AssertionError("Phase 2C did not complete exactly three frozen final-model fits")

    confusion = final_test_confusion_matrices_v01(predictions)
    comparison = validation_to_test_comparison_v01(final_specs, scores)
    consumption = primary_test_consumption_record_v01(
        development_rows=len(development), test_rows=len(test), scores=scores
    )
    compliance = phase2c_design_compliance_v01(
        development_rows=len(development),
        test_rows=len(test),
        scores=scores,
        warnings_table=warning_table,
    )

    report_dir = ROOT / "reports" / "phase2c"
    report_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase2c_v01_frozen_final_specifications.csv": frozen_specs_table,
        "phase2c_v01_final_test_scores.csv": scores,
        "phase2c_v01_final_test_per_class_metrics.csv": per_class,
        "phase2c_v01_final_test_confusion_matrices.csv": confusion,
        "phase2c_v01_validation_to_test_comparison.csv": comparison,
        "phase2c_v01_training_warnings.csv": warning_table,
    }
    report_paths: list[Path] = []
    for filename, table in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round_report(table), path)
        report_paths.append(path)

    predictions_path = report_dir / "phase2c_v01_final_test_predictions.csv.gz"
    write_gzip_csv_deterministic(_round_report(predictions), predictions_path)
    report_paths.append(predictions_path)

    input_hashes = {
        "phase1b_core_predictor_matrix_v01_parquet_sha256": sha256_file(core_path),
        "phase1c_temporal_split_assignments_v01_parquet_sha256": sha256_file(assignments_path),
        "phase1c_outcomes_v01_parquet_sha256": sha256_file(outcomes_path),
        "phase1c_design_freeze_json_sha256": sha256_file(freeze_path),
        "phase2a_output_hash_manifest_sha256": sha256_file(phase2a_manifest),
        "phase2b_output_hash_manifest_sha256": sha256_file(phase2b_manifest),
        "phase2b_final_model_specifications_json_sha256": sha256_file(final_specs_path),
    }
    consumption["input_hashes"] = input_hashes
    compliance["input_hashes"] = input_hashes

    consumption_path = report_dir / "phase2c_v01_primary_test_consumption.json"
    compliance_path = report_dir / "phase2c_v01_design_compliance.json"
    write_json_deterministic(consumption, consumption_path)
    write_json_deterministic(compliance, compliance_path)
    report_paths.extend([consumption_path, compliance_path])

    selected_metrics = {
        str(row.task_id): {
            "model_id": str(row.model_id),
            "config_id": str(row.config_id),
            "primary_metric": str(row.primary_metric_name),
            "final_test_primary_metric": float(row.primary_metric_value),
        }
        for row in scores.itertuples(index=False)
    }
    summary = {
        "phase": "Phase_2C_v0.1_one_time_final_evaluation_on_2019_2023",
        "film_rows_in_provisional_corpus": int(len(core)),
        "development_rows_used_for_refit": int(len(development)),
        "development_years": "1970-2018",
        "final_test_rows_used": int(len(test)),
        "final_test_years": "2019-2023",
        "core_predictor_features_used": int(len(core_features)),
        "frozen_final_model_fits_completed": int(len(scores)),
        "selected_model_specifications": selected_metrics,
        "hyperparameter_search_performed": False,
        "feature_selection_performed": False,
        "classification_threshold_tuned": False,
        "probability_calibration_performed": False,
        "model_family_selection_performed": False,
        "secondary_predictors_used": 0,
        "target_encoding_used": False,
        "phase0b_scope_rows_reclassified": 0,
        "training_warning_rows": int(len(warning_table)),
        "primary_test_consumed": True,
        "primary_model_specifications_locked_after_final_test": True,
        "post_primary_changes_must_be_sensitivity_or_exploratory": True,
        "input_hashes": input_hashes,
        "next_stage": "Phase_3_interpretation_error_analysis_and_predeclared_sensitivity_work_after_primary_test",
    }
    summary_path = report_dir / "phase2c_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    report_paths.append(summary_path)

    hash_manifest = report_dir / "phase2c_v01_output_hashes.json"
    write_output_hash_manifest(report_paths, hash_manifest, relative_to=ROOT)

    print("PASS — Phase 2C v0.1 one-time final evaluation complete.")
    print(f"Development rows used for final refit: {len(development):,} (1970-2018)")
    print(f"Final-test rows evaluated: {len(test):,} (2019-2023)")
    print(f"Frozen final model specifications evaluated: {len(scores)}")
    print(f"Estimator fits completed: {len(scores)}")
    for row in scores.itertuples(index=False):
        print(
            f"{row.task_id}: {row.model_id} / {row.config_id} "
            f"({row.primary_metric_name}={float(row.primary_metric_value):.6f})"
        )
    print("Hyperparameter search performed in Phase 2C: NO")
    print("Feature selection performed in Phase 2C: NO")
    print("Classification threshold tuning performed: NO")
    print("Probability calibration performed: NO")
    print("Model-family selection performed in Phase 2C: NO")
    print("Secondary predictor set used: NO")
    print("Experimental design changed after Phase 2B: NO")
    print("2019-2023 primary final test consumed: YES")
    print("Primary model specifications remain locked after test: YES")
    print("Future model changes must be labeled sensitivity/exploratory: YES")


if __name__ == "__main__":
    main()
