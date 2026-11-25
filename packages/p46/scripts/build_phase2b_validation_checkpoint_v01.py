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
from dmc_thesis.phase2b import (
    PHASE2B_V01_CORE_FEATURE_COUNT,
    PHASE2B_V01_EXPECTED_ROWS,
    PHASE2B_V01_EXPECTED_TEST_ROWS,
    PHASE2B_V01_EXPECTED_TRAIN_ROWS,
    PHASE2B_V01_EXPECTED_VALIDATION_ROWS,
    build_phase2b_train_validation_frames_v01,
    final_model_specifications_v01,
    frozen_config_table_v01,
    frozen_phase2a_configs_v01,
    phase2b_design_compliance_v01,
    run_frozen_family_validation_v01,
    select_final_family_on_validation_v01,
    validation_family_summary_v01,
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
    return payload["phase2b"]["validation_checkpoint_v01"]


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
    selected_rel = cfg.get(
        "input_phase2a_selected_configs",
        "reports/phase2a/phase2a_v01_selected_hyperparameters_within_family.csv",
    )
    phase2a_compliance_rel = cfg.get("input_phase2a_compliance", "reports/phase2a/phase2a_v01_design_compliance.json")
    phase2a_summary_rel = cfg.get("input_phase2a_summary", "reports/phase2a/phase2a_v01_summary.json")

    phase1b_manifest = ROOT / phase1b_manifest_rel
    phase1c_manifest = ROOT / phase1c_manifest_rel
    phase2a_manifest = ROOT / phase2a_manifest_rel

    _assert_manifest_input(phase1b_manifest, core_rel, "Phase 1B")
    for rel in [assignments_rel, outcomes_rel, design_freeze_rel]:
        _assert_manifest_input(phase1c_manifest, rel, "Phase 1C")

    # Phase 2B will open the validation set only after proving that every Phase 2A artifact
    # still matches the Phase 2A manifest and that Phase 2A itself never used either holdout.
    verify_output_hash_manifest(phase2a_manifest, relative_to=ROOT)
    for rel in [selected_rel, phase2a_compliance_rel, phase2a_summary_rel]:
        _assert_manifest_input(phase2a_manifest, rel, "Phase 2A")

    freeze_path = ROOT / design_freeze_rel
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not bool(freeze.get("design_frozen")):
        raise ValueError("Phase 2B requires the frozen Phase 1C experimental design")
    phase2a_compliance = json.loads((ROOT / phase2a_compliance_rel).read_text(encoding="utf-8"))
    phase2a_summary = json.loads((ROOT / phase2a_summary_rel).read_text(encoding="utf-8"))
    forbidden_phase2a_flags = {
        "validation_2015_2018_model_performance_computed": phase2a_compliance.get("validation_2015_2018_model_performance_computed"),
        "test_2019_2023_model_performance_computed": phase2a_compliance.get("test_2019_2023_model_performance_computed"),
        "model_family_selected_as_final": phase2a_compliance.get("model_family_selected_as_final"),
    }
    if any(bool(v) for v in forbidden_phase2a_flags.values()):
        raise ValueError(f"Phase 2B found Phase 2A holdout/family-selection contamination: {forbidden_phase2a_flags}")
    if int(phase2a_summary.get("training_rows_used", -1)) != PHASE2B_V01_EXPECTED_TRAIN_ROWS:
        raise ValueError("Phase 2B Phase 2A summary does not preserve the 9,002-row training era")
    if int(phase2a_summary.get("test_2019_2023_rows_used_for_model_performance", -1)) != 0:
        raise ValueError("Phase 2B found final-test usage in the Phase 2A summary")

    core_path = ROOT / core_rel
    assignments_path = ROOT / assignments_rel
    outcomes_path = ROOT / outcomes_rel
    selected_path = ROOT / selected_rel

    core = pd.read_parquet(core_path)
    assignments = pd.read_parquet(assignments_path)
    outcomes = pd.read_parquet(outcomes_path)
    selected_phase2a = pd.read_csv(selected_path)
    assert_phase1a_v01_target_free_columns(core.columns)

    expected_rows = int(cfg.get("expected_film_rows", PHASE2B_V01_EXPECTED_ROWS))
    if len(core) != expected_rows or len(assignments) != expected_rows or len(outcomes) != expected_rows:
        raise ValueError(
            f"Phase 2B expected {expected_rows:,} rows in each frozen handoff; "
            f"core={len(core):,}, assignments={len(assignments):,}, outcomes={len(outcomes):,}."
        )
    split_counts = assignments["split"].value_counts().to_dict()
    expected_train = int(cfg.get("expected_train_rows", PHASE2B_V01_EXPECTED_TRAIN_ROWS))
    expected_validation = int(cfg.get("expected_validation_rows", PHASE2B_V01_EXPECTED_VALIDATION_ROWS))
    expected_test = int(cfg.get("expected_test_rows", PHASE2B_V01_EXPECTED_TEST_ROWS))
    expected_counts = {"train": expected_train, "validation": expected_validation, "test": expected_test}
    if split_counts != expected_counts:
        raise ValueError(f"Phase 2B frozen split counts changed: expected={expected_counts}, observed={split_counts}")

    core_features = [c for c in core.columns if c not in {"film_id", "imdb_id"}]
    expected_core = int(cfg.get("expected_core_predictor_features", PHASE2B_V01_CORE_FEATURE_COUNT))
    if len(core_features) != expected_core:
        raise ValueError(f"Phase 2B expected {expected_core} core predictors; observed {len(core_features)}")

    configs = frozen_phase2a_configs_v01(selected_phase2a)
    frozen_configs = frozen_config_table_v01(configs)
    train, validation = build_phase2b_train_validation_frames_v01(core, assignments, outcomes)
    if len(train) != expected_train or len(validation) != expected_validation:
        raise ValueError(
            f"Phase 2B modeling-frame counts changed: train={len(train):,}, validation={len(validation):,}"
        )

    scores, per_class, predictions, warning_table = run_frozen_family_validation_v01(
        train, validation, core.columns, configs
    )
    if len(scores) != 9:
        raise AssertionError("Phase 2B did not complete exactly nine frozen-family validation fits")

    family_summary = validation_family_summary_v01(scores)
    selection = select_final_family_on_validation_v01(scores)
    final_specs = final_model_specifications_v01(selection)
    compliance = phase2b_design_compliance_v01(
        train_rows=len(train),
        validation_rows=len(validation),
        test_rows_reserved=expected_test,
        scores=scores,
        selection=selection,
    )

    report_dir = ROOT / "reports" / "phase2b"
    report_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase2b_v01_phase2a_frozen_configs.csv": frozen_configs,
        "phase2b_v01_validation_scores.csv": scores,
        "phase2b_v01_validation_per_class_metrics.csv": per_class,
        "phase2b_v01_validation_family_summary.csv": family_summary,
        "phase2b_v01_family_selection.csv": selection,
        "phase2b_v01_training_warnings.csv": warning_table,
    }
    report_paths: list[Path] = []
    for filename, table in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round_report(table), path)
        report_paths.append(path)

    predictions_path = report_dir / "phase2b_v01_validation_predictions.csv.gz"
    write_gzip_csv_deterministic(_round_report(predictions), predictions_path)
    report_paths.append(predictions_path)

    final_specs["input_hashes"] = {
        "phase1b_core_predictor_matrix_v01_parquet_sha256": sha256_file(core_path),
        "phase1c_temporal_split_assignments_v01_parquet_sha256": sha256_file(assignments_path),
        "phase1c_outcomes_v01_parquet_sha256": sha256_file(outcomes_path),
        "phase1c_design_freeze_json_sha256": sha256_file(freeze_path),
        "phase2a_selected_hyperparameters_within_family_csv_sha256": sha256_file(selected_path),
        "phase2a_output_hash_manifest_sha256": sha256_file(phase2a_manifest),
    }
    specs_path = report_dir / "phase2b_v01_final_model_specifications.json"
    write_json_deterministic(final_specs, specs_path)
    report_paths.append(specs_path)

    compliance["input_hashes"] = dict(final_specs["input_hashes"])
    compliance["phase2a_report_manifest_fully_verified_before_validation"] = True
    compliance_path = report_dir / "phase2b_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    report_paths.append(compliance_path)

    selected_map = {
        str(row.task_id): {
            "model_id": str(row.selected_model_id),
            "config_id": str(row.selected_config_id),
            "primary_metric": str(row.primary_metric_name),
            "validation_primary_metric": float(row.validation_primary_metric),
        }
        for row in selection.itertuples(index=False)
    }
    summary = {
        "phase": "Phase_2B_v0.1_frozen_family_validation_checkpoint_on_2015_2018",
        "film_rows_in_provisional_corpus": expected_rows,
        "training_rows_used_for_fit": len(train),
        "training_period": "1970-2014",
        "validation_rows_used_for_family_selection": len(validation),
        "validation_period": "2015-2018",
        "final_test_rows_reserved": expected_test,
        "final_test_period": "2019-2023",
        "final_test_rows_used_for_model_performance": 0,
        "final_test_predictions_generated": 0,
        "core_predictor_features_used": len(core_features),
        "phase2a_frozen_family_configs_evaluated": len(scores),
        "estimator_fits_completed": len(scores),
        "final_model_families_selected": len(selection),
        "selected_models": selected_map,
        "hyperparameter_search_performed": False,
        "secondary_predictors_used": 0,
        "target_encoding_used": False,
        "class_weighting_changed": False,
        "classification_threshold_tuned": False,
        "probability_calibration_performed": False,
        "training_warning_rows": len(warning_table),
        "convergence_warning_rows": int(warning_table.get("is_convergence_warning", pd.Series(dtype=bool)).astype(bool).sum()) if len(warning_table) else 0,
        "experimental_design_changed_after_phase2a_results": False,
        "final_model_specifications_frozen_for_phase2c": True,
        "next_stage": "Phase_2C_one_time_final_evaluation_on_2019_2023",
        "input_hashes": compliance["input_hashes"],
    }
    summary_path = report_dir / "phase2b_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    report_paths.append(summary_path)

    manifest_path = report_dir / "phase2b_v01_output_hashes.json"
    write_output_hash_manifest(report_paths, manifest_path, relative_to=ROOT)

    print("PASS — Phase 2B v0.1 frozen-family validation checkpoint complete.")
    print(f"Training rows used for refit: {len(train):,} (1970-2014)")
    print(f"Validation rows evaluated exactly once per frozen family: {len(validation):,} (2015-2018)")
    print(f"Frozen Phase 2A family configurations evaluated: {len(scores):,}")
    print(f"Estimator fits completed: {len(scores):,}")
    print(f"Final model families frozen for Phase 2C: {len(selection):,}")
    for row in selection.itertuples(index=False):
        print(
            f"  {row.task_id}: {row.selected_model_id} / {row.selected_config_id} "
            f"({row.primary_metric_name}={float(row.validation_primary_metric):.6f})"
        )
    print("Hyperparameter search performed in Phase 2B: NO")
    print("Classification threshold tuning performed: NO")
    print("Probability calibration performed: NO")
    print("Secondary predictor set used: NO")
    print("2019-2023 final-test performance computed: NO")
    print("2019-2023 final-test predictions generated: NO")
    print("Experimental design changed after Phase 2A results: NO")
    print("Final model specifications frozen for Phase 2C: YES")


if __name__ == "__main__":
    main()
