from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase1c import INNER_TEMPORAL_FOLDS
from dmc_thesis.phase2a import (
    PHASE2A_V01_CORE_FEATURE_COUNT,
    PHASE2A_V01_EXPECTED_ROWS,
    PHASE2A_V01_EXPECTED_TRAIN_ROWS,
    aggregate_inner_validation_v01,
    build_phase2a_training_frame_v01,
    core_feature_roles_v01,
    model_config_registry_v01,
    phase2a_design_compliance_v01,
    run_inner_temporal_validation_v01,
    select_hyperparameters_within_family_v01,
    selected_family_summary_v01,
)
from dmc_thesis.phase1a import assert_phase1a_v01_target_free_columns
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _cfg() -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return cfg.get("phase2a", {}).get("inner_validation_v01", {})


def _manifest_record(manifest_path: Path, relative_path: str) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {str(r["path"]): r for r in payload.get("files", [])}
    if relative_path not in records:
        raise ValueError(f"Input manifest does not contain required artifact: {relative_path}")
    return records[relative_path]


def _assert_manifest_input(manifest_path: Path, relative_path: str, stage_label: str) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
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
    phase1c_manifest_rel = cfg.get("phase1c_output_hash_manifest", "reports/phase1c/phase1c_v01_output_hashes.json")
    design_freeze_rel = cfg.get("design_freeze", "reports/phase1c/phase1c_v01_design_freeze.json")

    phase1c_manifest = ROOT / phase1c_manifest_rel
    for rel in [assignments_rel, outcomes_rel, design_freeze_rel]:
        _assert_manifest_input(phase1c_manifest, rel, "Phase 1C")

    # The core matrix itself is a Phase 1B artifact but its exact hash is also captured inside
    # the Phase 1C design freeze. Verify both the Phase 1B manifest and the Phase 1C freeze hash.
    phase1b_manifest_rel = cfg.get("phase1b_output_hash_manifest", "reports/phase1b/phase1b_v01_output_hashes.json")
    phase1b_manifest = ROOT / phase1b_manifest_rel
    _assert_manifest_input(phase1b_manifest, core_rel, "Phase 1B")

    core_path = ROOT / core_rel
    assignments_path = ROOT / assignments_rel
    outcomes_path = ROOT / outcomes_rel
    freeze_path = ROOT / design_freeze_rel
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if not bool(freeze.get("design_frozen")):
        raise ValueError("Phase 2A requires a frozen Phase 1C experimental design")
    if freeze.get("test_set_policy") is None:
        raise ValueError("Phase 2A Phase 1C freeze is missing the test-set policy")
    frozen_core_hash = freeze.get("input_hashes", {}).get("phase1b_core_predictor_matrix_v01_parquet_sha256")
    if frozen_core_hash != sha256_file(core_path):
        raise ValueError("Phase 2A core predictor matrix does not match the Phase 1C frozen-design hash")

    core = pd.read_parquet(core_path)
    assignments = pd.read_parquet(assignments_path)
    outcomes = pd.read_parquet(outcomes_path)
    assert_phase1a_v01_target_free_columns(core.columns)

    expected_rows = int(cfg.get("expected_film_rows", PHASE2A_V01_EXPECTED_ROWS))
    if len(core) != expected_rows or len(assignments) != expected_rows or len(outcomes) != expected_rows:
        raise ValueError(
            f"Phase 2A expected {expected_rows:,} rows in each frozen handoff; "
            f"core={len(core):,}, assignments={len(assignments):,}, outcomes={len(outcomes):,}."
        )
    core_features = [c for c in core.columns if c not in {"film_id", "imdb_id"}]
    expected_core = int(cfg.get("expected_core_predictor_features", PHASE2A_V01_CORE_FEATURE_COUNT))
    if len(core_features) != expected_core:
        raise ValueError(f"Phase 2A expected {expected_core} core predictors; observed {len(core_features)}")

    training = build_phase2a_training_frame_v01(core, assignments, outcomes)
    expected_train = int(cfg.get("expected_train_rows", PHASE2A_V01_EXPECTED_TRAIN_ROWS))
    if len(training) != expected_train:
        raise ValueError(f"Phase 2A expected {expected_train:,} frozen training rows; observed {len(training):,}")

    fold_scores, per_class, warning_table = run_inner_temporal_validation_v01(
        training, core.columns
    )
    aggregate = aggregate_inner_validation_v01(fold_scores)
    selected = select_hyperparameters_within_family_v01(aggregate)
    family_summary = selected_family_summary_v01(selected)
    config_registry = model_config_registry_v01()
    roles = core_feature_roles_v01(core.columns)
    role_rows = [
        {"feature": feature, "preprocessing_role": role}
        for role in ["numeric", "binary", "categorical"]
        for feature in roles[role]
    ]
    role_table = pd.DataFrame(role_rows).sort_values(["preprocessing_role", "feature"], kind="stable")
    fold_table = pd.DataFrame(list(INNER_TEMPORAL_FOLDS))

    compliance = phase2a_design_compliance_v01(
        training_rows=len(training),
        core_feature_count=len(core_features),
        fold_scores=fold_scores,
    )
    if compliance["maximum_inner_evaluation_year"] != 2014:
        raise ValueError("Phase 2A inner evaluation escaped the frozen 1970-2014 development era")
    if compliance["validation_2015_2018_model_performance_computed"]:
        raise AssertionError("Phase 2A must not evaluate the 2015-2018 validation period")
    if compliance["test_2019_2023_model_performance_computed"]:
        raise AssertionError("Phase 2A must not evaluate the 2019-2023 final test period")

    report_dir = ROOT / "reports" / "phase2a"
    report_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "phase2a_v01_model_config_registry.csv": config_registry,
        "phase2a_v01_inner_fold_definitions.csv": fold_table,
        "phase2a_v01_core_preprocessing_roles.csv": role_table,
        "phase2a_v01_inner_fold_scores.csv": fold_scores,
        "phase2a_v01_inner_fold_per_class_metrics.csv": per_class,
        "phase2a_v01_training_warnings.csv": warning_table,
        "phase2a_v01_hyperparameter_aggregate.csv": aggregate,
        "phase2a_v01_selected_hyperparameters_within_family.csv": selected,
        "phase2a_v01_selected_family_inner_validation_summary.csv": family_summary,
    }
    report_paths: list[Path] = []
    for filename, table in tables.items():
        path = report_dir / filename
        write_csv_deterministic(_round_report(table), path)
        report_paths.append(path)

    compliance["input_hashes"] = {
        "phase1b_core_predictor_matrix_v01_parquet_sha256": sha256_file(core_path),
        "phase1c_temporal_split_assignments_v01_parquet_sha256": sha256_file(assignments_path),
        "phase1c_outcomes_v01_parquet_sha256": sha256_file(outcomes_path),
        "phase1c_design_freeze_json_sha256": sha256_file(freeze_path),
        "phase1c_output_hash_manifest_sha256": sha256_file(phase1c_manifest),
    }
    compliance["model_config_count"] = int(len(config_registry))
    compliance["fit_count"] = int(len(fold_scores))
    compliance["selected_config_rows"] = int(len(selected))
    compliance_path = report_dir / "phase2a_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)

    summary = {
        "phase": "Phase_2A_v0.1_baseline_model_training_and_inner_temporal_validation",
        "experimental_design_frozen_before_model_fitting": True,
        "film_rows_in_provisional_corpus": expected_rows,
        "training_rows_used": len(training),
        "training_years": "1970-2014",
        "validation_2015_2018_rows_used_for_model_performance": 0,
        "test_2019_2023_rows_used_for_model_performance": 0,
        "core_predictor_features_used": len(core_features),
        "secondary_predictors_used": 0,
        "inner_temporal_folds": len(INNER_TEMPORAL_FOLDS),
        "predeclared_model_configs": len(config_registry),
        "estimator_fits_completed": len(fold_scores),
        "model_families_with_within_family_hyperparameters_frozen": len(selected),
        "final_model_family_selected": False,
        "class_weighting_used": False,
        "probability_calibration_performed": False,
        "target_encoding_used": False,
        "random_cross_validation_used": False,
        "phase0b_scope_rows_reclassified": 0,
        "training_warning_rows": len(warning_table),
        "convergence_warning_rows": int(warning_table.get("is_convergence_warning", pd.Series(dtype=bool)).astype(bool).sum()) if len(warning_table) else 0,
        "next_stage": "Phase_2B_frozen_family_validation_checkpoint_on_2015_2018_only",
        "input_hashes": compliance["input_hashes"],
    }
    summary_path = report_dir / "phase2a_v01_summary.json"
    write_json_deterministic(summary, summary_path)

    output_files = [*report_paths, compliance_path, summary_path]
    manifest_path = report_dir / "phase2a_v01_output_hashes.json"
    write_output_hash_manifest(output_files, manifest_path, relative_to=ROOT)

    print("PASS — Phase 2A v0.1 baseline model training & inner temporal validation complete.")
    print(f"Frozen training-era rows used: {len(training):,}")
    print(f"Core predictor features used: {len(core_features):,}")
    print(f"Inner temporal folds completed: {len(INNER_TEMPORAL_FOLDS)}")
    print(f"Predeclared model configurations evaluated: {len(config_registry):,}")
    print(f"Estimator fits completed: {len(fold_scores):,}")
    print(f"Model-family configurations frozen for Phase 2B: {len(selected):,}")
    print("2015-2018 validation performance computed: NO")
    print("2019-2023 final-test performance computed: NO")
    print("Final model family selected: NO")
    print("Secondary predictor set used: NO")
    print("Target-aware encoding used: NO")
    print("Random cross-validation used: NO")
    print("Experimental design changed after seeing performance: NO")


if __name__ == "__main__":
    main()
