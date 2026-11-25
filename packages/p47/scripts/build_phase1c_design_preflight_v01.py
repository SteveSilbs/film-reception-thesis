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

from dmc_thesis.phase1a import assert_phase1a_v01_target_free_columns
from dmc_thesis.phase1c import (
    PHASE1C_V01_EXPECTED_ROWS,
    PREFERRED_SPLIT_ID,
    TEMPORAL_SPLIT_CANDIDATES,
    attach_phase1c_outcomes_v01,
    build_design_freeze_payload_v01,
    build_split_candidate_diagnostics_v01,
    build_temporal_split_assignments_v01,
    inner_temporal_fold_diagnostics_v01,
    model_family_registry_v01,
    modeling_task_registry_v01,
    preprocessing_freeze_v01,
    sensitivity_plan_v01,
    split_target_summary_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def _cfg() -> tuple[dict, dict]:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    phase1c = cfg.get("phase1c", {}).get("modeling_design_v01", {})
    repro = cfg.get("reproducibility", {})
    return phase1c, repro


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


def _selected_spec() -> dict:
    specs = [s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID]
    if len(specs) != 1:
        raise AssertionError("Phase 1C preferred split spec is not unique")
    return specs[0]


def main() -> None:
    cfg, repro = _cfg()
    feature_rel = cfg.get("input_feature_candidates", "data/processed/phase1b_feature_candidates_v01.parquet")
    core_rel = cfg.get("input_core_predictor_matrix", "data/processed/phase1b_core_predictor_matrix_v01.parquet")
    phase1b_manifest_rel = cfg.get("phase1b_output_hash_manifest", "reports/phase1b/phase1b_v01_output_hashes.json")
    phase0_rel = cfg.get("canonical_phase0_artifact", "data/processed/phase0_rt_candidate_cohort.parquet")
    phase0_manifest_rel = cfg.get("phase0_output_hash_manifest", "reports/phase0/phase0_output_hashes.json")

    feature_path = ROOT / feature_rel
    core_path = ROOT / core_rel
    phase1b_manifest = ROOT / phase1b_manifest_rel
    phase0_path = ROOT / phase0_rel
    phase0_manifest = ROOT / phase0_manifest_rel

    _assert_manifest_input(phase1b_manifest, feature_rel, "Phase 1B")
    _assert_manifest_input(phase1b_manifest, core_rel, "Phase 1B")
    _assert_manifest_input(phase0_manifest, phase0_rel, "Phase 0")

    features = pd.read_parquet(feature_path)
    core = pd.read_parquet(core_path)
    phase0 = pd.read_parquet(phase0_path)

    expected = int(cfg.get("expected_film_rows", PHASE1C_V01_EXPECTED_ROWS))
    if len(features) != expected or len(core) != expected:
        raise ValueError(
            f"Phase 1C v0.1.1 expected {expected:,} Phase 1B rows; "
            f"observed feature_candidates={len(features):,}, core={len(core):,}."
        )
    if not features["film_id"].is_unique or not core["film_id"].is_unique:
        raise ValueError("Phase 1C requires unique film_id values in both Phase 1B handoffs")
    if set(features["film_id"]) != set(core["film_id"]):
        raise ValueError("Phase 1C Phase 1B candidate/core film_id sets differ")
    assert_phase1a_v01_target_free_columns(features.columns)
    assert_phase1a_v01_target_free_columns(core.columns)

    outcomes = attach_phase1c_outcomes_v01(features, phase0)
    split_diag = build_split_candidate_diagnostics_v01(features, outcomes)
    preferred_row = split_diag.loc[split_diag["split_id"].eq(PREFERRED_SPLIT_ID)]
    if len(preferred_row) != 1:
        raise AssertionError("Preferred Phase 1C split diagnostic missing")

    # This call is intentionally the gate. If adequacy fails, no design-freeze outputs are written.
    core_predictor_names = [c for c in core.columns if c not in {"film_id", "imdb_id"}]
    freeze = build_design_freeze_payload_v01(
        preferred_record=preferred_row.iloc[0].to_dict(),
        core_feature_names=core_predictor_names,
    )

    assignments = build_temporal_split_assignments_v01(features, split_spec=_selected_spec())
    gap_dist, pol_dist, score_summary = split_target_summary_v01(assignments, outcomes)
    inner_diag = inner_temporal_fold_diagnostics_v01(assignments, outcomes)
    task_registry = modeling_task_registry_v01()
    model_registry = model_family_registry_v01()
    preprocessing = preprocessing_freeze_v01()
    sensitivities = sensitivity_plan_v01()

    split_counts = (
        assignments.groupby("split", sort=False)
        .agg(
            film_rows=("film_id", "size"),
            release_date_min=("release_date_us", "min"),
            release_date_max=("release_date_us", "max"),
        )
        .reset_index()
    )
    split_counts["film_share"] = split_counts["film_rows"] / len(assignments)

    processed = ROOT / "data" / "processed"
    report_dir = ROOT / "reports" / "phase1c"
    processed.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    outputs_cfg = cfg.get("outputs", {})
    split_parquet = ROOT / outputs_cfg.get("split_assignments_parquet", "data/processed/phase1c_temporal_split_assignments_v01.parquet")
    split_csv = ROOT / outputs_cfg.get("split_assignments_csv_gz", "data/processed/phase1c_temporal_split_assignments_v01.csv.gz")
    outcome_parquet = ROOT / outputs_cfg.get("outcomes_parquet", "data/processed/phase1c_outcomes_v01.parquet")
    outcome_csv = ROOT / outputs_cfg.get("outcomes_csv_gz", "data/processed/phase1c_outcomes_v01.csv.gz")

    pyarrow_version = repro.get("pyarrow_version")
    write_parquet_deterministic(assignments, split_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(assignments, split_csv)
    write_parquet_deterministic(outcomes, outcome_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(outcomes, outcome_csv)

    report_tables = {
        "phase1c_v01_temporal_split_candidate_diagnostics.csv": split_diag,
        "phase1c_v01_selected_split_counts.csv": split_counts,
        "phase1c_v01_gap_class_by_split.csv": gap_dist,
        "phase1c_v01_polarization_by_split.csv": pol_dist,
        "phase1c_v01_score_gap_summary_by_split.csv": score_summary,
        "phase1c_v01_inner_temporal_fold_diagnostics.csv": inner_diag,
        "phase1c_v01_modeling_task_registry.csv": task_registry,
        "phase1c_v01_model_family_registry.csv": model_registry,
        "phase1c_v01_preprocessing_freeze.csv": preprocessing,
        "phase1c_v01_sensitivity_plan.csv": sensitivities,
    }
    report_paths: list[Path] = []
    for filename, table in report_tables.items():
        path = report_dir / filename
        write_csv_deterministic(table, path)
        report_paths.append(path)

    freeze["input_hashes"] = {
        "phase1b_feature_candidates_v01_parquet_sha256": sha256_file(feature_path),
        "phase1b_core_predictor_matrix_v01_parquet_sha256": sha256_file(core_path),
        "phase1b_v01_output_hash_manifest_sha256": sha256_file(phase1b_manifest),
        "phase0_rt_candidate_cohort_parquet_sha256": sha256_file(phase0_path),
        "phase0_output_hash_manifest_sha256": sha256_file(phase0_manifest),
    }
    freeze["selected_split_observed_counts"] = preferred_row.iloc[0].to_dict()
    freeze["artifacts"] = {
        "split_assignments": split_parquet.relative_to(ROOT).as_posix(),
        "outcomes": outcome_parquet.relative_to(ROOT).as_posix(),
        "core_predictor_matrix_input": core_rel,
        "feature_candidates_input": feature_rel,
    }
    freeze_path = ROOT / outputs_cfg.get("design_freeze", "reports/phase1c/phase1c_v01_design_freeze.json")
    write_json_deterministic(freeze, freeze_path)

    summary = {
        "phase": "Phase_1C_v0.1_modeling_design_temporal_split_preflight",
        "film_rows": len(features),
        "unique_film_ids": int(features["film_id"].nunique()),
        "unique_imdb_ids": int(features["imdb_id"].nunique()),
        "preferred_split_id": PREFERRED_SPLIT_ID,
        "preferred_split_passed_predeclared_adequacy": True,
        "train_rows": int(split_counts.loc[split_counts["split"].eq("train"), "film_rows"].iloc[0]),
        "validation_rows": int(split_counts.loc[split_counts["split"].eq("validation"), "film_rows"].iloc[0]),
        "test_rows": int(split_counts.loc[split_counts["split"].eq("test"), "film_rows"].iloc[0]),
        "core_predictor_features_frozen": len(core_predictor_names),
        "primary_task": "three_class_gap_direction_at_plus_minus_10_points",
        "secondary_tasks": ["continuous_score_gap_regression", "binary_polarization_at_60_threshold"],
        "random_train_test_split_used": False,
        "model_fitting_performed": False,
        "model_performance_used_to_choose_split": False,
        "test_set_used_for_any_selection": False,
        "target_aware_encoding_performed": False,
        "phase0b_scope_rows_reclassified": 0,
        "final_thesis_population_claimed": False,
        "next_stage": "Phase_2_model_fitting_under_frozen_Phase_1C_design",
        "input_hashes": freeze["input_hashes"],
    }
    summary_path = report_dir / "phase1c_v01_summary.json"
    write_json_deterministic(summary, summary_path)

    output_files = [
        split_parquet, split_csv, outcome_parquet, outcome_csv,
        *report_paths, freeze_path, summary_path,
    ]
    manifest_out = ROOT / outputs_cfg.get("output_hash_manifest", "reports/phase1c/phase1c_v01_output_hashes.json")
    write_output_hash_manifest(output_files, manifest_out, relative_to=ROOT)

    print("PASS — Phase 1C v0.1.1 modeling design & temporal-split preflight complete.")
    print(f"Phase 1B film rows preserved: {len(features):,}")
    print(f"Core predictor features frozen for primary models: {len(core_predictor_names):,}")
    print(f"Preferred temporal split: train 1970-2014 | validation 2015-2018 | test 2019-2023")
    print(f"Train rows: {summary['train_rows']:,}")
    print(f"Validation rows: {summary['validation_rows']:,}")
    print(f"Test rows: {summary['test_rows']:,}")
    print("Preferred split passed predeclared adequacy criteria: YES")
    print("Random train/test split used: NO")
    print("Model fitting performed: NO")
    print("Model performance used to choose split: NO")
    print("Test set used for selection: NO")
    print("Target-aware encoding performed: NO")
    print("Phase 0B scope rows reclassified: 0")
    print("Experimental design frozen: YES")


if __name__ == "__main__":
    main()
