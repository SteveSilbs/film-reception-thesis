from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase2a import TASK_SPECS
from dmc_thesis.phase5d import (
    HISTORICAL_BENCHMARK_LABEL,
    PHASE5D_BOOTSTRAP_REPLICATES,
    PHASE5D_EXPECTED_BENCHMARK_ROWS,
    PHASE5D_EXPECTED_DEVELOPMENT_ROWS,
    PHASE5D_V01_VERSION,
    build_phase5d_development_benchmark_frames_v01,
    canonical_phase2c_v1_predictions_v01,
    classification_confusion_comparison_v01,
    full_development_p3_base_selection_v01,
    paired_historical_comparison_v01,
    phase5d_protocol_v01,
    run_frozen_v2_historical_benchmark_v01,
    validate_canonical_v1_reference_v01,
    validate_phase5d_handoff_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_record(manifest: dict, relative_path: str) -> dict:
    matches = [r for r in manifest.get("files", []) if r.get("path") == relative_path]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one manifest record for {relative_path}; observed {len(matches)}")
    return matches[0]


def _assert_record(path: Path, record: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_hash = sha256_file(path)
    actual_bytes = path.stat().st_size
    if actual_hash != record["sha256"] or actual_bytes != int(record["bytes"]):
        raise ValueError(
            f"Frozen input integrity mismatch for {path.relative_to(ROOT).as_posix()}: "
            f"expected {record['sha256']} / {record['bytes']} bytes, observed {actual_hash} / {actual_bytes} bytes"
        )


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path)
    outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path)
    outputs.append(path)


def _save_figure(fig, path: Path, outputs: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    outputs.append(path)


def _overall_metric_figure(task_id: str, paired: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    row = paired.loc[paired["task_id"].eq(task_id)]
    if len(row) != 1:
        raise ValueError(f"Expected one Phase 5D paired row for {task_id}")
    row = row.iloc[0]
    values = [float(row["v1_primary_metric"]), float(row["v2_primary_metric"])]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.bar(["Model V1\ncanonical Phase 2C", "Frozen Model V2\nPhase 5D"], values)
    ax.set_ylabel(str(row["primary_metric_name"]).replace("_", " ").title())
    ax.set_title(f"2019–2023 historical benchmark — {task_id}")
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.5, 0.98,
        f"V2 improvement: {float(row['improvement_positive_delta']):+.4f} "
        f"(95% paired bootstrap CI {float(row['improvement_ci95_low']):+.4f}, {float(row['improvement_ci95_high']):+.4f})",
        transform=ax.transAxes, ha="center", va="top", fontsize=9,
    )
    _save_figure(fig, path, outputs)


def _annual_metric_figure(task_id: str, annual: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    work = annual.loc[annual["task_id"].eq(task_id)].sort_values("release_year_us", kind="stable")
    if len(work) != 5:
        raise ValueError(f"Expected five annual historical benchmark rows for {task_id}")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(work["release_year_us"], work["v1_primary_metric"], marker="o", label="Model V1")
    ax.plot(work["release_year_us"], work["v2_primary_metric"], marker="o", label="Frozen Model V2")
    ax.set_xticks(work["release_year_us"].astype(int).tolist())
    ax.set_xlabel("Release year")
    ax.set_ylabel(str(TASK_SPECS[task_id]["primary_metric"]).replace("_", " ").title())
    ax.set_title(f"Annual V1 vs V2 historical-benchmark performance — {task_id}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path, outputs)


def _combine_per_class(v1: pd.DataFrame, v2: pd.DataFrame) -> pd.DataFrame:
    left = v1.copy()
    left.insert(1, "model_reference", "Model_V1_Phase2C_canonical")
    right = v2.copy()
    right.insert(1, "model_reference", "Model_V2_Phase5D_frozen")
    # Align columns without erasing model-specific identifiers.
    all_cols = list(dict.fromkeys([*left.columns.tolist(), *right.columns.tolist()]))
    return pd.concat([left.reindex(columns=all_cols), right.reindex(columns=all_cols)], ignore_index=True).sort_values(
        ["task_id", "model_reference", "class_label"], kind="stable"
    ).reset_index(drop=True)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5d"]["historical_benchmark_v01"]

    # Phase 5C is the immediate freeze authority.
    p5c_manifest_path = ROOT / pcfg["phase5c_output_hash_manifest"]
    p5c_manifest = _load_json(p5c_manifest_path)
    p5c_summary_path = ROOT / pcfg["input_phase5c_summary"]
    p5c_compliance_path = ROOT / pcfg["input_phase5c_compliance"]
    frozen_v2_path = ROOT / pcfg["input_frozen_v2_specifications"]
    p5c_paired_path = ROOT / pcfg["input_phase5c_paired_development_comparison"]
    for path in [p5c_summary_path, p5c_compliance_path, frozen_v2_path, p5c_paired_path]:
        _assert_record(path, _manifest_record(p5c_manifest, path.relative_to(ROOT).as_posix()))

    # Phase 5B supplies the already-computed full-development target-blind P3 base selection.
    p5b_manifest_path = ROOT / pcfg["phase5b_output_hash_manifest"]
    p5b_manifest = _load_json(p5b_manifest_path)
    p5b_redundancy_path = ROOT / pcfg["input_phase5b_redundancy_development_selection"]
    _assert_record(p5b_redundancy_path, _manifest_record(p5b_manifest, p5b_redundancy_path.relative_to(ROOT).as_posix()))

    # Canonical historical Model V1 reference comes only from the already-consumed Phase 2C artifacts.
    p2c_manifest_path = ROOT / pcfg["phase2c_output_hash_manifest"]
    p2c_manifest = _load_json(p2c_manifest_path)
    p2c_summary_path = ROOT / pcfg["input_phase2c_summary"]
    p2c_compliance_path = ROOT / pcfg["input_phase2c_compliance"]
    p2c_scores_path = ROOT / pcfg["input_phase2c_final_test_scores"]
    p2c_predictions_path = ROOT / pcfg["input_phase2c_final_test_predictions"]
    p2c_per_class_path = ROOT / pcfg["input_phase2c_final_test_per_class_metrics"]
    for path in [p2c_summary_path, p2c_compliance_path, p2c_scores_path, p2c_predictions_path, p2c_per_class_path]:
        _assert_record(path, _manifest_record(p2c_manifest, path.relative_to(ROOT).as_posix()))

    p5c_summary = _load_json(p5c_summary_path)
    p5c_compliance = _load_json(p5c_compliance_path)
    frozen_v2 = _load_json(frozen_v2_path)
    p2c_summary = _load_json(p2c_summary_path)
    p2c_compliance = _load_json(p2c_compliance_path)
    validate_phase5d_handoff_v01(
        phase5c_summary=p5c_summary,
        phase5c_compliance=p5c_compliance,
        frozen_v2=frozen_v2,
        phase2c_summary=p2c_summary,
        phase2c_compliance=p2c_compliance,
    )

    # Verify canonical Phase 1 handoffs and materialize the complete frozen corpus only now,
    # after V2 is already frozen.
    p1b_manifest = _load_json(ROOT / pcfg["phase1b_output_hash_manifest"])
    p1c_manifest = _load_json(ROOT / pcfg["phase1c_output_hash_manifest"])
    features_path = ROOT / pcfg["input_feature_candidates"]
    registry_path = ROOT / pcfg["input_predictor_registry"]
    assignments_path = ROOT / pcfg["input_split_assignments"]
    outcomes_path = ROOT / pcfg["input_outcomes"]
    for path, manifest in [
        (features_path, p1b_manifest),
        (registry_path, p1b_manifest),
        (assignments_path, p1c_manifest),
        (outcomes_path, p1c_manifest),
    ]:
        _assert_record(path, _manifest_record(manifest, path.relative_to(ROOT).as_posix()))

    features = pd.read_parquet(features_path)
    assignments = pd.read_parquet(assignments_path)
    outcomes = pd.read_parquet(outcomes_path)
    registry = pd.read_csv(registry_path)
    development, benchmark = build_phase5d_development_benchmark_frames_v01(features, assignments, outcomes, registry)
    if len(development) != int(pcfg["development_rows"]) or len(benchmark) != int(pcfg["historical_benchmark_rows"]):
        raise ValueError("Phase 5D frozen modeling-frame counts differ from configuration")

    p3_selection = full_development_p3_base_selection_v01(pd.read_csv(p5b_redundancy_path))

    # Immutable canonical V1 reference replay — no V1 estimator fit occurs in Phase 5D.
    p2c_predictions = pd.read_csv(p2c_predictions_path, low_memory=False)
    p2c_scores = pd.read_csv(p2c_scores_path)
    p2c_per_class = pd.read_csv(p2c_per_class_path)
    v1_predictions = canonical_phase2c_v1_predictions_v01(p2c_predictions)
    v1_reference_audit = validate_canonical_v1_reference_v01(v1_predictions, p2c_scores, benchmark)

    # The actual Phase 5D opening: three frozen V2 task-specific pooled fits, plus M4 experts only
    # if M4 had been selected and the already-frozen support rules require them.
    v2_scores, v2_per_class, v2_predictions, warning_table, m4_support, retained_features, fit_counts = run_frozen_v2_historical_benchmark_v01(
        development,
        benchmark,
        registry,
        frozen_v2,
        p3_base_retained=p3_selection,
    )
    if int(fit_counts["v2_pooled_fits"]) != 3 or int(fit_counts["v1_refits"]) != 0:
        raise AssertionError("Phase 5D fit accounting violated the frozen protocol")

    paired, annual, paired_changes = paired_historical_comparison_v01(
        v1_predictions,
        v2_predictions,
        frozen_v2,
        bootstrap_replicates=int(pcfg.get("paired_bootstrap_replicates", PHASE5D_BOOTSTRAP_REPLICATES)),
    )
    confusion = classification_confusion_comparison_v01(v1_predictions, v2_predictions)
    per_class = _combine_per_class(p2c_per_class, v2_per_class)

    # Transport audit: development-selected gain vs the exposed out-of-time benchmark gain.
    development_paired = pd.read_csv(p5c_paired_path)
    transport = development_paired[[
        "task_id", "primary_metric_name", "selected_candidate_id", "selected_config_id",
        "improvement_positive_delta", "improvement_ci95_low", "improvement_ci95_high",
    ]].rename(columns={
        "improvement_positive_delta": "phase5c_development_improvement",
        "improvement_ci95_low": "phase5c_development_ci95_low",
        "improvement_ci95_high": "phase5c_development_ci95_high",
    })
    transport = transport.merge(
        paired[[
            "task_id", "improvement_positive_delta", "improvement_ci95_low", "improvement_ci95_high",
            "v1_primary_metric", "v2_primary_metric",
        ]],
        on="task_id", how="inner", validate="one_to_one",
    ).rename(columns={
        "improvement_positive_delta": "phase5d_historical_benchmark_improvement",
        "improvement_ci95_low": "phase5d_historical_benchmark_ci95_low",
        "improvement_ci95_high": "phase5d_historical_benchmark_ci95_high",
    })
    transport["improvement_sign_preserved"] = np.sign(transport["phase5c_development_improvement"]) == np.sign(transport["phase5d_historical_benchmark_improvement"])
    transport["benchmark_reopened_selection"] = False

    report_dir = ROOT / "reports" / "phase5d"
    figures_dir = ROOT / "reports" / "figures" / "phase5d"
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    _write_csv(v1_reference_audit, report_dir / "phase5d_v01_canonical_v1_reference_audit.csv", outputs)
    _write_csv(v2_scores, report_dir / "phase5d_v01_v2_historical_benchmark_scores.csv", outputs)
    _write_csv(per_class, report_dir / "phase5d_v01_v1_v2_per_class_metrics.csv", outputs)
    v1_path = report_dir / "phase5d_v01_canonical_v1_predictions.csv.gz"
    write_gzip_csv_deterministic(v1_predictions, v1_path); outputs.append(v1_path)
    v2_path = report_dir / "phase5d_v01_frozen_v2_predictions.csv.gz"
    write_gzip_csv_deterministic(v2_predictions, v2_path); outputs.append(v2_path)
    _write_csv(paired, report_dir / "phase5d_v01_paired_historical_benchmark_comparison.csv", outputs)
    _write_csv(annual, report_dir / "phase5d_v01_annual_historical_benchmark_comparison.csv", outputs)
    _write_csv(paired_changes, report_dir / "phase5d_v01_paired_prediction_change_summary.csv", outputs)
    _write_csv(confusion, report_dir / "phase5d_v01_classification_confusion_comparison.csv", outputs)
    _write_csv(transport, report_dir / "phase5d_v01_development_to_historical_transport.csv", outputs)
    _write_csv(retained_features, report_dir / "phase5d_v01_frozen_v2_feature_realization.csv", outputs)
    _write_csv(m4_support, report_dir / "phase5d_v01_m4_expert_support.csv", outputs)
    _write_csv(warning_table, report_dir / "phase5d_v01_training_warnings.csv", outputs)

    input_hashes = {
        "phase5c_output_hash_manifest_sha256": sha256_file(p5c_manifest_path),
        "phase5c_frozen_v2_specifications_sha256": sha256_file(frozen_v2_path),
        "phase5c_paired_development_comparison_sha256": sha256_file(p5c_paired_path),
        "phase5b_output_hash_manifest_sha256": sha256_file(p5b_manifest_path),
        "phase5b_full_development_redundancy_selection_sha256": sha256_file(p5b_redundancy_path),
        "phase2c_output_hash_manifest_sha256": sha256_file(p2c_manifest_path),
        "phase2c_final_test_scores_sha256": sha256_file(p2c_scores_path),
        "phase2c_final_test_predictions_sha256": sha256_file(p2c_predictions_path),
        "phase1b_feature_candidates_sha256": sha256_file(features_path),
        "phase1b_predictor_registry_sha256": sha256_file(registry_path),
        "phase1c_split_assignments_sha256": sha256_file(assignments_path),
        "phase1c_outcomes_sha256": sha256_file(outcomes_path),
    }

    protocol = phase5d_protocol_v01()
    protocol["input_hashes"] = input_hashes
    _write_json(protocol, report_dir / "phase5d_v01_benchmark_protocol.json", outputs)

    consumption = {
        "phase": PHASE5D_V01_VERSION,
        "status": "frozen_model_v2_historical_benchmark_consumed_specifications_remain_locked",
        "historical_benchmark_period": "2019-2023",
        "historical_benchmark_rows": int(len(benchmark)),
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "phase5c_v2_specification_hash_before_benchmark": sha256_file(frozen_v2_path),
        "v2_pooled_estimator_fits_completed": int(fit_counts["v2_pooled_fits"]),
        "v2_m4_expert_estimator_fits_completed": int(fit_counts["v2_m4_expert_fits"]),
        "v1_estimator_refits_completed_in_phase5d": 0,
        "canonical_v1_reference_source": "Phase_2C_v0.1_final_test_predictions",
        "benchmark_results_may_change_frozen_v2_specification": False,
        "hyperparameter_retuning_after_benchmark_allowed": False,
        "feature_changes_after_benchmark_allowed": False,
        "candidate_reselection_after_benchmark_allowed": False,
        "threshold_or_calibration_tuning_after_benchmark_allowed": False,
        "deterministic_rebuild_for_reproducibility_allowed": True,
        "new_independent_test_claim_from_2019_2023_allowed": False,
        "prospective_data_required_for_new_independent_test": True,
        "input_hashes": input_hashes,
    }
    _write_json(consumption, report_dir / "phase5d_v01_historical_benchmark_consumption.json", outputs)

    lock_record = {
        "phase": PHASE5D_V01_VERSION,
        "source_frozen_v2_specifications": frozen_v2_path.relative_to(ROOT).as_posix(),
        "source_frozen_v2_specifications_sha256": sha256_file(frozen_v2_path),
        "specification_changed_in_phase5d": False,
        "historical_benchmark_viewed_after_freeze": True,
        "historical_benchmark_used_for_reselection_or_retuning": False,
        "selected_specifications": frozen_v2["selected_specifications"],
        "post_benchmark_status": "locked_no_retuning",
    }
    _write_json(lock_record, report_dir / "phase5d_v01_post_benchmark_v2_lock.json", outputs)

    figures: list[dict[str, object]] = []
    for task_id in TASK_SPECS:
        safe = task_id.replace("secondary_", "").replace("primary_", "")
        overall_path = figures_dir / f"phase5d_v01_{safe}_overall_v1_vs_v2.png"
        _overall_metric_figure(task_id, paired, overall_path, outputs)
        figures.append({
            "figure_id": f"phase5d_{safe}_overall",
            "task_id": task_id,
            "figure_type": "paired_overall_metric_bar",
            "path": overall_path.relative_to(ROOT).as_posix(),
            "uses_2019_2023": True,
            "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
            "may_influence_model_selection": False,
        })
        annual_path = figures_dir / f"phase5d_v01_{safe}_annual_v1_vs_v2.png"
        _annual_metric_figure(task_id, annual, annual_path, outputs)
        figures.append({
            "figure_id": f"phase5d_{safe}_annual",
            "task_id": task_id,
            "figure_type": "annual_metric_line",
            "path": annual_path.relative_to(ROOT).as_posix(),
            "uses_2019_2023": True,
            "benchmark_status": HISTORICAL_BENCHMARK_LABEL,
            "may_influence_model_selection": False,
        })
    figure_registry = pd.DataFrame(figures)
    _write_csv(figure_registry, report_dir / "phase5d_v01_figure_registry.csv", outputs)

    paired_payload = {
        str(r.task_id): {
            "primary_metric": str(r.primary_metric_name),
            "v1": float(r.v1_primary_metric),
            "v2": float(r.v2_primary_metric),
            "improvement_positive_delta": float(r.improvement_positive_delta),
            "ci95_low": float(r.improvement_ci95_low),
            "ci95_high": float(r.improvement_ci95_high),
        }
        for r in paired.itertuples(index=False)
    }
    summary = {
        "phase": PHASE5D_V01_VERSION,
        "status": "frozen_v2_evaluated_on_previously_exposed_2019_2023_historical_benchmark",
        "development_rows_used_for_v2_refit": int(len(development)),
        "development_years": "1970-2018",
        "historical_benchmark_rows_evaluated": int(len(benchmark)),
        "historical_benchmark_years": "2019-2023",
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "canonical_v1_reference_estimator_refits_in_phase5d": 0,
        "frozen_v2_pooled_estimator_fits": int(fit_counts["v2_pooled_fits"]),
        "frozen_v2_m4_expert_estimator_fits": int(fit_counts["v2_m4_expert_fits"]),
        "paired_bootstrap_replicates": int(pcfg.get("paired_bootstrap_replicates", PHASE5D_BOOTSTRAP_REPLICATES)),
        "task_results": paired_payload,
        "model_v2_candidate_selection_performed_in_phase5d": False,
        "hyperparameter_search_performed_in_phase5d": False,
        "retuning_after_historical_benchmark_allowed": False,
        "phase5c_frozen_specifications_changed": False,
        "historical_benchmark_result_used_to_reopen_selection": False,
        "reception_atlas_executed": False,
        "original_phase2c_model_v1_results_changed": False,
        "new_independent_v2_test_claim_from_2019_2023_allowed": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
        "input_hashes": input_hashes,
        "next_stage": "Phase_5E_definitive_analysis_package_and_Phase_5E_R_reception_atlas",
    }
    _write_json(summary, report_dir / "phase5d_v01_summary.json", outputs)

    compliance = {
        "phase": PHASE5D_V01_VERSION,
        "v2_specifications_were_frozen_before_2019_2023_access": True,
        "canonical_v1_reference_reused_without_phase5d_refit": True,
        "canonical_v1_phase2c_metrics_reproduced_from_predictions": bool(v1_reference_audit["absolute_difference"].le(1e-10).all()),
        "paired_comparison_uses_identical_1881_films_per_task": bool(paired["paired_rows"].eq(PHASE5D_EXPECTED_BENCHMARK_ROWS).all()),
        "hyperparameter_search_performed": False,
        "candidate_reselection_performed": False,
        "feature_family_selection_performed": False,
        "classification_threshold_tuning_performed": False,
        "probability_calibration_performed": False,
        "benchmark_result_can_change_v2_specification": False,
        "phase5c_frozen_v2_specifications_modified": False,
        "phase2c_model_v1_results_modified": False,
        "reception_atlas_executed": False,
        "2019_2023_claimed_as_new_independent_test": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
    }
    _write_json(compliance, report_dir / "phase5d_v01_design_compliance.json", outputs)

    result_lines = []
    for row in paired.itertuples(index=False):
        result_lines.append(
            f"Historical benchmark {row.task_id}: V1 {row.primary_metric_name}={float(row.v1_primary_metric):.6f} | "
            f"V2={float(row.v2_primary_metric):.6f} | improvement={float(row.improvement_positive_delta):+.6f} | "
            f"95% paired bootstrap CI [{float(row.improvement_ci95_low):+.6f}, {float(row.improvement_ci95_high):+.6f}]"
        )
    complete = "\n".join([
        "PASS — Phase 5D v0.1 frozen Model V2 paired historical benchmark complete.",
        f"Development rows used for frozen V2 refit: {len(development):,} (1970-2018)",
        f"Previously exposed historical benchmark rows evaluated: {len(benchmark):,} (2019-2023)",
        "Historical benchmark status: PREVIOUSLY EXPOSED POST-PRIMARY HISTORICAL BENCHMARK",
        "Canonical Model V1 estimator refits performed in Phase 5D: 0",
        f"Frozen Model V2 pooled estimator fits performed: {fit_counts['v2_pooled_fits']}",
        f"Frozen M4 release-regime expert estimator fits performed: {fit_counts['v2_m4_expert_fits']}",
        *result_lines,
        "Model V2 candidate reselection performed in Phase 5D: NO",
        "Hyperparameter retuning performed in Phase 5D: NO",
        "Phase 5C frozen V2 specifications changed after benchmark: NO",
        "Retuning after viewing historical benchmark permitted: NO",
        "Reception & Divisiveness Atlas executed: NO (reserved for Phase 5E-R)",
        "Original Phase 2C Model V1 results changed: NO",
        "2019-2023 claimed as a new independent V2 test: NO",
        "A new independent V2 test claim still requires genuinely new prospective data: YES",
        "Next stage: Phase 5E definitive analysis package plus Phase 5E-R Reception & Divisiveness Atlas.",
        "",
    ])
    complete_path = report_dir / "phase5d_reports_complete.txt"
    complete_path.write_text(complete, encoding="utf-8", newline="\n")
    outputs.append(complete_path)

    manifest_path = report_dir / "phase5d_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)
    print(complete, end="")


if __name__ == "__main__":
    main()
