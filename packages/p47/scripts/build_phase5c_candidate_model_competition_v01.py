from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase2a import TASK_SPECS
from dmc_thesis.phase5b import build_development_frame_v01
from dmc_thesis.phase5c import (
    PHASE5C_BOOTSTRAP_REPLICATES,
    PHASE5C_V01_VERSION,
    SELECTION_CANDIDATES,
    aggregate_candidate_metrics_v01,
    frozen_v2_specifications_v01,
    paired_development_comparison_v01,
    phase5c_candidate_grid_v01,
    phase5c_protocol_v01,
    run_phase5c_competition_v01,
    select_phase5c_winners_v01,
    selected_prediction_subset_v01,
    validate_phase5c_handoff_v01,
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


def _read_development_features(path: Path) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(filter=ds.field("release_year_us") <= 2018)
    out = table.to_pandas()
    years = pd.to_numeric(out["release_year_us"], errors="raise")
    if years.max() > 2018:
        raise AssertionError("Phase 5C filtered feature read returned post-2018 rows")
    return out


def _read_development_outcomes(path: Path, film_ids: list[str]) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(filter=ds.field("film_id").isin(film_ids))
    out = table.to_pandas()
    expected = set(str(x) for x in film_ids)
    observed = set(out["film_id"].astype(str))
    if expected != observed:
        raise ValueError(
            f"Phase 5C outcome handoff mismatch; missing={sorted(expected-observed)[:10]}, "
            f"extra={sorted(observed-expected)[:10]}"
        )
    return out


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


def _candidate_mean_figure(task_id: str, selected_configs: pd.DataFrame, m0_aggregate: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    work = selected_configs.loc[selected_configs["task_id"].eq(task_id)].copy()
    m0 = m0_aggregate.loc[m0_aggregate["task_id"].eq(task_id)].copy()
    if len(m0) != 1:
        raise ValueError(f"Phase 5C figure expected one M0 aggregate row for {task_id}")
    labels = ["M0"] + [str(x).split("_")[0] for x in work["candidate_id"]]
    values = [float(m0.iloc[0]["mean_primary_metric"])] + work["mean_primary_metric"].astype(float).tolist()
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(labels))
    ax.bar(positions, values)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    metric = str(work["primary_metric_name"].iloc[0])
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Phase 5C temporal candidate comparison — {task_id}")
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path, outputs)


def _temporal_selected_vs_m0_figure(task_id: str, paired_folds: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    work = paired_folds.loc[paired_folds["task_id"].eq(task_id)].sort_values("fold_id", kind="stable")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(work))
    ax.plot(x, work["m0_primary_metric"].astype(float), marker="o", label="M0 / Model V1")
    ax.plot(x, work["v2_primary_metric"].astype(float), marker="o", label="Selected Model V2")
    ax.set_xticks(x)
    ax.set_xticklabels(work["fold_id"], rotation=25, ha="right")
    ax.set_ylabel(str(TASK_SPECS[task_id]["primary_metric"]).replace("_", " ").title())
    ax.set_title(f"Model V1 vs selected Model V2 across temporal folds — {task_id}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path, outputs)


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    return series.astype(str).str.casefold().isin({"true", "1", "yes"})


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5c"]["candidate_model_competition_v01"]

    # Verify only authoritative Phase 5A/5B handoffs against their manifests.
    p5a_manifest_path = ROOT / pcfg["phase5a_output_hash_manifest"]
    p5b_manifest_path = ROOT / pcfg["phase5b_output_hash_manifest"]
    p5a_manifest = _load_json(p5a_manifest_path)
    p5b_manifest = _load_json(p5b_manifest_path)

    p5a_summary_path = ROOT / pcfg["input_phase5a_summary"]
    p5a_compliance_path = ROOT / pcfg["input_phase5a_compliance"]
    p5b_summary_path = ROOT / pcfg["input_phase5b_summary"]
    p5b_compliance_path = ROOT / pcfg["input_phase5b_compliance"]
    p5b_redundancy_path = ROOT / pcfg["input_phase5b_redundancy_fold_detail"]
    for path, manifest in [
        (p5a_summary_path, p5a_manifest),
        (p5a_compliance_path, p5a_manifest),
        (p5b_summary_path, p5b_manifest),
        (p5b_compliance_path, p5b_manifest),
        (p5b_redundancy_path, p5b_manifest),
    ]:
        rel = path.relative_to(ROOT).as_posix()
        _assert_record(path, _manifest_record(manifest, rel))

    registry_path = ROOT / pcfg["input_predictor_registry"]
    registry = pd.read_csv(registry_path)
    p5a_summary = _load_json(p5a_summary_path)
    p5a_compliance = _load_json(p5a_compliance_path)
    p5b_summary = _load_json(p5b_summary_path)
    p5b_compliance = _load_json(p5b_compliance_path)
    validate_phase5c_handoff_v01(
        phase5a_summary=p5a_summary,
        phase5a_compliance=p5a_compliance,
        phase5b_summary=p5b_summary,
        phase5b_compliance=p5b_compliance,
        predictor_registry=registry,
    )

    # Verify canonical Phase 1 processed handoffs and frozen Phase 2B V1 specifications.
    p1b_manifest = _load_json(ROOT / pcfg["phase1b_output_hash_manifest"])
    p1c_manifest = _load_json(ROOT / pcfg["phase1c_output_hash_manifest"])
    p2b_manifest = _load_json(ROOT / pcfg["phase2b_output_hash_manifest"])
    features_path = ROOT / pcfg["input_feature_candidates"]
    outcomes_path = ROOT / pcfg["input_outcomes"]
    final_specs_path = ROOT / pcfg["input_phase2b_final_model_specifications"]
    for path, manifest in [(features_path, p1b_manifest), (outcomes_path, p1c_manifest), (final_specs_path, p2b_manifest)]:
        rel = path.relative_to(ROOT).as_posix()
        _assert_record(path, _manifest_record(manifest, rel))

    features = _read_development_features(features_path)
    outcomes = _read_development_outcomes(outcomes_path, features["film_id"].astype(str).tolist())
    development = build_development_frame_v01(features, outcomes, registry)
    if len(development) != int(pcfg["development_rows"]):
        raise ValueError(f"Phase 5C expected {pcfg['development_rows']} development rows; observed {len(development)}")

    redundancy_detail = pd.read_csv(p5b_redundancy_path)
    required_redundancy = {"fold_id", "feature", "selected"}
    if required_redundancy - set(redundancy_detail.columns):
        raise ValueError("Phase 5B redundancy handoff lacks fold_id/feature/selected")
    redundancy_detail = redundancy_detail.copy()
    redundancy_detail["selected_bool"] = _bool_series(redundancy_detail["selected"])
    p3_base_selection: dict[str, list[str]] = {}
    for fold_id, group in redundancy_detail.groupby("fold_id", sort=True):
        if len(group) != 64:
            raise ValueError(f"Phase 5C expected 64 Phase 5B redundancy rows for {fold_id}; observed {len(group)}")
        p3_base_selection[str(fold_id)] = group.loc[group["selected_bool"], "feature"].astype(str).tolist()
    if set(p3_base_selection) != {f"v2_fold_{i}" for i in range(1, 6)}:
        raise ValueError("Phase 5C Phase 5B redundancy handoff does not contain exactly five V2 folds")

    final_specs = _load_json(final_specs_path)
    fold_metrics, all_predictions, warning_table, m4_support, fit_counts = run_phase5c_competition_v01(
        development,
        registry,
        final_specs,
        p3_base_selection_by_fold=p3_base_selection,
    )
    aggregate = aggregate_candidate_metrics_v01(fold_metrics)
    within_candidate, task_winners = select_phase5c_winners_v01(aggregate)
    selected_predictions = selected_prediction_subset_v01(all_predictions, task_winners)
    paired, paired_folds = paired_development_comparison_v01(
        selected_predictions,
        task_winners,
        bootstrap_replicates=PHASE5C_BOOTSTRAP_REPLICATES,
    )
    frozen_specs = frozen_v2_specifications_v01(task_winners, paired)

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    figures_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    source_hashes = {
        "phase5a_output_hash_manifest_sha256": sha256_file(p5a_manifest_path),
        "phase5b_output_hash_manifest_sha256": sha256_file(p5b_manifest_path),
        "phase5b_redundancy_fold_detail_sha256": sha256_file(p5b_redundancy_path),
        "phase1b_feature_candidates_v01_sha256": sha256_file(features_path),
        "phase1c_outcomes_v01_sha256": sha256_file(outcomes_path),
        "phase2b_final_model_specifications_sha256": sha256_file(final_specs_path),
        "predictor_registry_sha256": sha256_file(registry_path),
    }

    _write_csv(phase5c_candidate_grid_v01(), report_dir / "phase5c_v01_candidate_grid.csv", outputs)
    _write_csv(fold_metrics, report_dir / "phase5c_v01_fold_metrics.csv", outputs)
    _write_csv(aggregate, report_dir / "phase5c_v01_candidate_aggregate_metrics.csv", outputs)
    _write_csv(within_candidate, report_dir / "phase5c_v01_within_candidate_selected_configs.csv", outputs)
    _write_csv(task_winners, report_dir / "phase5c_v01_model_v2_task_winners.csv", outputs)
    pred_path = report_dir / "phase5c_v01_selected_m0_v2_crossfit_predictions.csv.gz"
    write_gzip_csv_deterministic(selected_predictions, pred_path)
    outputs.append(pred_path)
    _write_csv(paired, report_dir / "phase5c_v01_paired_development_comparison.csv", outputs)
    _write_csv(paired_folds, report_dir / "phase5c_v01_paired_fold_comparison.csv", outputs)
    _write_csv(m4_support, report_dir / "phase5c_v01_m4_expert_support.csv", outputs)
    _write_csv(warning_table, report_dir / "phase5c_v01_training_warnings.csv", outputs)
    companion_status = pd.DataFrame([
        {"companion_id": "P_AIC_parametric_companion", "selection_eligible": False, "executed_as_phase5c_predictive_candidate": False, "status": "Phase5B_parametric_diagnostics_retained_for_later_interpretive_synthesis"},
        {"companion_id": "P_BIC_parametric_companion", "selection_eligible": False, "executed_as_phase5c_predictive_candidate": False, "status": "Phase5B_parametric_diagnostics_retained_for_later_interpretive_synthesis"},
        {"companion_id": "R1_robust_regression_companion", "selection_eligible": False, "executed_as_phase5c_predictive_candidate": False, "status": "Phase5B_robust_error_analysis_retained_for_later_interpretive_synthesis"},
    ])
    _write_csv(companion_status, report_dir / "phase5c_v01_nonselection_companion_status.csv", outputs)

    protocol = phase5c_protocol_v01()
    protocol["input_hashes"] = source_hashes
    _write_json(protocol, report_dir / "phase5c_v01_competition_protocol.json", outputs)
    frozen_specs["input_hashes"] = source_hashes
    _write_json(frozen_specs, report_dir / "phase5c_v01_frozen_v2_specifications.json", outputs)

    figures: list[dict[str, object]] = []
    m0_aggregate = aggregate.loc[aggregate["candidate_id"].eq("M0_v1_exact_reference")]
    for task_id in TASK_SPECS:
        safe = task_id.replace("secondary_", "").replace("primary_", "")
        candidate_path = figures_dir / f"phase5c_v01_{safe}_candidate_means.png"
        _candidate_mean_figure(task_id, within_candidate, m0_aggregate, candidate_path, outputs)
        figures.append({"figure_id": f"P5C_{len(figures)+1:02d}", "task_id": task_id, "figure_role": "candidate_mean_temporal_metric", "path": candidate_path.relative_to(ROOT).as_posix(), "uses_2019_2023": False})
        temporal_path = figures_dir / f"phase5c_v01_{safe}_selected_v2_vs_m0_temporal.png"
        _temporal_selected_vs_m0_figure(task_id, paired_folds, temporal_path, outputs)
        figures.append({"figure_id": f"P5C_{len(figures)+1:02d}", "task_id": task_id, "figure_role": "selected_v2_vs_m0_temporal", "path": temporal_path.relative_to(ROOT).as_posix(), "uses_2019_2023": False})
    figure_registry = pd.DataFrame(figures)
    _write_csv(figure_registry, report_dir / "phase5c_v01_figure_registry.csv", outputs)

    winners_payload = {
        str(row.task_id): {
            "candidate_id": str(row.candidate_id),
            "config_id": str(row.config_id),
            "mean_primary_metric": float(row.mean_primary_metric),
            "sd_primary_metric": float(row.sd_primary_metric),
            "paired_development_improvement_vs_m0": float(paired.loc[paired["task_id"].eq(row.task_id), "improvement_positive_delta"].iloc[0]),
        }
        for row in task_winners.itertuples(index=False)
    }
    total_selection_fits = int(fit_counts["selection_eligible_pooled_fits"] + fit_counts["m4_expert_fits"])
    summary = {
        "phase": PHASE5C_V01_VERSION,
        "status": "model_v2_task_specific_specifications_frozen_before_historical_benchmark",
        "development_rows": int(len(development)),
        "development_year_start": int(pd.to_numeric(development["release_year_us"]).min()),
        "development_year_end": int(pd.to_numeric(development["release_year_us"]).max()),
        "historical_benchmark_2019_2023_rows_materialized": 0,
        "historical_benchmark_2019_2023_used_for_selection": False,
        "model_v2_candidate_selection_performed": True,
        "m0_reference_estimator_fits": int(fit_counts["m0_reference_fits"]),
        "selection_eligible_pooled_estimator_fits": int(fit_counts["selection_eligible_pooled_fits"]),
        "m4_release_regime_expert_estimator_fits": int(fit_counts["m4_expert_fits"]),
        "selection_eligible_estimator_fits_total": total_selection_fits,
        "fold_metric_rows": int(len(fold_metrics)),
        "candidate_grid_rows": int(len(phase5c_candidate_grid_v01())),
        "task_specific_v2_winners": winners_payload,
        "paired_bootstrap_replicates": PHASE5C_BOOTSTRAP_REPLICATES,
        "v2_specification_frozen": True,
        "retuning_after_phase5d_historical_benchmark_allowed": False,
        "reception_atlas_executed": False,
        "nonselection_parametric_companions_used_to_override_hgb_selection": False,
        "input_hashes": source_hashes,
        "next_stage": "Phase_5D_previously_exposed_2019_2023_historical_benchmark_after_v2_freeze",
    }
    _write_json(summary, report_dir / "phase5c_v01_summary.json", outputs)

    compliance = {
        "phase": PHASE5C_V01_VERSION,
        "candidate_selection_uses_only_1970_2018": True,
        "random_kfold_used": False,
        "historical_2019_2023_rows_materialized_for_selection": 0,
        "historical_2019_2023_influenced_predictors_interactions_hyperparameters_or_candidate_choice": False,
        "M0_reuses_frozen_phase2b_hyperparameters_without_retuning": True,
        "M1_M2_M3_M4_use_only_frozen_phase5a_HGB_grid": True,
        "P3_base_redundancy_uses_frozen_phase5b_fold_local_target_blind_selection": True,
        "P3_interaction_redundancy_is_training_fold_only_and_target_blind": True,
        "M4_expert_support_rules_are_performance_independent": True,
        "secondary_metrics_override_primary_selection_metric": False,
        "reception_atlas_executed": False,
        "phase2c_model_v1_results_modified": False,
        "v2_specification_frozen_before_phase5d": True,
        "retuning_after_phase5d_allowed": False,
        "new_independent_v2_test_claim_available_from_existing_2019_2023_rows": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
    }
    _write_json(compliance, report_dir / "phase5c_v01_design_compliance.json", outputs)

    winner_lines = []
    for row in task_winners.itertuples(index=False):
        improvement = float(paired.loc[paired["task_id"].eq(row.task_id), "improvement_positive_delta"].iloc[0])
        winner_lines.append(
            f"Selected {row.task_id}: {row.candidate_id} / {row.config_id} | mean {row.primary_metric_name}={float(row.mean_primary_metric):.6f} | paired development improvement vs M0={improvement:+.6f}"
        )
    complete = "\n".join([
        "PASS — Phase 5C v0.1 frozen temporal Model V2 candidate competition complete.",
        f"Development rows analyzed: {len(development):,} (1970-2018 only)",
        "2019-2023 rows materialized for Phase 5C selection: 0",
        "Model V2 candidate selection performed: YES",
        f"M0/V1 reference estimator fits: {fit_counts['m0_reference_fits']}",
        f"Selection-eligible pooled M1/M2/M3/M4 estimator fits: {fit_counts['selection_eligible_pooled_fits']}",
        f"M4 release-regime expert estimator fits: {fit_counts['m4_expert_fits']}",
        f"Total selection-eligible estimator fits: {total_selection_fits}",
        f"Frozen HGB grid configurations per task/candidate: 8",
        *winner_lines,
        "Model V2 task-specific specifications frozen before 2019-2023 historical benchmark: YES",
        "Retuning after viewing 2019-2023 historical benchmark permitted: NO",
        "Reception & Divisiveness Atlas executed: NO (reserved for Phase 5E-R)",
        "Original Phase 2C Model V1 results changed: NO",
        "A new independent V2 test claim still requires genuinely new prospective data: YES",
        "Next stage: Phase 5D paired evaluation on the previously exposed 2019-2023 historical benchmark.",
        "",
    ])
    complete_path = report_dir / "phase5c_reports_complete.txt"
    complete_path.write_text(complete, encoding="utf-8", newline="\n")
    outputs.append(complete_path)

    manifest_path = report_dir / "phase5c_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)
    print(complete, end="")


if __name__ == "__main__":
    main()
