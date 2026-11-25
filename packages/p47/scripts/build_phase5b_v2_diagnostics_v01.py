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

from dmc_thesis.phase5b import (
    PHASE5B_BOOTSTRAP_REPLICATES,
    PHASE5B_REDUNDANCY_THRESHOLD,
    PHASE5B_V01_VERSION,
    association_matrix_v01,
    build_development_frame_v01,
    clustered_feature_order_v01,
    crossfit_v1_reference_v01,
    feature_lists_v01,
    feature_space_rarity_v01,
    fold_local_redundancy_stability_v01,
    interaction_analysis_v01,
    mixed_effects_eligibility_v01,
    parametric_influence_and_adjusted_v01,
    phase5b_analysis_protocol_v01,
    predictor_association_table_v01,
    redundancy_clusters_v01,
    robust_regression_error_analysis_v01,
    subgroup_error_analysis_v01,
    validate_phase5b_handoff_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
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
    observed_hash = sha256_file(path)
    observed_bytes = path.stat().st_size
    if observed_hash != record["sha256"] or observed_bytes != int(record["bytes"]):
        raise ValueError(
            f"Frozen input integrity mismatch for {path.relative_to(ROOT).as_posix()}: "
            f"expected {record['sha256']} / {record['bytes']} bytes, observed {observed_hash} / {observed_bytes} bytes"
        )


def _read_development_features(path: Path) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(filter=ds.field("release_year_us") <= 2018)
    out = table.to_pandas()
    years = pd.to_numeric(out["release_year_us"], errors="raise")
    if years.max() > 2018:
        raise AssertionError("Phase 5B filtered feature read returned post-2018 rows")
    return out


def _read_development_outcomes(path: Path, film_ids: list[str]) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    expression = ds.field("film_id").isin(film_ids)
    table = dataset.to_table(filter=expression)
    out = table.to_pandas()
    observed = set(out["film_id"].astype(str))
    expected = set(str(x) for x in film_ids)
    if observed != expected:
        missing = sorted(expected - observed)[:10]
        extra = sorted(observed - expected)[:10]
        raise ValueError(f"Phase 5B filtered outcome handoff mismatch; missing={missing}, extra={extra}")
    return out


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path)
    outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path)
    outputs.append(path)


def _json_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _save_figure(fig, path: Path, outputs: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig)
    outputs.append(path)


def _association_heatmap(
    associations: pd.DataFrame,
    features: list[str],
    path: Path,
    outputs: list[Path],
) -> None:
    matrix = association_matrix_v01(associations, features)
    order = clustered_feature_order_v01(matrix)
    matrix = matrix.loc[order, order]
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1, aspect="auto")
    ax.set_title("Phase 5B predictor association structure — 1970–2018 development population")
    ax.set_xlabel("Predictors (hierarchically ordered)")
    ax.set_ylabel("Predictors (hierarchically ordered)")
    # Full labels are intentionally retained because the figure is primarily an appendix/audit artifact.
    ax.set_xticks(np.arange(len(order)))
    ax.set_yticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=90, fontsize=5)
    ax.set_yticklabels(order, fontsize=5)
    fig.colorbar(image, ax=ax, label="Absolute target-free association")
    _save_figure(fig, path, outputs)


def _interaction_heatmap(
    interaction_tests: pd.DataFrame,
    path: Path,
    outputs: list[Path],
) -> None:
    fold = interaction_tests.loc[
        interaction_tests["analysis_scope"].eq("fold_local_formal_test_and_temporal_block_evaluation")
    ].copy()
    pivot = fold.pivot(index="interaction_family", columns="fold_id", values="delta_mae_reduced_minus_full")
    pivot = pivot.reindex(sorted(pivot.index), axis=0)
    pivot = pivot.reindex([f"v2_fold_{i}" for i in range(1, 6)], axis=1)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    values = pivot.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    bound = float(max(abs(finite.min()), abs(finite.max()))) if len(finite) else 1.0
    if bound == 0:
        bound = 1.0
    image = ax.imshow(values, vmin=-bound, vmax=bound, aspect="auto")
    ax.set_title("Temporal stability of predeclared interaction blocks")
    ax.set_xlabel("Expanding temporal evaluation fold")
    ax.set_ylabel("Interaction family")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i,j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Δ MAE = reduced − interaction model (positive is better)")
    _save_figure(fig, path, outputs)


def _rarity_plot(
    rarity: pd.DataFrame,
    path: Path,
    outputs: list[Path],
) -> None:
    grouped = rarity.groupby("rarity_decile", dropna=True, sort=True)["regression_absolute_error"].agg(["mean", "count", "std"]).reset_index()
    grouped["se"] = grouped["std"] / np.sqrt(grouped["count"].clip(lower=1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        grouped["rarity_decile"].astype(int),
        grouped["mean"],
        yerr=1.96 * grouped["se"],
        marker="o",
        capsize=3,
    )
    ax.set_title("Feature-space rarity versus cross-fitted V1 regression error")
    ax.set_xlabel("Rarity decile within temporal fold (10 = rarest)")
    ax.set_ylabel("Mean absolute audience–critic gap prediction error")
    ax.set_xticks(range(1, 11))
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path, outputs)


def _subgroup_plot(
    subgroup_summary: pd.DataFrame,
    path: Path,
    outputs: list[Path],
) -> None:
    work = subgroup_summary.loc[
        subgroup_summary["task_id"].eq("secondary_score_gap_regression")
        & subgroup_summary["subgroup_dimension"].eq("tmdb_release_pattern")
    ].copy()
    work = work.sort_values("mean_error", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.45 * len(work) + 1.5)))
    positions = np.arange(len(work))
    ax.barh(positions, work["mean_error"].to_numpy(dtype=float))
    ax.set_yticks(positions)
    ax.set_yticklabels(work["subgroup_level"].astype(str))
    ax.set_xlabel("Mean absolute cross-fitted V1 score-gap error")
    ax.set_title("Regression error by release pattern")
    for i, row in enumerate(work.itertuples(index=False)):
        ax.text(float(row.mean_error), i, f"  n={int(row.rows)}", va="center", fontsize=8)
    _save_figure(fig, path, outputs)


def _influence_plot(
    influence: pd.DataFrame,
    path: Path,
    outputs: list[Path],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(influence["leverage"], influence["cooks_d"], s=8, alpha=0.35)
    ax.axhline(float(influence["cooks_d_threshold_4_over_n"].iloc[0]), linestyle="--", linewidth=1)
    ax.axvline(float(influence["leverage_threshold_2p_over_n"].iloc[0]), linestyle="--", linewidth=1)
    ax.set_title("Classical OLS companion influence diagnostics")
    ax.set_xlabel("Leverage")
    ax.set_ylabel("Cook's D")
    ax.set_yscale("symlog", linthresh=1e-5)
    _save_figure(fig, path, outputs)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5b"]["development_diagnostics_v01"]

    # Verify the complete Phase 5A handoff before any Phase 5B data read.
    phase5a_manifest = ROOT / pcfg["phase5a_output_hash_manifest"]
    verify_output_hash_manifest(phase5a_manifest, relative_to=ROOT)
    phase5a_compliance = _load_json(ROOT / pcfg["input_phase5a_compliance"])
    phase5a_summary = _load_json(ROOT / pcfg["input_phase5a_summary"])
    phase5a_freeze = _load_json(ROOT / pcfg["input_phase5a_design_freeze"])

    predictor_registry_path = ROOT / pcfg["input_predictor_registry"]
    predictor_registry = pd.read_csv(predictor_registry_path)
    validate_phase5b_handoff_v01(
        phase5a_compliance=phase5a_compliance,
        phase5a_summary=phase5a_summary,
        phase5a_design_freeze=phase5a_freeze,
        predictor_registry=predictor_registry,
    )

    # Verify canonical processed inputs against the already-frozen Phase 1 manifests.
    phase1b_manifest_path = ROOT / pcfg["phase1b_output_hash_manifest"]
    phase1c_manifest_path = ROOT / pcfg["phase1c_output_hash_manifest"]
    phase1b_manifest = _load_json(phase1b_manifest_path)
    phase1c_manifest = _load_json(phase1c_manifest_path)

    feature_path = ROOT / pcfg["input_feature_candidates"]
    outcome_path = ROOT / pcfg["input_outcomes"]
    _assert_record(feature_path, _manifest_record(phase1b_manifest, pcfg["input_feature_candidates"]))
    _assert_record(outcome_path, _manifest_record(phase1c_manifest, pcfg["input_outcomes"]))
    _assert_record(predictor_registry_path, _manifest_record(phase1b_manifest, pcfg["input_predictor_registry"]))

    # Verify the frozen V1 specification source used only for M0 diagnostic cross-fitting.
    phase2b_manifest_path = ROOT / pcfg["phase2b_output_hash_manifest"]
    phase2b_manifest = _load_json(phase2b_manifest_path)
    final_specs_path = ROOT / pcfg["input_phase2b_final_model_specifications"]
    _assert_record(final_specs_path, _manifest_record(phase2b_manifest, pcfg["input_phase2b_final_model_specifications"]))
    final_specs = _load_json(final_specs_path)

    # Strict filtered reads: outcome rows outside the development film-id set are never materialized.
    features = _read_development_features(feature_path)
    outcomes = _read_development_outcomes(outcome_path, features["film_id"].astype(str).tolist())
    development = build_development_frame_v01(features, outcomes, predictor_registry)
    if int(pd.to_numeric(development["release_year_us"], errors="raise").max()) != 2018:
        raise ValueError("Phase 5B development population does not end at 2018 as frozen")

    interaction_registry = pd.read_csv(ROOT / pcfg["input_interaction_registry"])

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    figures_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    protocol = phase5b_analysis_protocol_v01()
    protocol["input_hashes"] = {
        "phase5a_output_hash_manifest_sha256": sha256_file(phase5a_manifest),
        "phase1b_output_hash_manifest_sha256": sha256_file(phase1b_manifest_path),
        "phase1c_output_hash_manifest_sha256": sha256_file(phase1c_manifest_path),
        "phase2b_output_hash_manifest_sha256": sha256_file(phase2b_manifest_path),
        "phase1b_feature_candidates_v01_parquet_sha256": sha256_file(feature_path),
        "phase1c_outcomes_v01_parquet_sha256": sha256_file(outcome_path),
        "phase1b_predictor_eligibility_registry_sha256": sha256_file(predictor_registry_path),
        "phase2b_final_model_specifications_sha256": sha256_file(final_specs_path),
    }
    _write_json(protocol, report_dir / "phase5b_v01_analysis_protocol.json", outputs)

    associations = predictor_association_table_v01(development, predictor_registry)
    clusters, redundancy_selection = redundancy_clusters_v01(development, predictor_registry, associations)
    redundancy_fold_detail, redundancy_stability = fold_local_redundancy_stability_v01(development, predictor_registry)
    _write_csv(associations, report_dir / "phase5b_v01_predictor_associations.csv", outputs)
    _write_csv(clusters, report_dir / "phase5b_v01_redundancy_clusters.csv", outputs)
    _write_csv(redundancy_selection, report_dir / "phase5b_v01_redundancy_development_selection.csv", outputs)
    _write_csv(redundancy_fold_detail, report_dir / "phase5b_v01_redundancy_fold_detail.csv", outputs)
    _write_csv(redundancy_stability, report_dir / "phase5b_v01_redundancy_selection_stability.csv", outputs)

    interaction_tests, interaction_stability = interaction_analysis_v01(development, interaction_registry, predictor_registry)
    _write_csv(interaction_tests, report_dir / "phase5b_v01_interaction_tests.csv", outputs)
    _write_csv(interaction_stability, report_dir / "phase5b_v01_interaction_temporal_stability.csv", outputs)

    crossfit_predictions, crossfit_metrics, training_warnings = crossfit_v1_reference_v01(
        development, predictor_registry, final_specs
    )
    crossfit_path = report_dir / "phase5b_v01_m0_v1_crossfit_predictions.csv.gz"
    write_gzip_csv_deterministic(crossfit_predictions, crossfit_path)
    outputs.append(crossfit_path)
    _write_csv(crossfit_metrics, report_dir / "phase5b_v01_m0_v1_crossfit_fold_metrics.csv", outputs)
    _write_csv(training_warnings, report_dir / "phase5b_v01_training_warnings.csv", outputs)

    rarity, rarity_summary = feature_space_rarity_v01(development, predictor_registry, crossfit_predictions)
    _write_csv(rarity, report_dir / "phase5b_v01_feature_space_rarity.csv", outputs)
    _write_csv(rarity_summary, report_dir / "phase5b_v01_rarity_error_summary.csv", outputs)

    influence, adjusted_coefficients, parametric_summary = parametric_influence_and_adjusted_v01(development, predictor_registry)
    _write_csv(influence, report_dir / "phase5b_v01_parametric_influence_diagnostics.csv", outputs)
    _write_csv(adjusted_coefficients, report_dir / "phase5b_v01_covariate_adjusted_coefficients.csv", outputs)
    _write_json(parametric_summary, report_dir / "phase5b_v01_parametric_companion_summary.json", outputs)

    subgroup_summary, subgroup_omnibus, subgroup_pairwise = subgroup_error_analysis_v01(development, crossfit_predictions)
    _write_csv(subgroup_summary, report_dir / "phase5b_v01_subgroup_error_summary.csv", outputs)
    _write_csv(subgroup_omnibus, report_dir / "phase5b_v01_subgroup_error_omnibus_tests.csv", outputs)
    _write_csv(subgroup_pairwise, report_dir / "phase5b_v01_subgroup_error_pairwise_tests.csv", outputs)

    robust = robust_regression_error_analysis_v01(crossfit_predictions)
    _write_csv(robust, report_dir / "phase5b_v01_robust_regression_error_analysis.csv", outputs)

    mixed_groups, mixed_summary = mixed_effects_eligibility_v01(development, influence)
    _write_csv(mixed_groups, report_dir / "phase5b_v01_mixed_effects_group_eligibility.csv", outputs)
    _write_csv(mixed_summary, report_dir / "phase5b_v01_mixed_effects_variance_components.csv", outputs)

    _, _, expanded = feature_lists_v01(predictor_registry)
    figure_rows: list[dict[str, object]] = []
    figure_specs = [
        ("P5B_F01", "predictor_association_heatmap", figures_dir / "phase5b_v01_predictor_association_heatmap.png", "appendix", "Target-free association structure among the 64 frozen base predictors."),
        ("P5B_F02", "interaction_temporal_stability", figures_dir / "phase5b_v01_interaction_temporal_stability.png", "main_candidate", "Held-out score-gap MAE change for each predeclared interaction family across five temporal folds."),
        ("P5B_F03", "rarity_vs_regression_error", figures_dir / "phase5b_v01_rarity_vs_regression_error.png", "main_candidate", "Cross-fitted V1 score-gap error by target-free feature-space rarity decile."),
        ("P5B_F04", "release_pattern_regression_error", figures_dir / "phase5b_v01_release_pattern_regression_error.png", "main_candidate", "Cross-fitted V1 regression error by release-pattern subgroup."),
        ("P5B_F05", "parametric_influence", figures_dir / "phase5b_v01_parametric_influence.png", "appendix", "Classical leverage and Cook's D for the OLS core37 companion; not HGB influence."),
    ]
    _association_heatmap(associations, expanded, figure_specs[0][2], outputs)
    _interaction_heatmap(interaction_tests, figure_specs[1][2], outputs)
    _rarity_plot(rarity, figure_specs[2][2], outputs)
    _subgroup_plot(subgroup_summary, figure_specs[3][2], outputs)
    _influence_plot(influence, figure_specs[4][2], outputs)
    for fig_id, fig_type, path, placement, description in figure_specs:
        figure_rows.append({
            "figure_id": fig_id,
            "figure_type": fig_type,
            "path": path.relative_to(ROOT).as_posix(),
            "recommended_placement": placement,
            "description": description,
            "selection_role": "diagnostic_only",
            "uses_2019_2023": False,
        })
    _write_csv(pd.DataFrame(figure_rows), report_dir / "phase5b_v01_figure_registry.csv", outputs)

    # Compact machine-readable summary. No Phase 5C candidate winner is selected here.
    rarity_top = rarity_summary.loc[rarity_summary["error_metric"].eq("regression_absolute_error")]
    rarity_rho = float(rarity_top.iloc[0]["spearman_rho"]) if len(rarity_top) else np.nan
    interaction_best = interaction_stability.sort_values(
        ["mean_delta_mae_reduced_minus_full", "interaction_family"], ascending=[False, True], kind="stable"
    ).iloc[0]
    robust_all = robust.loc[robust["scope"].eq("all_crossfit_evaluation_rows")].iloc[0]
    summary = {
        "phase": PHASE5B_V01_VERSION,
        "status": "development_only_diagnostics_complete",
        "development_rows": int(len(development)),
        "development_year_start": int(pd.to_numeric(development["release_year_us"]).min()),
        "development_year_end": int(pd.to_numeric(development["release_year_us"]).max()),
        "historical_benchmark_2019_2023_rows_materialized": 0,
        "model_v2_candidate_selection_performed": False,
        "model_v2_selection_eligible_candidate_fits": 0,
        "diagnostic_m0_v1_predictive_estimator_fits": int(len(crossfit_metrics)),
        "crossfit_evaluation_prediction_rows_long": int(len(crossfit_predictions)),
        "predictor_association_pairs": int(len(associations)),
        "redundancy_threshold": PHASE5B_REDUNDANCY_THRESHOLD,
        "redundancy_clusters_with_more_than_one_feature": int(clusters["cluster_size"].gt(1).sum()),
        "interaction_test_rows": int(len(interaction_tests)),
        "interaction_families": int(interaction_stability["interaction_family"].nunique()),
        "largest_mean_temporal_interaction_mae_improvement_family": str(interaction_best["interaction_family"]),
        "largest_mean_temporal_interaction_mae_improvement": _json_number(interaction_best["mean_delta_mae_reduced_minus_full"]),
        "rarity_regression_error_spearman_rho": _json_number(rarity_rho),
        "crossfit_regression_mae": float(robust_all["mae"]),
        "crossfit_regression_median_absolute_error": float(robust_all["median_absolute_error"]),
        "parametric_core37_r2": _json_number(parametric_summary["r2"]),
        "parametric_high_cooks_d_rows": int(parametric_summary["high_cooks_d_rows"]),
        "mixed_effects_support_status": str(mixed_summary["support_status"].iloc[0]),
        "mixed_effects_adjusted_residual_distributor_icc": _json_number(mixed_summary.loc[mixed_summary["outcome"].eq("core37_OLS_residual_score_gap"), "icc"].iloc[0]),
        "reception_atlas_executed": False,
        "reception_atlas_may_influence_v2_selection": False,
        "bootstrap_replicates": PHASE5B_BOOTSTRAP_REPLICATES,
        "original_phase2c_results_changed": False,
        "next_stage": "Phase_5C_candidate_model_competition_under_frozen_Phase5A_design",
        "input_hashes": protocol["input_hashes"],
    }
    _write_json(summary, report_dir / "phase5b_v01_summary.json", outputs)

    compliance = {
        "phase": PHASE5B_V01_VERSION,
        "phase5a_design_freeze_respected": True,
        "development_rows_only_for_all_outcome_aware_diagnostics": True,
        "development_year_end": 2018,
        "historical_2019_2023_rows_materialized": 0,
        "historical_2019_2023_used_for_diagnostic_parameter_selection": False,
        "model_v2_candidate_selection_performed": False,
        "selection_eligible_M1_M2_M3_M4_fits_performed": 0,
        "diagnostic_M0_v1_crossfit_fits_performed": int(len(crossfit_metrics)),
        "crossfit_reference_hyperparameters_reused_without_retuning": True,
        "target_aware_redundancy_pruning_used": False,
        "redundancy_pruning_fit_scope": "training_fold_only_for_selection_stability",
        "interaction_families_screened_from_outcomes_before_declaration": False,
        "interaction_family_count": int(interaction_stability["interaction_family"].nunique()),
        "interaction_multiplicity_control_applied": True,
        "classical_cooks_d_labeled_as_HGB_influence": False,
        "covariate_adjusted_results_labeled_causal": False,
        "reception_atlas_executed": False,
        "reception_atlas_influenced_v2_selection": False,
        "production_company_substituted_with_distributor_for_reception_atlas": False,
        "original_phase0_4a_artifacts_modified_by_build_script": False,
        "original_phase2c_model_v1_results_changed": False,
        "next_stage_authorized": "Phase_5C_candidate_model_competition_only_after_Phase5B_review",
    }
    _write_json(compliance, report_dir / "phase5b_v01_design_compliance.json", outputs)

    complete_lines = [
        "PASS — Phase 5B v0.1 development-only statistical and structural diagnostics complete.",
        f"Development rows analyzed: {len(development):,} (1970-2018 only)",
        "2019-2023 rows materialized for Phase 5B analysis: 0",
        "Model V2 candidate selection performed: NO",
        "Selection-eligible M1/M2/M3/M4 fits performed: 0",
        f"Diagnostic frozen-V1 M0 cross-fit estimator fits performed: {len(crossfit_metrics)}",
        f"Target-free predictor association pairs evaluated: {len(associations):,}",
        f"Fold-local redundancy stability folds completed: {redundancy_fold_detail['fold_id'].nunique()}",
        f"Predeclared interaction families analyzed: {interaction_stability['interaction_family'].nunique()}",
        f"Cross-fitted regression MAE: {float(robust_all['mae']):.6f}",
        f"Cross-fitted regression median absolute error: {float(robust_all['median_absolute_error']):.6f}",
        f"Feature-space rarity vs regression absolute-error Spearman rho: {rarity_rho:.6f}",
        f"Largest mean temporal interaction MAE improvement: {str(interaction_best['interaction_family'])} ({float(interaction_best['mean_delta_mae_reduced_minus_full']):+.6f})",
        f"Classical core37 OLS companion R^2: {float(parametric_summary['r2']):.6f}",
        f"Classical OLS rows above Cook's D 4/n threshold: {int(parametric_summary['high_cooks_d_rows'])}",
        f"Distributor mixed-effects eligibility: {str(mixed_summary['support_status'].iloc[0]).upper()}",
        "Reception & Divisiveness Atlas executed: NO (reserved for Phase 5E-R after Model V2 freeze)",
        "Original Phase 2C Model V1 results changed: NO",
        "Next stage: Phase 5C candidate-model competition after Phase 5B review.",
        "",
    ]
    complete_path = report_dir / "phase5b_reports_complete.txt"
    complete_path.write_text("\n".join(complete_lines), encoding="utf-8", newline="\n")
    outputs.append(complete_path)

    manifest_path = report_dir / "phase5b_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("\n".join(complete_lines), end="")


if __name__ == "__main__":
    main()
