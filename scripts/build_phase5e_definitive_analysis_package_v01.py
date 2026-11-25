from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5e import (
    HISTORICAL_BENCHMARK_LABEL,
    PHASE5E_V01_VERSION,
    diagnostic_findings_registry_v01,
    frozen_specification_table_v01,
    limitations_registry_v01,
    merge_limitations_registries_v01,
    methods_analysis_audit_v01,
    model_v2_final_performance_table_v01,
    research_question_evidence_matrix_v01,
    results_registry_v01,
    statistical_results_interpretation_guide_v01,
    validate_phase5e_handoff_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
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


def _assert_record(path: Path, manifest: dict) -> None:
    record = _manifest_record(manifest, path.relative_to(ROOT).as_posix())
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != record["sha256"] or path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"Frozen input integrity mismatch: {path.relative_to(ROOT).as_posix()}")


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path); outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path); outputs.append(path)


def _final_figure_selection(
    phase4a: pd.DataFrame,
    p5b: pd.DataFrame,
    p5c: pd.DataFrame,
    p5d: pd.DataFrame,
    p5er: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    order = 0

    def add(source_phase: str, source_id: str, path: str, role: str, rationale: str) -> None:
        nonlocal order
        order += 1
        rows.append({
            "final_figure_order": order,
            "source_phase": source_phase,
            "source_figure_id": source_id,
            "path": path,
            "reporting_role": role,
            "rationale": rationale,
        })

    # Retain the most important Model V1 baseline figures from the already-frozen Phase 4A selection.
    p4_main_keys = {
        "phase3b_fig01_primary_performance_timeline": "Baseline temporal performance context for Model V1.",
        "phase3b_fig02_primary_confusion_matrix": "Baseline primary error structure before V2.",
        "phase3b_fig05_release_pattern_shift": "Key distribution-shift context motivating V2 diagnostics.",
        "phase3b_fig06_regression_mae_by_year": "Baseline temporal deterioration in exact score-gap prediction.",
    }
    if {"figure_stem", "reporting_role"}.issubset(phase4a.columns):
        for stem, rationale in p4_main_keys.items():
            hit = phase4a.loc[phase4a["figure_stem"].astype(str).eq(stem)]
            if len(hit) == 1:
                r = hit.iloc[0]
                path = str(r.get("png_path", r.get("path", "")))
                add("Phase4A", stem, path, "main_text", rationale)

    for r in p5b.itertuples(index=False):
        role = "main_text" if str(r.figure_id) == "P5B_F02" else "appendix"
        add("Phase5B", str(r.figure_id), str(r.path), role, str(getattr(r, "description", "Development-only diagnostic figure.")))

    for r in p5c.itertuples(index=False):
        task = str(r.task_id); frole = str(r.figure_role)
        role = "main_text" if (task in {"primary_gap_direction_t10", "secondary_score_gap_regression"} and frole == "selected_v2_vs_m0_temporal") else "appendix"
        rationale = "Shows frozen V2 versus V1-reference temporal development performance." if frole == "selected_v2_vs_m0_temporal" else "Documents the frozen candidate competition."
        add("Phase5C", str(r.figure_id), str(r.path), role, rationale)

    for r in p5d.itertuples(index=False):
        task = str(r.task_id); ftype = str(r.figure_type)
        role = "main_text" if (task in {"primary_gap_direction_t10", "secondary_score_gap_regression"} and ftype == "paired_overall_metric_bar") else "appendix"
        add("Phase5D", str(r.figure_id), str(r.path), role, "Paired Model V1 versus frozen V2 performance on the previously exposed 2019-2023 historical benchmark.")

    atlas_main = {
        ("actor", "top_divisiveness_dumbbell"),
        ("genre", "highest_joint_reception_dumbbell"),
        ("production_company", "critic_audience_reception_plane"),
    }
    for r in p5er.itertuples(index=False):
        key = (str(r.entity_type), str(r.figure_role))
        role = "main_text" if key in atlas_main else "appendix"
        add("Phase5E-R", str(r.figure_id), str(r.path), role, "Post-freeze descriptive critic-audience reception ranking visualization.")

    return pd.DataFrame(rows)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5e"]["definitive_analysis_package_v01"]

    # Load and hash-verify every immediate evidence package.
    manifests = {}
    for key in ["phase4a", "phase5b", "phase5c", "phase5d", "phase5er"]:
        path = ROOT / pcfg[f"{key}_output_hash_manifest"]
        manifests[key] = _load_json(path)

    paths = {
        "phase4a_figures": ROOT / pcfg["input_phase4a_final_figure_selection"],
        "phase4a_limitations": ROOT / pcfg["input_phase4a_limitations_registry"],
        "phase5b_summary": ROOT / pcfg["input_phase5b_summary"],
        "phase5b_figures": ROOT / pcfg["input_phase5b_figure_registry"],
        "phase5c_paired": ROOT / pcfg["input_phase5c_paired_development_comparison"],
        "phase5c_frozen": ROOT / pcfg["input_phase5c_frozen_v2_specifications"],
        "phase5c_figures": ROOT / pcfg["input_phase5c_figure_registry"],
        "phase5d_summary": ROOT / pcfg["input_phase5d_summary"],
        "phase5d_compliance": ROOT / pcfg["input_phase5d_compliance"],
        "phase5d_paired": ROOT / pcfg["input_phase5d_paired_historical_benchmark"],
        "phase5d_transport": ROOT / pcfg["input_phase5d_development_to_historical_transport"],
        "phase5d_figures": ROOT / pcfg["input_phase5d_figure_registry"],
        "phase5er_summary": ROOT / pcfg["input_phase5er_summary"],
        "phase5er_compliance": ROOT / pcfg["input_phase5er_compliance"],
        "phase5er_rankings": ROOT / pcfg["input_phase5er_rankings"],
        "phase5er_source_audit": ROOT / pcfg["input_phase5er_source_audit"],
        "phase5er_support_audit": ROOT / pcfg["input_phase5er_support_audit"],
        "phase5er_sensitivity": ROOT / pcfg["input_phase5er_support_sensitivity"],
        "phase5er_figures": ROOT / pcfg["input_phase5er_figure_registry"],
    }
    source_for = {
        "phase4a_figures": "phase4a", "phase4a_limitations": "phase4a",
        "phase5b_summary": "phase5b", "phase5b_figures": "phase5b",
        "phase5c_paired": "phase5c", "phase5c_frozen": "phase5c", "phase5c_figures": "phase5c",
        "phase5d_summary": "phase5d", "phase5d_compliance": "phase5d", "phase5d_paired": "phase5d", "phase5d_transport": "phase5d", "phase5d_figures": "phase5d",
        "phase5er_summary": "phase5er", "phase5er_compliance": "phase5er", "phase5er_rankings": "phase5er", "phase5er_source_audit": "phase5er", "phase5er_support_audit": "phase5er", "phase5er_sensitivity": "phase5er", "phase5er_figures": "phase5er",
    }
    for key, path in paths.items():
        _assert_record(path, manifests[source_for[key]])

    p5b_summary = _load_json(paths["phase5b_summary"])
    p5d_summary = _load_json(paths["phase5d_summary"])
    p5d_compliance = _load_json(paths["phase5d_compliance"])
    p5er_summary = _load_json(paths["phase5er_summary"])
    p5er_compliance = _load_json(paths["phase5er_compliance"])
    validate_phase5e_handoff_v01(p5d_summary, p5d_compliance, p5er_summary, p5er_compliance)

    p5c_paired = pd.read_csv(paths["phase5c_paired"], low_memory=False)
    p5d_paired = pd.read_csv(paths["phase5d_paired"], low_memory=False)
    frozen = _load_json(paths["phase5c_frozen"])
    rankings = pd.read_csv(paths["phase5er_rankings"], low_memory=False)

    final_performance = model_v2_final_performance_table_v01(p5c_paired, p5d_paired)
    frozen_specs = frozen_specification_table_v01(frozen)
    diagnostics = diagnostic_findings_registry_v01(p5b_summary, p5d_paired)
    methods = methods_analysis_audit_v01()
    limitations = limitations_registry_v01()
    old_limits = pd.read_csv(paths["phase4a_limitations"], low_memory=False)
    limitations_final = merge_limitations_registries_v01(old_limits, limitations)
    rq = research_question_evidence_matrix_v01()
    results_registry, results_json = results_registry_v01(final_performance, frozen_specs, rankings)

    figure_selection = _final_figure_selection(
        pd.read_csv(paths["phase4a_figures"], low_memory=False),
        pd.read_csv(paths["phase5b_figures"], low_memory=False),
        pd.read_csv(paths["phase5c_figures"], low_memory=False),
        pd.read_csv(paths["phase5d_figures"], low_memory=False),
        pd.read_csv(paths["phase5er_figures"], low_memory=False),
    )

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    _write_csv(final_performance, report_dir / "phase5e_v01_model_v2_final_performance.csv", outputs)
    _write_csv(frozen_specs, report_dir / "phase5e_v01_frozen_v2_specifications.csv", outputs)
    _write_csv(pd.read_csv(paths["phase5d_transport"], low_memory=False), report_dir / "phase5e_v01_development_to_historical_transport.csv", outputs)
    _write_csv(diagnostics, report_dir / "phase5e_v01_diagnostic_findings_registry.csv", outputs)
    _write_csv(methods, report_dir / "phase5e_v01_methods_analysis_audit.csv", outputs)
    _write_csv(limitations_final, report_dir / "phase5e_v01_limitations_registry.csv", outputs)
    _write_csv(rq, report_dir / "phase5e_v01_research_question_evidence_matrix.csv", outputs)
    _write_csv(figure_selection, report_dir / "phase5e_v01_final_figure_selection.csv", outputs)
    _write_csv(results_registry, report_dir / "phase5e_v01_results_registry.csv", outputs)
    _write_json(results_json, report_dir / "phase5e_v01_results_registry.json", outputs)
    _write_csv(pd.read_csv(paths["phase5er_source_audit"]), report_dir / "phase5e_v01_atlas_source_audit.csv", outputs)
    _write_csv(pd.read_csv(paths["phase5er_support_audit"]), report_dir / "phase5e_v01_atlas_support_audit.csv", outputs)
    _write_csv(pd.read_csv(paths["phase5er_sensitivity"]), report_dir / "phase5e_v01_atlas_support_sensitivity.csv", outputs)

    guide_path = report_dir / "phase5e_v01_statistical_results_interpretation_guide.md"
    guide_path.write_text(statistical_results_interpretation_guide_v01(), encoding="utf-8", newline="\n"); outputs.append(guide_path)

    input_hashes = {f"{k}_sha256": sha256_file(v) for k, v in paths.items()}
    protocol = {
        "phase": PHASE5E_V01_VERSION,
        "status": "definitive_model_v2_analysis_reporting_freeze",
        "estimator_model_fits_performed": 0,
        "candidate_reselection_performed": False,
        "hyperparameter_retuning_performed": False,
        "probability_or_threshold_tuning_performed": False,
        "phase5c_frozen_v2_specifications_changed": False,
        "phase2c_model_v1_results_changed": False,
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "2019_2023_new_independent_test_claim_allowed": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
        "reception_atlas_status": "completed_post_freeze_descriptive_noncausal",
        "production_company_substituted_with_distributor": False,
        "input_hashes": input_hashes,
    }
    _write_json(protocol, report_dir / "phase5e_v01_analysis_protocol.json", outputs)

    task_summary = {
        r.task_id: {
            "metric": r.primary_metric_name,
            "development_v1": float(r.development_v1_metric),
            "development_v2": float(r.development_v2_metric),
            "development_improvement": float(r.development_improvement),
            "historical_v1": float(r.historical_v1_metric),
            "historical_v2": float(r.historical_v2_metric),
            "historical_improvement": float(r.historical_improvement),
            "historical_ci95": [float(r.historical_improvement_ci95_low), float(r.historical_improvement_ci95_high)],
            "historical_ci_excludes_zero": bool(r.historical_ci_excludes_zero),
        }
        for r in final_performance.itertuples(index=False)
    }
    summary = {
        "phase": PHASE5E_V01_VERSION,
        "status": "definitive_model_v2_analysis_package_complete",
        "task_results": task_summary,
        "model_v2_overall_conclusion": "modest_task_specific_refinement_not_decisive_breakthrough",
        "historical_benchmark_status": HISTORICAL_BENCHMARK_LABEL,
        "historical_task_cis_excluding_zero": int(final_performance["historical_ci_excludes_zero"].sum()),
        "reception_atlas_completed": True,
        "reception_atlas_support_eligible_entities": int(len(rankings)),
        "production_company_substituted_with_distributor": False,
        "estimator_model_fits_performed": 0,
        "retuning_or_reselection_performed": False,
        "phase5c_frozen_v2_specifications_changed": False,
        "new_independent_v2_test_claim_from_2019_2023_allowed": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
        "main_text_figures_selected": int(figure_selection["reporting_role"].eq("main_text").sum()),
        "appendix_figures_selected": int(figure_selection["reporting_role"].eq("appendix").sum()),
        "input_hashes": input_hashes,
        "next_stage": "prospective_external_or_future_cohort_confirmation_only; no retrospective Model V2 retuning",
    }
    _write_json(summary, report_dir / "phase5e_v01_summary.json", outputs)

    compliance = {
        "phase": PHASE5E_V01_VERSION,
        "all_model_v2_selection_finished_before_phase5d_historical_benchmark": True,
        "phase5e_estimator_model_fits_performed": 0,
        "phase5e_candidate_reselection_performed": False,
        "phase5e_hyperparameter_retuning_performed": False,
        "phase5e_threshold_or_calibration_tuning_performed": False,
        "phase5c_frozen_v2_specifications_modified": False,
        "phase2c_model_v1_results_modified": False,
        "historical_2019_2023_claimed_as_new_independent_test": False,
        "prospective_future_data_required_for_new_independent_v2_test": True,
        "reception_atlas_executed_after_model_v2_freeze": True,
        "reception_atlas_influenced_model_v2_selection": False,
        "production_company_substituted_with_distributor": False,
        "atlas_results_labeled_causal": False,
        "reporting_package_is_machine_readable_and_hash_manifested": True,
    }
    _write_json(compliance, report_dir / "phase5e_v01_design_compliance.json", outputs)

    lines = [
        "PASS — Phase 5E v0.1 definitive Model V2 analysis package complete.",
        "Estimator model fits performed in Phase 5E: 0",
        "Candidate reselection or hyperparameter retuning performed in Phase 5E: NO",
        "Phase 5C frozen Model V2 specifications changed: NO",
        "Original Phase 2C Model V1 results changed: NO",
        "2019-2023 status: PREVIOUSLY EXPOSED POST-PRIMARY HISTORICAL BENCHMARK",
    ]
    for r in final_performance.itertuples(index=False):
        lines.append(
            f"Final synthesis {r.task_id}: development improvement={float(r.development_improvement):+.6f} | "
            f"historical improvement={float(r.historical_improvement):+.6f} | "
            f"historical 95% paired CI [{float(r.historical_improvement_ci95_low):+.6f}, {float(r.historical_improvement_ci95_high):+.6f}]"
        )
    lines.extend([
        f"Reception & Divisiveness Atlas support-eligible entities incorporated: {len(rankings):,}",
        "Production company substituted with distributor: NO",
        f"Final main-text figures selected: {int(figure_selection['reporting_role'].eq('main_text').sum())}",
        f"Final appendix figures registered: {int(figure_selection['reporting_role'].eq('appendix').sum())}",
        "A new independent V2 test claim still requires genuinely new prospective data: YES",
        "Model V2 overall interpretation: modest task-specific refinement, not a decisive performance breakthrough.",
        "Phase 5 model-development status: CLOSED — no retrospective retuning after the historical benchmark.",
        "",
    ])
    complete = "\n".join(lines)
    complete_path = report_dir / "phase5e_reports_complete.txt"
    complete_path.write_text(complete, encoding="utf-8", newline="\n"); outputs.append(complete_path)
    manifest_path = report_dir / "phase5e_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)
    print(complete, end="")


if __name__ == "__main__":
    main()
