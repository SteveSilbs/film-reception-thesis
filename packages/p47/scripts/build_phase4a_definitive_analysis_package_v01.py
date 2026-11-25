from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase4a import (
    APPENDIX_FIGURE_KEYS,
    MAIN_FIGURE_KEYS,
    figure_selection_registry_v01,
    interpretation_guide_markdown_v01,
    key_drift_table_v01,
    limitations_registry_v01,
    locked_final_performance_table_v01,
    methods_analysis_audit_table_v01,
    phase4a_compliance_v01,
    population_temporal_design_table_v01,
    primary_class_performance_table_v01,
    probability_decision_closeout_table_v01,
    research_question_evidence_matrix_v01,
    results_registry_v01,
    review_support_reliability_table_v01,
    stable_predictive_characteristics_table_v01,
    target_definition_robustness_table_v01,
    validate_phase4a_handoff_v01,
    copy_selected_figures_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path)
    outputs.append(path)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase4a"]["definitive_package_v01"]

    phase3a_manifest = ROOT / pcfg["phase3a_output_hash_manifest"]
    phase3b_manifest = ROOT / pcfg["phase3b_output_hash_manifest"]
    phase3c_manifest = ROOT / pcfg["phase3c_output_hash_manifest"]
    for manifest in [phase3a_manifest, phase3b_manifest, phase3c_manifest]:
        verify_output_hash_manifest(manifest, relative_to=ROOT)

    p3b_compliance = _load_json(ROOT / pcfg["input_phase3b_compliance"])
    p3c_compliance = _load_json(ROOT / pcfg["input_phase3c_compliance"])
    p3c_summary = _load_json(ROOT / pcfg["input_phase3c_summary"])
    validate_phase4a_handoff_v01(p3b_compliance, p3c_compliance, p3c_summary)

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    table_dir = report_dir / "tables"
    figure_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    p3a_summary = _load_json(ROOT / pcfg["input_phase3a_summary"])
    population = population_temporal_design_table_v01(
        corpus_rows=int(p3a_summary["film_rows_in_provisional_corpus"]),
        validation_rows=int(p3a_summary["validation_rows_analyzed"]),
        final_test_rows=int(p3a_summary["final_test_rows_analyzed"]),
    )
    _write_csv(population, table_dir / "table01_population_temporal_design.csv", outputs)

    primary_results = pd.read_csv(ROOT / pcfg["input_primary_results_table"])
    final_test_metrics = pd.read_csv(ROOT / pcfg["input_final_test_metrics"])
    locked_final = locked_final_performance_table_v01(primary_results, final_test_metrics)
    _write_csv(locked_final, table_dir / "table02_locked_final_performance.csv", outputs)

    per_class = pd.read_csv(ROOT / pcfg["input_final_test_per_class_metrics"])
    primary_classes = primary_class_performance_table_v01(per_class)
    _write_csv(primary_classes, table_dir / "table03_primary_class_performance.csv", outputs)

    drift = key_drift_table_v01(pd.read_csv(ROOT / pcfg["input_key_drift_table"]))
    _write_csv(drift, table_dir / "table04_key_temporal_drift.csv", outputs)

    target_robustness = target_definition_robustness_table_v01(pd.read_csv(ROOT / pcfg["input_gap_threshold_sensitivity_scores"]))
    _write_csv(target_robustness, table_dir / "table05_target_definition_robustness.csv", outputs)

    review_support = review_support_reliability_table_v01(pd.read_csv(ROOT / pcfg["input_review_support_sensitivity"]))
    _write_csv(review_support, table_dir / "table06_review_support_reliability.csv", outputs)

    stability_raw = pd.read_csv(ROOT / pcfg["input_permutation_importance_stability"])
    stable_features = stable_predictive_characteristics_table_v01(stability_raw, top_n=int(pcfg.get("stable_feature_rows", 10)))
    _write_csv(stable_features, table_dir / "table07_stable_predictive_characteristics.csv", outputs)

    cal_metrics = pd.read_csv(ROOT / pcfg["input_probability_calibration_metrics"])
    threshold_transport = pd.read_csv(ROOT / pcfg["input_polarization_threshold_transport"])
    closeout = probability_decision_closeout_table_v01(cal_metrics, threshold_transport)
    _write_csv(closeout, table_dir / "table08_probability_decision_closeout.csv", outputs)

    methods = methods_analysis_audit_table_v01()
    _write_csv(methods, report_dir / "phase4a_v01_methods_analysis_audit.csv", outputs)

    limitations = limitations_registry_v01()
    _write_csv(limitations, report_dir / "phase4a_v01_limitations_registry.csv", outputs)

    rq = research_question_evidence_matrix_v01()
    _write_csv(rq, report_dir / "phase4a_v01_research_question_evidence_matrix.csv", outputs)

    p3b_fig = pd.read_csv(ROOT / pcfg["input_phase3b_figure_registry"])
    p3c_fig = pd.read_csv(ROOT / pcfg["input_phase3c_figure_registry"])
    figure_registry = figure_selection_registry_v01(p3b_fig, p3c_fig)
    _write_csv(figure_registry, report_dir / "phase4a_v01_final_figure_selection.csv", outputs)
    figure_outputs = copy_selected_figures_v01(figure_registry, ROOT, figure_dir)
    outputs.extend(figure_outputs)

    results_df, results_json = results_registry_v01(
        locked_final=locked_final,
        primary_classes=primary_classes,
        threshold_robustness=target_robustness,
        stable_features=stable_features,
        calibration_metrics=cal_metrics,
        threshold_transport=threshold_transport,
    )
    _write_csv(results_df, report_dir / "phase4a_v01_results_registry.csv", outputs)

    source_hashes = {
        "phase3a_output_hash_manifest_sha256": sha256_file(phase3a_manifest),
        "phase3b_output_hash_manifest_sha256": sha256_file(phase3b_manifest),
        "phase3c_output_hash_manifest_sha256": sha256_file(phase3c_manifest),
    }
    registry_json = {
        "phase": "Phase_4A_v0.1.1_definitive_analysis_package_reporting_freeze",
        "primary_results_authority": "Phase_2C_locked_final_test",
        "post_primary_evidence_roles": {
            "Phase_3A": "descriptive_uncertainty_error_drift",
            "Phase_3B": "interpretability_and_robustness",
            "Phase_3C": "probability_and_decision_sensitivity",
        },
        "results": results_json,
        "figure_selection": figure_registry[["figure_stem", "source_phase", "reporting_role", "role_order", "selection_rationale"]].to_dict(orient="records"),
        "research_question_matrix": rq.to_dict(orient="records"),
        "limitations": limitations.to_dict(orient="records"),
        "input_hashes": source_hashes,
    }
    registry_json_path = report_dir / "phase4a_v01_results_registry.json"
    write_json_deterministic(registry_json, registry_json_path)
    outputs.append(registry_json_path)

    guide_path = report_dir / "phase4a_v01_statistical_results_interpretation_guide.md"
    guide_path.write_text(interpretation_guide_markdown_v01(), encoding="utf-8", newline="\n")
    outputs.append(guide_path)

    compliance = phase4a_compliance_v01(
        source_hashes=source_hashes,
        main_figures=len(MAIN_FIGURE_KEYS),
        appendix_figures=len(APPENDIX_FIGURE_KEYS),
    )
    compliance_path = report_dir / "phase4a_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    outputs.append(compliance_path)

    summary = {
        "phase": "Phase_4A_v0.1.1_definitive_analysis_package_reporting_freeze",
        "canonical_table_count": 8,
        "main_text_figure_count": len(MAIN_FIGURE_KEYS),
        "appendix_figure_count": len(APPENDIX_FIGURE_KEYS),
        "total_phase3b_phase3c_figures_accounted_for": len(MAIN_FIGURE_KEYS) + len(APPENDIX_FIGURE_KEYS),
        "results_registry_rows": int(len(results_df)),
        "methods_audit_rows": int(len(methods)),
        "limitations_registry_rows": int(len(limitations)),
        "research_question_rows": int(len(rq)),
        "estimator_fits_performed": 0,
        "probability_transformations_fitted": 0,
        "threshold_searches_performed": 0,
        "new_statistical_model_development": False,
        "locked_phase2c_results_remain_authoritative": True,
        "reporting_status_after_phase4a": "definitive_analysis_package_frozen; final narrative drafting remains outside this computational phase",
        "future_scope_corrected_analysis": "separate_versioned_population_reproducibility_only",
        "input_hashes": source_hashes,
    }
    summary_path = report_dir / "phase4a_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    outputs.append(summary_path)

    manifest = report_dir / "phase4a_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest, relative_to=ROOT)

    print("PASS — Phase 4A v0.1.1 reporting-clarity hotfix & definitive analysis package freeze complete.")
    print("Canonical final tables generated: 8")
    print(f"Phase 3B/3C figures assigned to main text: {len(MAIN_FIGURE_KEYS)}")
    print(f"Phase 3B/3C figures assigned to appendix: {len(APPENDIX_FIGURE_KEYS)}")
    print(f"All Phase 3B/3C figures accounted for: {len(MAIN_FIGURE_KEYS) + len(APPENDIX_FIGURE_KEYS)}")
    print(f"Machine-readable results registry rows: {len(results_df)}")
    print(f"Methods/analysis audit rows: {len(methods)}")
    print(f"Limitations registry rows: {len(limitations)}")
    print(f"Research-question/evidence rows: {len(rq)}")
    print("Estimator model fits performed: 0")
    print("Probability transformations fitted: 0")
    print("Threshold searches performed: 0")
    print("New model/feature/hyperparameter selection performed: NO")
    print("Official Phase 2C primary/final-test results changed: NO")
    print("Phase 3A/3B/3C sensitivity results promoted to primary status: NO")
    print("Interpretation guide status: analytical scaffold only — not submission-ready thesis prose")
    print("Predictive model development remains: CLOSED")


if __name__ == "__main__":
    main()
