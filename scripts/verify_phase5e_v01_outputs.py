from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5e import HISTORICAL_BENCHMARK_LABEL
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5e"]["definitive_analysis_package_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir / "phase5e_v01_output_hashes.json", relative_to=ROOT)
    summary = json.loads((report_dir / "phase5e_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5e_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase5e_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    perf = pd.read_csv(report_dir / "phase5e_v01_model_v2_final_performance.csv", low_memory=False)
    specs = pd.read_csv(report_dir / "phase5e_v01_frozen_v2_specifications.csv", low_memory=False)
    figures = pd.read_csv(report_dir / "phase5e_v01_final_figure_selection.csv", low_memory=False)
    rq = pd.read_csv(report_dir / "phase5e_v01_research_question_evidence_matrix.csv", low_memory=False)
    limits = pd.read_csv(report_dir / "phase5e_v01_limitations_registry.csv", low_memory=False)
    registry = pd.read_csv(report_dir / "phase5e_v01_results_registry.csv", low_memory=False)
    audit = pd.read_csv(report_dir / "phase5e_v01_methods_analysis_audit.csv", low_memory=False)
    guide = (report_dir / "phase5e_v01_statistical_results_interpretation_guide.md").read_text(encoding="utf-8").lower()

    if len(perf) != 3 or perf["task_id"].nunique() != 3:
        raise ValueError("Phase 5E final performance table must contain exactly three tasks")
    if perf["historical_benchmark_status"].astype(str).ne(HISTORICAL_BENCHMARK_LABEL).any() or perf["new_independent_test_claim_allowed"].astype(bool).any():
        raise ValueError("Phase 5E mislabels the exposed historical benchmark")
    if len(specs) != 3 or specs["post_benchmark_retuning_allowed"].astype(bool).any():
        raise ValueError("Phase 5E frozen V2 specification registry is incomplete or permits retuning")
    if int(summary.get("estimator_model_fits_performed", -1)) != 0 or bool(summary.get("retuning_or_reselection_performed")):
        raise ValueError("Phase 5E summary reports forbidden modeling activity")
    if bool(summary.get("phase5c_frozen_v2_specifications_changed")) or bool(summary.get("new_independent_v2_test_claim_from_2019_2023_allowed")):
        raise ValueError("Phase 5E summary violates the frozen V2 / historical benchmark boundary")
    if summary.get("model_v2_overall_conclusion") != "modest_task_specific_refinement_not_decisive_breakthrough":
        raise ValueError("Phase 5E summary changed the evidence-proportional overall conclusion")
    if int(summary.get("historical_task_cis_excluding_zero", -1)) != int(perf["historical_ci_excludes_zero"].astype(bool).sum()):
        raise ValueError("Phase 5E summary CI accounting differs from canonical performance table")
    if len(rq) != 6 or set(rq["rq_id"].astype(str)) != {"RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"}:
        raise ValueError("Phase 5E research-question/evidence matrix is incomplete")
    if len(limits) < 15 or not {"historical_benchmark_exposure", "polarization_ceiling", "production_company_enrichment", "ranking_uncertainty"}.issubset(set(limits["category"].astype(str))):
        raise ValueError("Phase 5E limitations registry omits central Model V2/Atlas limitations")
    if len(registry) == 0 or not {"model_v2_performance", "atlas_divisiveness", "atlas_highest_joint_reception", "atlas_lowest_joint_reception"}.issubset(set(registry["result_family"].astype(str))):
        raise ValueError("Phase 5E machine-readable results registry is incomplete")
    if audit.loc[audit["stage"].eq("Phase 5E"), "estimator_fits"].iloc[0] != 0:
        raise ValueError("Phase 5E methods audit must record zero estimator fits")
    if figures["source_figure_id"].duplicated().any() or not {"main_text", "appendix"}.issuperset(set(figures["reporting_role"].astype(str))):
        raise ValueError("Phase 5E final figure selection is malformed")
    if "not submission-ready thesis prose" not in guide or "previously exposed post-primary historical benchmark" not in guide or "production company" not in guide:
        raise ValueError("Phase 5E interpretation guide lacks required reporting cautions")
    for key in ["phase5e_candidate_reselection_performed", "phase5e_hyperparameter_retuning_performed", "phase5e_threshold_or_calibration_tuning_performed", "phase5c_frozen_v2_specifications_modified", "phase2c_model_v1_results_modified", "historical_2019_2023_claimed_as_new_independent_test", "reception_atlas_influenced_model_v2_selection", "production_company_substituted_with_distributor", "atlas_results_labeled_causal"]:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 5E compliance violates closeout guardrail: {key}")
    if int(protocol.get("estimator_model_fits_performed", -1)) != 0 or bool(protocol.get("candidate_reselection_performed")) or bool(protocol.get("hyperparameter_retuning_performed")):
        raise ValueError("Phase 5E protocol permits modeling after closeout")
    print("PASS — all Phase 5E v0.1 definitive analysis hashes, canonical results, Atlas integration, and no-retuning closeout guardrails verified.")


if __name__ == "__main__":
    main()
