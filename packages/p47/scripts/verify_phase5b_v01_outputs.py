from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    report_dir = ROOT / "reports" / "phase5b"
    manifest = report_dir / "phase5b_v01_output_hashes.json"
    verify_output_hash_manifest(manifest, relative_to=ROOT)

    summary = json.loads((report_dir / "phase5b_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5b_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase5b_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    associations = pd.read_csv(report_dir / "phase5b_v01_predictor_associations.csv")
    interaction = pd.read_csv(report_dir / "phase5b_v01_interaction_temporal_stability.csv")
    metrics = pd.read_csv(report_dir / "phase5b_v01_m0_v1_crossfit_fold_metrics.csv")
    figures = pd.read_csv(report_dir / "phase5b_v01_figure_registry.csv")
    mixed = pd.read_csv(report_dir / "phase5b_v01_mixed_effects_variance_components.csv")

    if int(summary.get("development_rows", -1)) != 11299:
        raise ValueError("Phase 5B summary does not contain the frozen 11,299-row development population")
    if int(summary.get("development_year_end", -1)) != 2018:
        raise ValueError("Phase 5B summary extends beyond the frozen 2018 development boundary")
    if int(summary.get("historical_benchmark_2019_2023_rows_materialized", -1)) != 0:
        raise ValueError("Phase 5B materialized 2019-2023 rows")
    if bool(summary.get("model_v2_candidate_selection_performed")):
        raise ValueError("Phase 5B improperly performed Model V2 candidate selection")
    if int(summary.get("model_v2_selection_eligible_candidate_fits", -1)) != 0:
        raise ValueError("Phase 5B improperly fit selection-eligible Model V2 candidates")
    if int(summary.get("diagnostic_m0_v1_predictive_estimator_fits", -1)) != 15:
        raise ValueError("Phase 5B expected exactly 15 diagnostic M0/V1 cross-fit estimator fits")
    if len(metrics) != 15 or metrics["selection_eligible"].astype(bool).any():
        raise ValueError("Phase 5B M0 cross-fit metric registry is incomplete or marked selection-eligible")
    if metrics["fold_id"].nunique() != 5 or metrics["task_id"].nunique() != 3:
        raise ValueError("Phase 5B M0 cross-fit did not cover five folds and three tasks")
    if len(associations) != 2016:
        raise ValueError(f"Phase 5B expected 2,016 pairwise associations among 64 predictors; observed {len(associations)}")
    if int(interaction["interaction_family"].nunique()) != 7:
        raise ValueError("Phase 5B interaction diagnostics do not cover all seven predeclared families")
    if int(protocol.get("crossfit_predictive_estimator_fits", -1)) != 15:
        raise ValueError("Phase 5B analysis protocol does not freeze exactly 15 diagnostic cross-fit fits")
    if bool(protocol.get("historical_benchmark_2019_2023_access_for_analysis")):
        raise ValueError("Phase 5B analysis protocol permits 2019-2023 access")
    if bool(compliance.get("model_v2_candidate_selection_performed")):
        raise ValueError("Phase 5B design compliance reports candidate selection")
    if int(compliance.get("selection_eligible_M1_M2_M3_M4_fits_performed", -1)) != 0:
        raise ValueError("Phase 5B design compliance reports M1-M4 fits")
    if not bool(compliance.get("crossfit_reference_hyperparameters_reused_without_retuning")):
        raise ValueError("Phase 5B did not preserve frozen V1 cross-fit hyperparameters")
    if bool(compliance.get("reception_atlas_executed")):
        raise ValueError("Phase 5B executed the post-freeze Reception Atlas prematurely")
    if bool(compliance.get("classical_cooks_d_labeled_as_HGB_influence")):
        raise ValueError("Phase 5B mislabels classical Cook's D as HGB influence")
    if bool(compliance.get("covariate_adjusted_results_labeled_causal")):
        raise ValueError("Phase 5B improperly labels adjusted associations as causal")
    if len(figures) != 5 or figures["uses_2019_2023"].astype(bool).any():
        raise ValueError("Phase 5B figure registry is incomplete or includes 2019-2023")
    if set(mixed["outcome"].astype(str)) != {"raw_score_gap", "core37_OLS_residual_score_gap"}:
        raise ValueError("Phase 5B mixed-effects variance-component audit is incomplete")

    print("PASS — all Phase 5B v0.1 output hashes and development-only diagnostic guardrails verified.")


if __name__ == "__main__":
    main()
