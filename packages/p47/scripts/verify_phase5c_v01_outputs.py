from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5c import SELECTION_CANDIDATES
from dmc_thesis.reproducibility import verify_output_hash_manifest


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    report_dir = ROOT / "reports" / "phase5c"
    verify_output_hash_manifest(report_dir / "phase5c_v01_output_hashes.json", relative_to=ROOT)

    summary = _load_json(report_dir / "phase5c_v01_summary.json")
    compliance = _load_json(report_dir / "phase5c_v01_design_compliance.json")
    protocol = _load_json(report_dir / "phase5c_v01_competition_protocol.json")
    frozen = _load_json(report_dir / "phase5c_v01_frozen_v2_specifications.json")
    grid = pd.read_csv(report_dir / "phase5c_v01_candidate_grid.csv")
    fold_metrics = pd.read_csv(report_dir / "phase5c_v01_fold_metrics.csv")
    aggregate = pd.read_csv(report_dir / "phase5c_v01_candidate_aggregate_metrics.csv")
    within = pd.read_csv(report_dir / "phase5c_v01_within_candidate_selected_configs.csv")
    winners = pd.read_csv(report_dir / "phase5c_v01_model_v2_task_winners.csv")
    selected_predictions = pd.read_csv(report_dir / "phase5c_v01_selected_m0_v2_crossfit_predictions.csv.gz")
    paired = pd.read_csv(report_dir / "phase5c_v01_paired_development_comparison.csv")
    paired_folds = pd.read_csv(report_dir / "phase5c_v01_paired_fold_comparison.csv")
    figures = pd.read_csv(report_dir / "phase5c_v01_figure_registry.csv")
    companions = pd.read_csv(report_dir / "phase5c_v01_nonselection_companion_status.csv")

    if int(summary.get("development_rows", -1)) != 11299 or int(summary.get("development_year_end", -1)) != 2018:
        raise ValueError("Phase 5C summary does not preserve the frozen 11,299-row 1970-2018 development population")
    if int(summary.get("historical_benchmark_2019_2023_rows_materialized", -1)) != 0:
        raise ValueError("Phase 5C materialized 2019-2023 rows during selection")
    if bool(summary.get("historical_benchmark_2019_2023_used_for_selection")):
        raise ValueError("Phase 5C used 2019-2023 for selection")
    if not bool(summary.get("model_v2_candidate_selection_performed")) or not bool(summary.get("v2_specification_frozen")):
        raise ValueError("Phase 5C did not complete/freeze Model V2 selection")
    if int(summary.get("m0_reference_estimator_fits", -1)) != 15:
        raise ValueError("Phase 5C expected exactly 15 M0/V1 reference fits")
    if int(summary.get("selection_eligible_pooled_estimator_fits", -1)) != 480:
        raise ValueError("Phase 5C expected exactly 480 pooled M1-M4 selection-eligible fits")
    if int(summary.get("selection_eligible_estimator_fits_total", -1)) != 480 + int(summary.get("m4_release_regime_expert_estimator_fits", -1)):
        raise ValueError("Phase 5C total selection-eligible fit accounting is inconsistent")
    if bool(summary.get("retuning_after_phase5d_historical_benchmark_allowed")):
        raise ValueError("Phase 5C improperly allows retuning after the historical benchmark")
    if bool(summary.get("reception_atlas_executed")):
        raise ValueError("Phase 5C prematurely executed the Reception Atlas")

    if len(grid) != 96 or grid.groupby(["task_id", "candidate_id"]).size().ne(8).any():
        raise ValueError("Phase 5C candidate grid is not the frozen 3 x 4 x 8 design")
    if set(grid["candidate_id"].astype(str)) != set(SELECTION_CANDIDATES):
        raise ValueError("Phase 5C grid candidate set differs from the Phase 5A freeze")
    if len(fold_metrics) != 495:
        raise ValueError(f"Phase 5C expected 495 fold-metric rows (15 M0 + 480 candidate); observed {len(fold_metrics)}")
    if len(fold_metrics.loc[fold_metrics["candidate_id"].eq("M0_v1_exact_reference")]) != 15:
        raise ValueError("Phase 5C M0 fold metrics are incomplete")
    selection_rows = fold_metrics.loc[fold_metrics["selection_eligible"].astype(bool)]
    if len(selection_rows) != 480 or selection_rows["fold_id"].nunique() != 5:
        raise ValueError("Phase 5C selection-eligible fold metrics are incomplete")
    if len(aggregate) != 99:
        raise ValueError("Phase 5C aggregate registry should contain 3 M0 + 96 candidate configurations")
    if len(within) != 12 or len(winners) != 3:
        raise ValueError("Phase 5C selected-config or task-winner registry has the wrong size")
    if not set(winners["candidate_id"].astype(str)).issubset(set(SELECTION_CANDIDATES)):
        raise ValueError("Phase 5C task winner is not selection-eligible")
    if winners["task_id"].nunique() != 3:
        raise ValueError("Phase 5C did not freeze one task-specific Model V2 winner per task")

    years = pd.to_numeric(selected_predictions["release_year_us"], errors="raise")
    if years.max() > 2018:
        raise ValueError("Phase 5C selected prediction artifact contains post-2018 rows")
    if set(selected_predictions["candidate_id"].astype(str)) - ({"M0_v1_exact_reference"} | set(winners["candidate_id"].astype(str))):
        raise ValueError("Phase 5C selected prediction artifact contains nonselected candidate predictions")
    if len(paired) != 3 or len(paired_folds) != 15:
        raise ValueError("Phase 5C paired M0/V2 comparison output is incomplete")
    if paired["paired_rows"].le(0).any():
        raise ValueError("Phase 5C paired development comparison has empty tasks")
    if len(figures) != 6 or figures["uses_2019_2023"].astype(bool).any():
        raise ValueError("Phase 5C figure registry is incomplete or uses 2019-2023")
    if len(companions) != 3 or companions["selection_eligible"].astype(bool).any() or companions["executed_as_phase5c_predictive_candidate"].astype(bool).any():
        raise ValueError("Phase 5C nonselection companion accounting is incomplete or improperly selection-eligible")

    if bool(protocol.get("historical_benchmark_2019_2023_access_for_selection")):
        raise ValueError("Phase 5C protocol permits historical-benchmark selection access")
    if int(protocol.get("base_selection_eligible_pooled_fits_expected", -1)) != 480:
        raise ValueError("Phase 5C protocol does not freeze 480 pooled candidate fits")
    if protocol.get("candidate_tie_order") != ["M1", "M3", "M2", "M4"]:
        raise ValueError("Phase 5C tie order differs from Phase 5A")
    if not bool(compliance.get("candidate_selection_uses_only_1970_2018")):
        raise ValueError("Phase 5C compliance does not certify development-only selection")
    if not bool(compliance.get("v2_specification_frozen_before_phase5d")):
        raise ValueError("Phase 5C compliance does not freeze V2 before Phase 5D")
    if not bool(compliance.get("P3_base_redundancy_uses_frozen_phase5b_fold_local_target_blind_selection")):
        raise ValueError("Phase 5C P3 base-pruning handoff is not compliant")
    if bool(compliance.get("reception_atlas_executed")):
        raise ValueError("Phase 5C compliance reports premature Reception Atlas execution")
    if bool(frozen.get("historical_benchmark_viewed_for_phase5c_selection")):
        raise ValueError("Frozen V2 specification reports viewing the exposed benchmark")
    if set(frozen.get("selected_specifications", {})) != set(winners["task_id"].astype(str)):
        raise ValueError("Frozen V2 task specifications do not match the task-winner table")

    print("PASS — all Phase 5C v0.1 output hashes, selection records, and pre-benchmark guardrails verified.")


if __name__ == "__main__":
    main()
