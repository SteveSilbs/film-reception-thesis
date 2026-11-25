from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase2a import TASK_SPECS
from dmc_thesis.phase5d import HISTORICAL_BENCHMARK_LABEL, PHASE5D_EXPECTED_BENCHMARK_ROWS
from dmc_thesis.reproducibility import sha256_file, verify_output_hash_manifest


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    report_dir = ROOT / "reports" / "phase5d"
    verify_output_hash_manifest(report_dir / "phase5d_v01_output_hashes.json", relative_to=ROOT)

    summary = _load_json(report_dir / "phase5d_v01_summary.json")
    compliance = _load_json(report_dir / "phase5d_v01_design_compliance.json")
    protocol = _load_json(report_dir / "phase5d_v01_benchmark_protocol.json")
    consumption = _load_json(report_dir / "phase5d_v01_historical_benchmark_consumption.json")
    lock = _load_json(report_dir / "phase5d_v01_post_benchmark_v2_lock.json")
    paired = pd.read_csv(report_dir / "phase5d_v01_paired_historical_benchmark_comparison.csv")
    annual = pd.read_csv(report_dir / "phase5d_v01_annual_historical_benchmark_comparison.csv")
    audit = pd.read_csv(report_dir / "phase5d_v01_canonical_v1_reference_audit.csv")
    v2_scores = pd.read_csv(report_dir / "phase5d_v01_v2_historical_benchmark_scores.csv")
    v1_predictions = pd.read_csv(report_dir / "phase5d_v01_canonical_v1_predictions.csv.gz", low_memory=False)
    v2_predictions = pd.read_csv(report_dir / "phase5d_v01_frozen_v2_predictions.csv.gz", low_memory=False)
    transport = pd.read_csv(report_dir / "phase5d_v01_development_to_historical_transport.csv")
    figures = pd.read_csv(report_dir / "phase5d_v01_figure_registry.csv")
    confusion = pd.read_csv(report_dir / "phase5d_v01_classification_confusion_comparison.csv")
    realized = pd.read_csv(report_dir / "phase5d_v01_frozen_v2_feature_realization.csv")

    if int(summary.get("development_rows_used_for_v2_refit", -1)) != 11299:
        raise ValueError("Phase 5D summary does not preserve the 11,299-row development refit")
    if int(summary.get("historical_benchmark_rows_evaluated", -1)) != PHASE5D_EXPECTED_BENCHMARK_ROWS:
        raise ValueError("Phase 5D summary does not preserve the 1,881-row historical benchmark")
    if summary.get("historical_benchmark_status") != HISTORICAL_BENCHMARK_LABEL:
        raise ValueError("Phase 5D summary mislabels the already-exposed historical benchmark")
    if int(summary.get("canonical_v1_reference_estimator_refits_in_phase5d", -1)) != 0:
        raise ValueError("Phase 5D improperly refit the canonical V1 reference")
    if int(summary.get("frozen_v2_pooled_estimator_fits", -1)) != 3:
        raise ValueError("Phase 5D expected exactly three frozen V2 pooled fits")
    for key in [
        "model_v2_candidate_selection_performed_in_phase5d",
        "hyperparameter_search_performed_in_phase5d",
        "retuning_after_historical_benchmark_allowed",
        "phase5c_frozen_specifications_changed",
        "historical_benchmark_result_used_to_reopen_selection",
        "reception_atlas_executed",
        "original_phase2c_model_v1_results_changed",
        "new_independent_v2_test_claim_from_2019_2023_allowed",
    ]:
        if bool(summary.get(key)):
            raise ValueError(f"Phase 5D summary violates frozen post-benchmark rule: {key}")
    if not bool(summary.get("prospective_future_data_required_for_new_independent_v2_test")):
        raise ValueError("Phase 5D summary does not require prospective data for a new independent test")

    if len(paired) != 3 or paired["task_id"].nunique() != 3 or not paired["paired_rows"].eq(PHASE5D_EXPECTED_BENCHMARK_ROWS).all():
        raise ValueError("Phase 5D paired benchmark comparison is incomplete")
    if set(paired["task_id"].astype(str)) != set(TASK_SPECS):
        raise ValueError("Phase 5D paired benchmark tasks differ from the canonical task set")
    if paired["benchmark_status"].astype(str).ne(HISTORICAL_BENCHMARK_LABEL).any():
        raise ValueError("Phase 5D paired results mislabel the historical benchmark")
    if len(annual) != 15 or annual.groupby("task_id")["release_year_us"].nunique().ne(5).any():
        raise ValueError("Phase 5D annual benchmark comparison must contain 3 tasks x 5 years")
    if set(pd.to_numeric(annual["release_year_us"], errors="raise").astype(int)) != {2019, 2020, 2021, 2022, 2023}:
        raise ValueError("Phase 5D annual comparison escaped 2019-2023")

    if len(audit) != 3 or audit["absolute_difference"].abs().gt(1e-9).any():
        raise ValueError("Phase 5D canonical V1 replay does not reproduce Phase 2C metrics")
    if audit["v1_refit_performed_in_phase5d"].astype(bool).any():
        raise ValueError("Phase 5D canonical V1 audit reports an improper refit")
    if len(v2_scores) != 3 or v2_scores["evaluation_rows"].ne(PHASE5D_EXPECTED_BENCHMARK_ROWS).any():
        raise ValueError("Phase 5D V2 score registry is incomplete")
    if v2_scores["benchmark_status"].astype(str).ne(HISTORICAL_BENCHMARK_LABEL).any():
        raise ValueError("Phase 5D V2 scores mislabel the benchmark")
    if len(realized) != 3 or realized["task_id"].nunique() != 3:
        raise ValueError("Phase 5D frozen V2 feature realization is incomplete")

    expected_prediction_rows = PHASE5D_EXPECTED_BENCHMARK_ROWS * 3
    for frame, label in [(v1_predictions, "V1"), (v2_predictions, "V2")]:
        if len(frame) != expected_prediction_rows:
            raise ValueError(f"Phase 5D {label} prediction artifact has the wrong number of rows")
        if frame.groupby("task_id")["film_id"].nunique().ne(PHASE5D_EXPECTED_BENCHMARK_ROWS).any():
            raise ValueError(f"Phase 5D {label} predictions do not contain 1,881 unique films per task")
        years = pd.to_numeric(frame["release_year_us"], errors="raise").astype(int)
        if not years.between(2019, 2023, inclusive="both").all():
            raise ValueError(f"Phase 5D {label} predictions escaped 2019-2023")

    if len(transport) != 3 or transport["benchmark_reopened_selection"].astype(bool).any():
        raise ValueError("Phase 5D development-to-benchmark transport audit is incomplete or reopens selection")
    if len(figures) != 6 or not figures["uses_2019_2023"].astype(bool).all():
        raise ValueError("Phase 5D figure registry must contain six historical-benchmark figures")
    if figures["may_influence_model_selection"].astype(bool).any():
        raise ValueError("Phase 5D historical-benchmark figures may not influence model selection")

    for task_id in ["primary_gap_direction_t10", "secondary_polarization_binary"]:
        work = confusion.loc[confusion["task_id"].eq(task_id)]
        if work["model_reference"].nunique() != 2:
            raise ValueError(f"Phase 5D confusion comparison missing V1/V2 for {task_id}")
        totals = work.groupby("model_reference")["count"].sum()
        if not totals.eq(PHASE5D_EXPECTED_BENCHMARK_ROWS).all():
            raise ValueError(f"Phase 5D confusion counts do not sum to 1,881 for {task_id}")

    if bool(protocol.get("post_benchmark_retuning_allowed")) or bool(protocol.get("benchmark_result_may_reopen_phase5c_selection")):
        raise ValueError("Phase 5D protocol improperly permits post-benchmark model changes")
    if bool(protocol.get("new_independent_test_claim_allowed_from_2019_2023")):
        raise ValueError("Phase 5D protocol improperly calls 2019-2023 a new independent test")
    if int(protocol.get("v1_refits_in_phase5d", -1)) != 0 or int(protocol.get("v2_pooled_fits_expected", -1)) != 3:
        raise ValueError("Phase 5D protocol fit accounting changed")

    if bool(consumption.get("benchmark_results_may_change_frozen_v2_specification")):
        raise ValueError("Phase 5D consumption record permits benchmark-driven specification change")
    if bool(consumption.get("hyperparameter_retuning_after_benchmark_allowed")) or bool(consumption.get("feature_changes_after_benchmark_allowed")):
        raise ValueError("Phase 5D consumption record permits post-benchmark tuning")
    if int(consumption.get("v1_estimator_refits_completed_in_phase5d", -1)) != 0:
        raise ValueError("Phase 5D consumption record reports a V1 refit")

    frozen_path = ROOT / "reports" / "phase5c" / "phase5c_v01_frozen_v2_specifications.json"
    frozen = _load_json(frozen_path)
    if lock.get("source_frozen_v2_specifications_sha256") != sha256_file(frozen_path):
        raise ValueError("Phase 5D post-benchmark lock does not point to the exact frozen Phase 5C specification")
    if bool(lock.get("specification_changed_in_phase5d")) or bool(lock.get("historical_benchmark_used_for_reselection_or_retuning")):
        raise ValueError("Phase 5D post-benchmark lock reports a forbidden change")
    if lock.get("selected_specifications") != frozen.get("selected_specifications"):
        raise ValueError("Phase 5D post-benchmark lock changed the frozen V2 specifications")

    for key in [
        "hyperparameter_search_performed",
        "candidate_reselection_performed",
        "feature_family_selection_performed",
        "classification_threshold_tuning_performed",
        "probability_calibration_performed",
        "benchmark_result_can_change_v2_specification",
        "phase5c_frozen_v2_specifications_modified",
        "phase2c_model_v1_results_modified",
        "reception_atlas_executed",
        "2019_2023_claimed_as_new_independent_test",
    ]:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 5D compliance violates the frozen benchmark protocol: {key}")
    if not bool(compliance.get("v2_specifications_were_frozen_before_2019_2023_access")):
        raise ValueError("Phase 5D compliance does not certify pre-benchmark V2 freeze")
    if not bool(compliance.get("canonical_v1_reference_reused_without_phase5d_refit")):
        raise ValueError("Phase 5D compliance does not certify immutable V1 reuse")
    if not bool(compliance.get("prospective_future_data_required_for_new_independent_v2_test")):
        raise ValueError("Phase 5D compliance does not require prospective future data")

    print("PASS — all Phase 5D v0.1 output hashes, paired historical-benchmark results, and post-benchmark lock guardrails verified.")


if __name__ == "__main__":
    main()
