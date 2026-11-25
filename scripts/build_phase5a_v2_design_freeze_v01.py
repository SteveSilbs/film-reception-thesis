from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5a import (
    PHASE5A_V01_VERSION,
    candidate_model_registry_v01,
    design_freeze_payload_v01,
    diagnostic_analysis_registry_v01,
    interaction_registry_v01,
    period_role_registry_v01,
    phase5a_compliance_v01,
    predictor_set_registry_v01,
    reception_atlas_plan_v01,
    redundancy_policy_v01,
    selection_policy_v01,
    task_registry_v01,
    temporal_fold_registry_v01,
    validate_phase5a_handoff_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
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
    pcfg = cfg["phase5a"]["v2_design_freeze_v01"]

    # The Git archive contains platform-sensitive copied SVGs whose bytes may differ
    # from the original Phase 4A manifest after checkout. Phase 5A therefore verifies
    # the authoritative Phase 4A JSON handoff files against their individual records
    # in that manifest, while pinning the manifest itself. Phase 5B must separately
    # verify the processed Phase 1 handoff in the execution checkout before reading data.
    phase4a_manifest = ROOT / pcfg["phase4a_output_hash_manifest"]
    phase4a_manifest_payload = _load_json(phase4a_manifest)

    p4_compliance_path = ROOT / pcfg["input_phase4a_compliance"]
    p4_summary_path = ROOT / pcfg["input_phase4a_summary"]
    p1b_summary_path = ROOT / pcfg["input_phase1b_summary"]
    p1b_registry_path = ROOT / pcfg["input_predictor_registry"]
    p1c_design_path = ROOT / pcfg["input_phase1c_design_freeze"]

    records = {record["path"]: record for record in phase4a_manifest_payload.get("files", [])}
    for authoritative_path in [p4_compliance_path, p4_summary_path]:
        rel = authoritative_path.relative_to(ROOT).as_posix()
        record = records.get(rel)
        if record is None:
            raise ValueError(f"Phase 4A manifest does not contain authoritative handoff file: {rel}")
        if sha256_file(authoritative_path) != record["sha256"] or authoritative_path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"Phase 4A authoritative handoff integrity mismatch: {rel}")

    p4_compliance = _load_json(p4_compliance_path)
    p4_summary = _load_json(p4_summary_path)
    p1b_summary = _load_json(p1b_summary_path)
    p1c_design = _load_json(p1c_design_path)
    validate_phase5a_handoff_v01(
        phase4a_compliance=p4_compliance,
        phase4a_summary=p4_summary,
        phase1b_summary=p1b_summary,
        phase1c_design=p1c_design,
    )

    registry = pd.read_csv(p1b_registry_path)

    source_hashes = {
        "phase4a_output_hash_manifest_sha256": sha256_file(phase4a_manifest),
        "phase4a_design_compliance_sha256": sha256_file(p4_compliance_path),
        "phase4a_summary_sha256": sha256_file(p4_summary_path),
        "phase1b_summary_sha256": sha256_file(p1b_summary_path),
        "phase1b_predictor_eligibility_registry_sha256": sha256_file(p1b_registry_path),
        "phase1c_design_freeze_sha256": sha256_file(p1c_design_path),
    }

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    tables = [
        ("phase5a_v01_temporal_fold_registry.csv", temporal_fold_registry_v01()),
        ("phase5a_v01_period_role_registry.csv", period_role_registry_v01()),
        ("phase5a_v01_task_registry.csv", task_registry_v01()),
        ("phase5a_v01_predictor_set_registry.csv", predictor_set_registry_v01(registry)),
        ("phase5a_v01_interaction_registry.csv", interaction_registry_v01()),
        ("phase5a_v01_redundancy_policy.csv", redundancy_policy_v01()),
        ("phase5a_v01_candidate_model_registry.csv", candidate_model_registry_v01()),
        ("phase5a_v01_diagnostic_analysis_registry.csv", diagnostic_analysis_registry_v01()),
        ("phase5a_v01_reception_atlas_plan.csv", reception_atlas_plan_v01()),
    ]
    for filename, df in tables:
        _write_csv(df, report_dir / filename, outputs)

    freeze = design_freeze_payload_v01(source_hashes=source_hashes)
    freeze_path = report_dir / "phase5a_v01_design_freeze.json"
    write_json_deterministic(freeze, freeze_path)
    outputs.append(freeze_path)

    compliance = phase5a_compliance_v01(source_hashes=source_hashes)
    compliance_path = report_dir / "phase5a_v01_design_compliance.json"
    write_json_deterministic(compliance, compliance_path)
    outputs.append(compliance_path)

    summary = {
        "phase": PHASE5A_V01_VERSION,
        "design_frozen": True,
        "estimator_model_fits_performed": 0,
        "temporal_fold_count": int(len(temporal_fold_registry_v01())),
        "candidate_registry_rows": int(len(candidate_model_registry_v01())),
        "predictor_set_count": int(len(predictor_set_registry_v01(registry))),
        "interaction_family_count": int(len(interaction_registry_v01())),
        "diagnostic_analysis_count": int(len(diagnostic_analysis_registry_v01())),
        "reception_atlas_plan_rows": int(len(reception_atlas_plan_v01())),
        "selection_data_end_year": 2018,
        "historical_benchmark_period": "2019-2023",
        "historical_benchmark_status": "previously_exposed_post_primary_historical_benchmark",
        "historical_benchmark_eligible_for_v2_selection": False,
        "new_independent_v2_test_claim_available_from_existing_corpus": False,
        "prospective_confirmation_required": True,
        "phase5a_target_access_for_model_selection": False,
        "phase5a_model_selection_performed": False,
        "reception_atlas_influences_v2_selection": False,
        "selection_policy": selection_policy_v01(),
        "input_hashes": source_hashes,
        "next_stage": "Phase_5B_development_only_diagnostics_under_frozen_design",
    }
    summary_path = report_dir / "phase5a_v01_summary.json"
    write_json_deterministic(summary, summary_path)
    outputs.append(summary_path)

    complete_text = "\n".join([
        "PASS — Phase 5A v0.1 Diagnostic-Driven Model V2 experimental-design freeze complete.",
        "Estimator model fits performed: 0",
        "Model V2 candidate selection performed: NO",
        "2019-2023 accessed for Model V2 candidate selection: NO",
        "2019-2023 status: PREVIOUSLY EXPOSED POST-PRIMARY HISTORICAL BENCHMARK",
        "Candidate-selection chronology: 1970-2018 only via five expanding temporal folds",
        "Core Phase 1B predictors frozen: 37",
        "Secondary Phase 1B predictors frozen: 27",
        "Expanded base predictor set frozen: 64",
        f"Predeclared interaction families frozen: {len(interaction_registry_v01())}",
        f"Candidate/companion registry rows frozen: {len(candidate_model_registry_v01())}",
        f"Diagnostic-analysis registry rows frozen: {len(diagnostic_analysis_registry_v01())}",
        f"Reception Atlas plan rows frozen: {len(reception_atlas_plan_v01())}",
        "Reception Atlas may influence Model V2 selection: NO",
        "Production company may be silently substituted with distributor: NO",
        "Original Phase 2C Model V1 results changed: NO",
        "Original Phase 0-4A artifacts modified by build script: NO",
        "A new independent V2 test claim requires genuinely new prospective data: YES",
        "Next stage: Phase 5B development-only diagnostics under this frozen design.",
        "",
    ])
    complete_path = report_dir / "phase5a_reports_complete.txt"
    complete_path.write_text(complete_text, encoding="utf-8", newline="\n")
    outputs.append(complete_path)

    manifest = report_dir / "phase5a_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest, relative_to=ROOT)

    print(complete_text, end="")


if __name__ == "__main__":
    main()
