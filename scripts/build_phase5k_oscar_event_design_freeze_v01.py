from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.config import load_project_config
from dmc_thesis.phase5k import (
    PHASE5K_V01_VERSION, PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX, RESOLVED_IDENTITY_STATUSES,
    academy_registry_from_source_manifest_v01, build_identity_crosswalk_v01,
    apply_identity_overrides_v01, apply_event_film_outside_backbone_exceptions_v01,
    build_first_win_event_registry_v01,
    add_event_support_counts_v01, build_control_registry_v01, summarize_phase5k_v01,
    assert_outcome_blind_v01,
)
from dmc_thesis.reproducibility import (
    verify_output_hash_manifest, write_csv_deterministic, write_json_deterministic,
    write_output_hash_manifest,
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)


def main() -> None:
    config = load_project_config(ROOT / "config" / "project.yaml")
    cfg = config["phase5k"]["oscar_event_design_freeze_v01"]

    # Continuity/reproducibility checks only; Phase 5K does not use Phase 5J reception outputs.
    p5j_manifest = ROOT / cfg["phase5j_output_hash_manifest"]
    if p5j_manifest.is_file():
        verify_output_hash_manifest(p5j_manifest, relative_to=ROOT)
    p1a_manifest = ROOT / cfg["phase1a_output_hash_manifest"]
    verify_output_hash_manifest(p1a_manifest, relative_to=ROOT)

    source_manifest_path = ROOT / cfg["academy_source"]["source_page_manifest"]
    source_manifest = _read_csv(source_manifest_path)
    raw_root = ROOT / cfg["academy_source"]["raw_html_dir"]
    academy = academy_registry_from_source_manifest_v01(source_manifest, raw_root)

    person_links = pd.read_csv(ROOT / cfg["input_person_links"], compression="gzip", low_memory=False)
    metadata = pd.read_csv(ROOT / cfg["input_metadata_backbone"], compression="gzip", low_memory=False)
    assert_outcome_blind_v01(academy, person_links, metadata)

    crosswalk, manual = build_identity_crosswalk_v01(
        academy, person_links, metadata,
        analysis_year_min=int(cfg["crosswalk_award_year_min"]),
        analysis_year_max=int(cfg["crosswalk_award_year_max"]),
    )
    overrides_path = ROOT / cfg["identity_overrides_file"]
    overrides = pd.read_csv(overrides_path) if overrides_path.is_file() else pd.DataFrame()
    crosswalk = apply_identity_overrides_v01(crosswalk, overrides, person_links, metadata)
    exceptions_path = ROOT / cfg["event_film_exceptions_file"]
    exceptions = pd.read_csv(exceptions_path) if exceptions_path.is_file() else pd.DataFrame()
    crosswalk = apply_event_film_outside_backbone_exceptions_v01(
        crosswalk, exceptions, person_links, metadata
    )
    resolved_statuses = set(RESOLVED_IDENTITY_STATUSES)
    manual = crosswalk[~crosswalk["identity_resolution_status"].isin(resolved_statuses)].copy()
    manual_cols = [
        "academy_record_id", "academy_award_year", "award_category", "academy_nominee_name",
        "academy_film_title", "winner_flag", "identity_resolution_status", "candidate_pair_count",
    ]
    manual = manual[manual_cols].copy()
    manual["review_action"] = "manual_identity_and_event_film_adjudication"

    events = build_first_win_event_registry_v01(academy, crosswalk)
    events = add_event_support_counts_v01(events, person_links, metadata)
    controls = build_control_registry_v01(events, academy, crosswalk, person_links, metadata)

    event_exclusions = events[[
        "event_id", "academy_award_year", "award_category", "academy_nominee_name",
        "academy_film_title", "film_id", "imdb_event_film_id",
    ]].copy()
    event_exclusions["exclusion_reason"] = "oscar_nominated_event_film_excluded_from_pre_and_post"

    support_audit = events[[
        "event_id", "academy_award_year", "academy_nominee_name", "identity_resolution_status",
        "identity_resolved", "pre_start_year", "pre_end_year", "washout_year", "post_start_year",
        "post_end_year", "pre_acting_film_count", "post_acting_film_count", "primary_support_eligible",
    ]].copy()

    summary_obj = summarize_phase5k_v01(academy, crosswalk, events, controls)
    focal_crosswalk = crosswalk[crosswalk["academy_award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX)]
    focal_unresolved = int((~focal_crosswalk["identity_resolution_status"].isin(resolved_statuses)).sum())
    unresolved_events = int((~events["identity_resolved"].astype(bool)).sum()) if len(events) else 0
    unresolved_controls = int((controls["control_identity_resolution_status"].isin(["unresolved", "ambiguous"])).sum()) if len(controls) else 0
    design_freeze_ready = bool(unresolved_events == 0 and unresolved_controls == 0)

    report_dir = ROOT / cfg["outputs"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = [source_manifest_path]
    tables = {
        "phase5k_v01_academy_acting_registry.csv": academy,
        "phase5k_v01_identity_crosswalk.csv": crosswalk,
        "phase5k_v01_identity_manual_review_queue.csv": manual,
        "phase5k_v01_first_win_event_registry.csv": events,
        "phase5k_v01_event_film_exclusions.csv": event_exclusions,
        "phase5k_v01_control_registry.csv": controls,
        "phase5k_v01_support_audit.csv": support_audit,
    }
    for name, df in tables.items():
        path = report_dir / name
        write_csv_deterministic(df, path)
        outputs.append(path)

    protocol = {
        "version": PHASE5K_V01_VERSION,
        "official_source": "Academy Awards Database",
        "primary_event": "first_competitive_acting_oscar_win",
        "primary_full_horizon_award_years": [PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX],
        "pre_window": "award_year_minus_4_through_award_year_excluding_nominated_event_film",
        "washout": "award_year_plus_1",
        "post_window": "award_year_plus_2_through_award_year_plus_6",
        "minimum_support": {"pre_acting_films": 3, "post_acting_films": 3},
        "comparison_controls": "same_award_year_same_category_nonwinning_nominees",
        "event_film_outside_backbone_policy": "manual/frozen-IMDb verified event film may remain outside frozen Phase 1A; an explicitly verified IMDb person may also be outside Phase 1A and is then support-ineligible by construction",
        "control_contamination": "exclude_prior_acting_winners_and_controls_winning_through_focal_post_horizon",
        "reception_outcomes_loaded": False,
        "reception_comparisons_performed": 0,
        "estimator_model_fits": 0,
        "causal_oscar_effect_claim_allowed": False,
    }
    compliance = {
        "academy_source_hashes_verified": True,
        "phase1a_identity_inputs_hash_verified": True,
        "rt_critic_scores_read": False,
        "rt_audience_scores_read": False,
        "rt_score_gap_read": False,
        "reception_comparisons_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "phase6_work_modified": False,
        "causal_interpretation_allowed": False,
        "unresolved_identities_routed_to_manual_review": True,
        "design_freeze_ready_for_v02": design_freeze_ready,
    }
    summary = {
        "version": PHASE5K_V01_VERSION,
        "academy_acting_records": summary_obj.academy_acting_records,
        "crosswalk_records_1974_2016": int(len(focal_crosswalk)),
        "focal_unresolved_crosswalk_records": focal_unresolved,
        "first_win_events_1974_2016": summary_obj.first_win_events,
        "resolved_first_win_events": summary_obj.resolved_first_win_events,
        "primary_support_eligible_events": summary_obj.primary_support_events,
        "candidate_controls": summary_obj.candidate_controls,
        "eligible_controls": summary_obj.eligible_controls,
        "unresolved_event_identities": unresolved_events,
        "unresolved_control_identities": unresolved_controls,
        "design_freeze_ready_for_v02": design_freeze_ready,
        "reception_comparisons_performed": 0,
        "estimator_model_fits_performed": 0,
    }
    for name, payload in (
        ("phase5k_v01_analysis_protocol.json", protocol),
        ("phase5k_v01_design_compliance.json", compliance),
        ("phase5k_v01_summary.json", summary),
    ):
        path = report_dir / name
        write_json_deterministic(payload, path)
        outputs.append(path)

    complete = report_dir / "phase5k_reports_complete.txt"
    complete.write_text(
        "PASS — Phase 5K v0.1.3 Oscar acting-winner enrichment/event-study identity-closeout/design-freeze build complete.\n"
        f"Official Academy acting records parsed: {len(academy):,}\n"
        f"First-win events in primary 1974–2016 horizon: {len(events):,}\n"
        f"Resolved first-win event identities: {summary_obj.resolved_first_win_events:,}/{len(events):,}\n"
        f"Primary >=3 pre / >=3 post support-eligible winner events: {summary_obj.primary_support_events:,}\n"
        f"Candidate same-year/category controls: {len(controls):,}\n"
        f"Eligible uncontaminated controls with support: {summary_obj.eligible_controls:,}\n"
        f"Focal unresolved Academy→IMDb records: {focal_unresolved:,}\n"
        f"Design freeze ready for Phase 5K v0.2: {'YES' if design_freeze_ready else 'NO — manual identity review remains'}\n"
        "RT critic/audience/score-gap outcomes read: NO\n"
        "Reception comparisons performed: 0\n"
        "Estimator model fits performed: 0\n"
        "Causal Oscar-effect interpretation allowed: NO\n",
        encoding="utf-8", newline="\n",
    )
    outputs.append(complete)
    hash_manifest = report_dir / "phase5k_v01_output_hashes.json"
    write_output_hash_manifest(outputs, hash_manifest, relative_to=ROOT)

    print("PASS — Phase 5K v0.1.3 Oscar acting-winner enrichment/event-study identity closeout/design freeze complete.")
    print(f"Official Academy acting records parsed: {len(academy):,}")
    print(f"First-win events in primary 1974–2016 horizon: {len(events):,}")
    print(f"Resolved first-win event identities: {summary_obj.resolved_first_win_events:,}/{len(events):,}")
    print(f"Primary support-eligible winner events: {summary_obj.primary_support_events:,}")
    print(f"Candidate controls: {len(controls):,}; eligible uncontaminated controls: {summary_obj.eligible_controls:,}")
    print(f"Focal unresolved Academy→IMDb records: {focal_unresolved:,}")
    print(f"Design freeze ready for v0.2: {'YES' if design_freeze_ready else 'NO — complete manual identity review first'}")
    print("RT reception outcomes read: NO")
    print("Reception comparisons performed: 0")


if __name__ == "__main__":
    main()
