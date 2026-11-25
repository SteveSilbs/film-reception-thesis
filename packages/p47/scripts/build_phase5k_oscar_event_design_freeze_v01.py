from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5k import (
    PHASE5K_V01_VERSION,
    EXPECTED_FILM_ROWS,
    PRIMARY_AWARD_YEAR_MIN,
    PRIMARY_AWARD_YEAR_MAX,
    MIN_PRE_FILMS,
    MIN_POST_FILMS,
    parse_academy_source_snapshot_v01,
    build_outcome_blind_crosswalk_v01,
    build_first_win_event_registry_v01,
    add_event_support_counts_v01,
    build_candidate_control_registry_v01,
    phase5k_design_compliance_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _expected_hash_for(manifest_path: Path, relative_path: str) -> str:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    hits = [r for r in payload.get("files", []) if r.get("path") == relative_path]
    if len(hits) != 1:
        raise ValueError(f"Phase 5K expected exactly one hash record for {relative_path} in {manifest_path}")
    return str(hits[0]["sha256"])


def _verify_pinned_input(path: Path, manifest_path: Path) -> str:
    rel = path.relative_to(ROOT).as_posix()
    expected = _expected_hash_for(manifest_path, rel)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"Phase 5K frozen input hash mismatch for {rel}: expected {expected}, observed {observed}")
    return observed


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5k"]["oscar_acting_event_design_freeze_v01"]
    rd = ROOT / pcfg["outputs"]["report_dir"]
    rd.mkdir(parents=True, exist_ok=True)

    source_manifest_path = ROOT / pcfg["academy_source_manifest"]
    if not source_manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {source_manifest_path}. Run scripts/fetch_phase5k_academy_acting_records_v01.py first."
        )
    source_manifest = pd.read_csv(source_manifest_path)
    expected_pages = int(pcfg["academy_expected_html_pages"])
    if len(source_manifest) != expected_pages:
        raise ValueError(f"Phase 5K requires {expected_pages} Academy source pages; observed {len(source_manifest)}")
    academy = parse_academy_source_snapshot_v01(source_manifest, root=ROOT)

    links_path = ROOT / pcfg["input_person_links"]
    meta_path = ROOT / pcfg["input_metadata_backbone"]
    p1_manifest = ROOT / pcfg["phase1a_output_hash_manifest"]
    links_hash = _verify_pinned_input(links_path, p1_manifest)
    meta_hash = _verify_pinned_input(meta_path, p1_manifest)
    person_links = pd.read_csv(links_path, compression="gzip", low_memory=False)
    metadata = pd.read_csv(meta_path, compression="gzip", low_memory=False)

    # No Phase 1C outcomes are loaded anywhere in this script.
    crosswalk_all, queue_all = build_outcome_blind_crosswalk_v01(
        academy, person_links, metadata, expected_film_rows=int(pcfg["expected_film_rows"])
    )
    primary_mask = crosswalk_all["award_year"].astype(int).between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX)
    crosswalk_primary = crosswalk_all.loc[primary_mask].copy().reset_index(drop=True)
    queue_primary = queue_all[queue_all["award_year"].astype(int).between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX)].copy().reset_index(drop=True)

    events_all = build_first_win_event_registry_v01(crosswalk_all)
    events_primary = events_all[events_all["primary_full_horizon_year_eligible"].astype(bool)].copy().reset_index(drop=True)
    events_primary = add_event_support_counts_v01(events_primary, person_links, metadata)
    controls = build_candidate_control_registry_v01(crosswalk_all, events_primary, person_links, metadata)

    critical_event_unresolved = int((events_primary["person_id"].astype(str).eq("") | ~events_primary["event_film_resolution_status"].isin([
        "UNIQUE_FROZEN_TITLE_YEAR_PERSON_MATCH", "MANUAL_IMDB_EVENT_FILM_OVERRIDE", "VERIFIED_OUTSIDE_PHASE1A_BACKBONE"
    ])).sum()) if len(events_primary) else 0
    critical_control_unresolved = int((~controls["control_person_resolved"].astype(bool)).sum()) if len(controls) else 0
    design_ready = bool(critical_event_unresolved == 0 and critical_control_unresolved == 0 and len(queue_primary) == 0)

    outputs: list[Path] = []
    tables = {
        "phase5k_v01_academy_acting_records.csv": academy,
        "phase5k_v01_academy_imdb_crosswalk_1974_2016.csv": crosswalk_primary,
        "phase5k_v01_identity_manual_review_queue.csv": queue_primary,
        "phase5k_v01_first_win_event_registry.csv": events_primary,
        "phase5k_v01_candidate_controls.csv": controls,
    }
    for name, df in tables.items():
        p = rd / name
        write_csv_deterministic(df, p)
        outputs.append(p)

    compliance = phase5k_design_compliance_v01()
    compliance.update({
        "academy_source_manifest_verified": True,
        "phase1a_person_links_hash_verified": links_hash,
        "phase1a_metadata_hash_verified": meta_hash,
        "phase1c_outcome_artifact_loaded": False,
        "manual_review_allowed_before_v02": True,
        "target_scores_allowed_for_manual_identity_resolution": False,
    })
    protocol = {
        "version": PHASE5K_V01_VERSION,
        "official_source": "Academy Awards Database",
        "source_snapshot_pages": len(source_manifest),
        "acting_categories": ["actor_leading", "actor_supporting", "actress_leading", "actress_supporting"],
        "primary_full_horizon_award_years": [PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX],
        "pre_window": {"start_offset": -4, "end_offset": 0, "event_film_excluded": True},
        "washout_year_offset": 1,
        "post_window": {"start_offset": 2, "end_offset": 6},
        "minimum_support": {"pre_acting_films": MIN_PRE_FILMS, "post_acting_films": MIN_POST_FILMS},
        "control_pool": "same_award_year_same_acting_category_nonwinners",
        "control_contamination": "exclude_prior_or_same_year_acting_winners_and_any_acting_win_through_post_horizon",
        "identity_resolution": "outcome_blind_frozen_phase1a_person_name_plus_nominated_title_year_then_manual_queue",
    }
    summary = {
        "version": PHASE5K_V01_VERSION,
        "academy_acting_records": int(len(academy)),
        "academy_records_1974_2016": int(len(crosswalk_primary)),
        "first_win_events_1974_2016": int(len(events_primary)),
        "primary_support_eligible_events": int(events_primary["primary_support_eligible"].astype(bool).sum()) if len(events_primary) else 0,
        "candidate_controls": int(len(controls)),
        "eligible_controls": int(controls["primary_control_eligible"].astype(bool).sum()) if len(controls) else 0,
        "manual_review_rows_1974_2016": int(len(queue_primary)),
        "critical_event_identity_or_film_unresolved": critical_event_unresolved,
        "critical_control_person_unresolved": critical_control_unresolved,
        "design_freeze_ready_for_v02": design_ready,
        "reception_comparisons_performed": 0,
    }
    for name, payload in {
        "phase5k_v01_analysis_protocol.json": protocol,
        "phase5k_v01_design_compliance.json": compliance,
        "phase5k_v01_summary.json": summary,
    }.items():
        p = rd / name
        write_json_deterministic(payload, p)
        outputs.append(p)

    complete = rd / "phase5k_reports_complete.txt"
    lines = [
        "PASS — Phase 5K v0.1 Oscar acting event-study enrichment/design freeze complete.",
        f"Official Academy acting records parsed: {len(academy):,}",
        f"Academy→IMDb crosswalk rows, 1974–2016: {len(crosswalk_primary):,}",
        f"First-win events, 1974–2016: {len(events_primary):,}",
        f"Primary support-eligible events: {summary['primary_support_eligible_events']:,}",
        f"Candidate same-year/category controls: {len(controls):,}",
        f"Primary eligible controls: {summary['eligible_controls']:,}",
        f"Manual-review rows, 1974–2016: {len(queue_primary):,}",
        f"Design freeze ready for Phase 5K v0.2: {'YES' if design_ready else 'NO — resolve/freeze manual identity queue first'}",
        "RT critic scores examined: NO",
        "RT audience scores examined: NO",
        "RT score gaps examined: NO",
        "Reception comparisons performed: 0",
        "Estimator model fits performed: 0",
        "Model V1/V2 modified: NO",
        "Phase 5 model development reopened: NO",
        "Causal Oscar-effect interpretation allowed: NO",
    ]
    complete.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    outputs.append(complete)

    # Include the source manifest itself in the output integrity chain, but never the raw HTML bytes.
    outputs.append(source_manifest_path)
    manifest_path = rd / "phase5k_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
