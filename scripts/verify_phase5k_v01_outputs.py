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
    PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX, MIN_PRE_FILMS, MIN_POST_FILMS,
    assert_outcome_blind_v01, verify_source_page_manifest_v01,
)
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = load_project_config(ROOT / "config" / "project.yaml")["phase5k"]["oscar_event_design_freeze_v01"]
    rd = ROOT / cfg["outputs"]["report_dir"]
    verify_output_hash_manifest(rd / "phase5k_v01_output_hashes.json", relative_to=ROOT)

    source_manifest = pd.read_csv(ROOT / cfg["academy_source"]["source_page_manifest"])
    verify_source_page_manifest_v01(source_manifest, ROOT / cfg["academy_source"]["raw_html_dir"])
    academy = pd.read_csv(rd / "phase5k_v01_academy_acting_registry.csv")
    cross = pd.read_csv(rd / "phase5k_v01_identity_crosswalk.csv")
    metadata = pd.read_csv(ROOT / cfg["input_metadata_backbone"], compression="gzip", low_memory=False)
    events = pd.read_csv(rd / "phase5k_v01_first_win_event_registry.csv")
    controls = pd.read_csv(rd / "phase5k_v01_control_registry.csv")
    assert_outcome_blind_v01(academy, cross, events, controls)

    outside = cross[
        cross["identity_resolution_status"].isin([
            "manual_verified_event_film_outside_backbone",
            "manual_verified_person_and_event_film_outside_phase1a",
        ])
    ].copy()
    if len(outside):
        if outside["imdb_person_id"].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Phase 5K outside-backbone exception missing person identity")
        if outside["imdb_event_film_id"].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError("Phase 5K outside-backbone exception missing external IMDb event film")
        if outside["film_id"].fillna("").astype(str).str.strip().ne("").any():
            raise ValueError("Phase 5K outside-backbone exception must not invent internal film_id")
        frozen_imdb = set(metadata["imdb_id"].astype(str))
        if outside["imdb_event_film_id"].astype(str).isin(frozen_imdb).any():
            raise ValueError(
                "Phase 5K outside-backbone exception points to a film that exists in frozen metadata"
            )
        person_links = pd.read_csv(ROOT / cfg["input_person_links"], compression="gzip", low_memory=False)
        frozen_people = set(
            person_links.loc[
                person_links["credit_role"].astype(str).eq("principal_cast")
                & person_links["credit_category"].astype(str).str.casefold().isin(["actor", "actress"]),
                "person_id",
            ].dropna().astype(str)
        )
        external_people = outside[
            outside["identity_resolution_status"].eq(
                "manual_verified_person_and_event_film_outside_phase1a"
            )
        ].copy()
        if len(external_people):
            if external_people["imdb_person_id"].astype(str).isin(frozen_people).any():
                raise ValueError("Phase 5K outside-Phase1A person status used for a person present in Phase 1A")
            if not external_people["imdb_person_id"].astype(str).str.fullmatch(r"nm\d+").all():
                raise ValueError("Phase 5K outside-Phase1A person status requires canonical IMDb nm IDs")

    if not bool(academy["award_category"].isin(["actor_leading","actor_supporting","actress_leading","actress_supporting"]).all()):
        raise ValueError("Phase 5K Academy registry contains non-acting categories")
    if not bool(events["academy_award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX).all()):
        raise ValueError("Phase 5K event registry contains events outside primary horizon")
    if len(events):
        if not (events["pre_start_year"] == events["academy_award_year"] - 4).all():
            raise ValueError("Phase 5K pre-window drift")
        if not (events["pre_end_year"] == events["academy_award_year"]).all():
            raise ValueError("Phase 5K pre end drift")
        if not (events["washout_year"] == events["academy_award_year"] + 1).all():
            raise ValueError("Phase 5K washout drift")
        if not (events["post_start_year"] == events["academy_award_year"] + 2).all() or not (events["post_end_year"] == events["academy_award_year"] + 6).all():
            raise ValueError("Phase 5K post-window drift")
        expected_support = events["pre_acting_film_count"].ge(MIN_PRE_FILMS) & events["post_acting_film_count"].ge(MIN_POST_FILMS) & events["identity_resolved"].astype(bool)
        if not (expected_support == events["primary_support_eligible"].astype(bool)).all():
            raise ValueError("Phase 5K winner support eligibility drift")
    if len(controls):
        expected_ctl = (
            ~controls["prior_competitive_acting_win"].astype(bool)
            & ~controls["subsequent_win_through_focal_post_horizon"].astype(bool)
            & controls["support_eligible"].astype(bool)
            & ~controls["control_identity_resolution_status"].isin(["unresolved","ambiguous"])
        )
        if not (expected_ctl == controls["control_eligible"].astype(bool)).all():
            raise ValueError("Phase 5K control eligibility drift")

    protocol = json.loads((rd / "phase5k_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    compliance = json.loads((rd / "phase5k_v01_design_compliance.json").read_text(encoding="utf-8"))
    summary = json.loads((rd / "phase5k_v01_summary.json").read_text(encoding="utf-8"))
    if protocol.get("reception_outcomes_loaded") or int(protocol.get("reception_comparisons_performed", -1)) != 0:
        raise ValueError("Phase 5K protocol violates no-outcome-exposure boundary")
    if compliance.get("rt_critic_scores_read") or compliance.get("rt_audience_scores_read") or compliance.get("rt_score_gap_read"):
        raise ValueError("Phase 5K compliance indicates outcome exposure")
    if any(compliance.get(k) for k in ["model_v1_modified","model_v2_modified","phase5_model_development_reopened","phase6_work_modified","causal_interpretation_allowed"]):
        raise ValueError("Phase 5K model/causal boundary failed")
    if int(summary.get("reception_comparisons_performed", -1)) != 0 or int(summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 5K summary boundary failed")

    manual_queue = pd.read_csv(rd / "phase5k_v01_identity_manual_review_queue.csv")
    if len(manual_queue) != 0:
        raise ValueError(f"Phase 5K v0.1.3 identity closeout incomplete: {len(manual_queue)} manual rows remain")
    if int(summary.get("focal_unresolved_crosswalk_records", -1)) != 0:
        raise ValueError("Phase 5K v0.1.3 focal unresolved crosswalk count must be zero")
    if int(summary.get("unresolved_event_identities", -1)) != 0 or int(summary.get("unresolved_control_identities", -1)) != 0:
        raise ValueError("Phase 5K v0.1.3 unresolved event/control identities remain")
    if not bool(summary.get("design_freeze_ready_for_v02")) or not bool(compliance.get("design_freeze_ready_for_v02")):
        raise ValueError("Phase 5K v0.1.3 design freeze is not ready for v0.2")

    print("PASS — all Phase 5K v0.1.3 official-source, identity-crosswalk, first-win, support, control-contamination, hash, and no-outcome-exposure guardrails verified.")


if __name__ == "__main__":
    main()
