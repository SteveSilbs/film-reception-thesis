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

from dmc_thesis.phase5k import PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX, MIN_PRE_FILMS, MIN_POST_FILMS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5k"]["oscar_acting_event_design_freeze_v01"]
    rd = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(rd / "phase5k_v01_output_hashes.json", relative_to=ROOT)

    academy = pd.read_csv(rd / "phase5k_v01_academy_acting_records.csv")
    cross = pd.read_csv(rd / "phase5k_v01_academy_imdb_crosswalk_1974_2016.csv")
    queue = pd.read_csv(rd / "phase5k_v01_identity_manual_review_queue.csv")
    events = pd.read_csv(rd / "phase5k_v01_first_win_event_registry.csv")
    controls = pd.read_csv(rd / "phase5k_v01_candidate_controls.csv")
    summary = json.loads((rd / "phase5k_v01_summary.json").read_text(encoding="utf-8"))
    comp = json.loads((rd / "phase5k_v01_design_compliance.json").read_text(encoding="utf-8"))

    if cross.empty or not cross["award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX).all():
        raise ValueError("Phase 5K crosswalk is not restricted to the frozen 1974–2016 primary horizon")
    if cross.duplicated(["award_year", "award_category", "academy_nominee_name", "academy_film_title"]).any():
        raise ValueError("Phase 5K primary crosswalk contains duplicate Academy records")
    if not set(cross["award_category"].dropna().unique()).issubset({"actor_leading","actor_supporting","actress_leading","actress_supporting"}):
        raise ValueError("Phase 5K crosswalk contains non-acting categories")

    if len(events):
        if not events["award_year"].between(PRIMARY_AWARD_YEAR_MIN, PRIMARY_AWARD_YEAR_MAX).all():
            raise ValueError("Phase 5K first-win events fall outside frozen full-horizon years")
        if not (events["pre_start_year"] == events["award_year"] - 4).all():
            raise ValueError("Phase 5K pre-window start drift")
        if not (events["post_start_year"] == events["award_year"] + 2).all() or not (events["post_end_year"] == events["award_year"] + 6).all():
            raise ValueError("Phase 5K post-window drift")
        eligible = events[events["primary_support_eligible"].astype(bool)]
        if len(eligible) and not ((eligible["pre_acting_film_count"] >= MIN_PRE_FILMS) & (eligible["post_acting_film_count"] >= MIN_POST_FILMS)).all():
            raise ValueError("Phase 5K support eligibility violates frozen 3/3 rule")

    if len(controls):
        if controls["primary_control_eligible"].astype(bool).any():
            e = controls[controls["primary_control_eligible"].astype(bool)]
            bad = (~e["control_person_resolved"].astype(bool)) | e["control_contaminated"].astype(bool) | (~e["support_eligible"].astype(bool))
            if bad.any():
                raise ValueError("Phase 5K primary controls violate resolution/support/contamination rules")

    for k in ["rt_critic_score_read","rt_audience_score_read","rt_score_gap_read","phase1c_outcome_artifact_loaded"]:
        if bool(comp.get(k)):
            raise ValueError(f"Phase 5K v0.1 outcome-blind guardrail violated: {k}")
    if int(comp.get("reception_comparisons_performed", -1)) != 0 or int(comp.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 5K v0.1 performed prohibited reception/model analysis")
    if bool(comp.get("model_v1_modified")) or bool(comp.get("model_v2_modified")) or bool(comp.get("phase5_model_development_reopened")):
        raise ValueError("Phase 5K reopened frozen modeling")
    if bool(comp.get("causal_oscar_effect_claim_allowed")):
        raise ValueError("Phase 5K permits a prohibited causal Oscar-effect claim")

    expected_ready = bool(
        int(summary.get("critical_event_identity_or_film_unresolved", 0)) == 0
        and int(summary.get("critical_control_person_unresolved", 0)) == 0
        and int(summary.get("manual_review_rows_1974_2016", 0)) == 0
    )
    if bool(summary.get("design_freeze_ready_for_v02")) != expected_ready:
        raise ValueError("Phase 5K v0.1 design-freeze readiness flag is inconsistent with unresolved identity state")

    if int(summary["academy_records_1974_2016"]) != len(cross):
        raise ValueError("Phase 5K summary crosswalk count drift")
    if int(summary["candidate_controls"]) != len(controls):
        raise ValueError("Phase 5K summary control count drift")
    if int(summary["manual_review_rows_1974_2016"]) != len(queue):
        raise ValueError("Phase 5K summary manual-review count drift")

    print("PASS — all Phase 5K v0.1 Academy-source, outcome-blind identity, event-window, support, control-contamination, hash, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
