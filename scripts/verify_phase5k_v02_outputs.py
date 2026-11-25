from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5k_v02 import OUTCOMES, PHASE5K_V02_VERSION
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
    c = cfg["phase5k"]["oscar_event_study_v02"]
    rd = ROOT / c["outputs"]["report_dir"]
    verify_output_hash_manifest(rd / "phase5k_v02_output_hashes.json", relative_to=ROOT)

    summary = json.loads((rd / "phase5k_v02_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((rd / "phase5k_v02_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((rd / "phase5k_v02_analysis_protocol.json").read_text(encoding="utf-8"))
    units = pd.read_csv(rd / "phase5k_v02_analysis_unit_registry.csv", low_memory=False)
    panel = pd.read_csv(rd / "phase5k_v02_person_film_panel.csv.gz", low_memory=False)
    prepost = pd.read_csv(rd / "phase5k_v02_person_prepost_summary.csv", low_memory=False)
    winner = pd.read_csv(rd / "phase5k_v02_winner_prepost_results.csv", low_memory=False)
    contrasts = pd.read_csv(rd / "phase5k_v02_matched_event_contrasts.csv", low_memory=False)
    matched = pd.read_csv(rd / "phase5k_v02_matched_results_summary.csv", low_memory=False)
    category = pd.read_csv(rd / "phase5k_v02_category_results.csv", low_memory=False)
    figures = pd.read_csv(rd / "phase5k_v02_figure_registry.csv", low_memory=False)

    if summary.get("version") != PHASE5K_V02_VERSION or protocol.get("version") != PHASE5K_V02_VERSION:
        raise ValueError("Phase 5K v0.2 version mismatch")
    expected = {
        "winner_units": int(c["expected_winner_units"]),
        "eligible_control_rows_in_frozen_registry": int(c["expected_eligible_control_rows"]),
        "primary_matched_winner_events": int(c["expected_matched_winner_events"]),
        "primary_matched_control_rows": int(c["expected_matched_control_rows"]),
        "winner_events_without_eligible_matched_control": int(c["expected_unmatched_winner_events"]),
        "eligible_control_rows_not_used_because_focal_winner_support_ineligible": int(c["expected_unused_eligible_control_rows"]),
    }
    for k, v in expected.items():
        if int(summary.get(k, -1)) != v:
            raise ValueError(f"Phase 5K v0.2 summary count mismatch for {k}")

    if len(units[units["unit_type"].eq("winner")]) != int(c["expected_winner_units"]):
        raise ValueError("Phase 5K v0.2 winner unit count mismatch")
    if len(units[units["unit_type"].eq("control")]) != int(c["expected_eligible_control_rows"]):
        raise ValueError("Phase 5K v0.2 eligible-control row count mismatch")
    mw = units[(units["unit_type"].eq("winner")) & (units["primary_matched_analysis_eligible"].astype(bool))]
    mc = units[(units["unit_type"].eq("control")) & (units["primary_matched_analysis_eligible"].astype(bool))]
    if mw["event_id"].nunique() != int(c["expected_matched_winner_events"]) or len(mc) != int(c["expected_matched_control_rows"]):
        raise ValueError("Phase 5K v0.2 matched sample count mismatch")
    if units.loc[units["unit_type"].eq("control"), ["control_prior_winner", "control_subsequent_winner_through_post"]].astype(bool).any(axis=None):
        raise ValueError("Phase 5K v0.2 contaminated control present")

    if panel.duplicated(["unit_id", "film_id"]).any():
        raise ValueError("Phase 5K v0.2 duplicate unit-film panel row")
    if panel["relative_year"].astype(int).eq(1).any():
        raise ValueError("Phase 5K v0.2 washout-year row present")
    if not np.allclose(panel["audience_score"] - panel["critic_score"], panel["score_gap"], atol=1e-9):
        raise ValueError("Phase 5K v0.2 score-gap consistency failed")
    if not np.allclose(panel["score_gap"].abs(), panel["absolute_score_gap"], atol=1e-9):
        raise ValueError("Phase 5K v0.2 absolute-gap consistency failed")

    counts = panel.groupby(["unit_id", "period"])["film_id"].nunique().unstack()
    chk = units.set_index("unit_id")[["frozen_pre_film_count", "frozen_post_film_count"]].join(counts)
    if not chk["frozen_pre_film_count"].astype(int).eq(chk["pre"].astype(int)).all():
        raise ValueError("Phase 5K v0.2 PRE support drift")
    if not chk["frozen_post_film_count"].astype(int).eq(chk["post"].astype(int)).all():
        raise ValueError("Phase 5K v0.2 POST support drift")

    if prepost["unit_id"].duplicated().any() or len(prepost) != len(units):
        raise ValueError("Phase 5K v0.2 person PRE/POST summary is not one row per unit")
    if set(winner["outcome"]) != set(OUTCOMES) or len(winner) != len(OUTCOMES):
        raise ValueError("Phase 5K v0.2 winner result outcomes incomplete")
    if contrasts["event_id"].nunique() != int(c["expected_matched_winner_events"]):
        raise ValueError("Phase 5K v0.2 matched contrast event count mismatch")
    if len(contrasts) != int(c["expected_matched_winner_events"]) * len(OUTCOMES):
        raise ValueError("Phase 5K v0.2 matched contrast row count mismatch")
    if set(matched["outcome"]) != set(OUTCOMES) or len(matched) != len(OUTCOMES) * 2:
        raise ValueError("Phase 5K v0.2 matched summary incomplete")
    if category.empty or figures.empty:
        raise ValueError("Phase 5K v0.2 category or figure registry missing")
    for p in figures["path"].astype(str):
        if not (ROOT / p).is_file():
            raise FileNotFoundError(ROOT / p)

    required_true = [
        "phase5k_v01_output_hashes_verified", "phase1a_output_hashes_verified",
        "phase1c_output_hashes_verified", "phase5k_v01_design_freeze_ready",
        "winner_support_counts_reconciled_to_v01", "control_contamination_filter_preserved",
        "event_films_excluded", "washout_year_excluded", "score_gap_consistency_verified",
    ]
    if not all(bool(compliance.get(k)) for k in required_true):
        raise ValueError("Phase 5K v0.2 compliance guardrail false")
    forbidden_true = [
        "phase5k_v01_design_reopened", "model_v1_modified", "model_v2_modified",
        "phase5_model_development_reopened", "phase6_work_modified", "causal_interpretation_allowed",
    ]
    if any(bool(compliance.get(k)) for k in forbidden_true):
        raise ValueError("Phase 5K v0.2 forbidden design/model/causal flag true")
    if int(protocol.get("formal_null_hypothesis_tests", -1)) != 0 or int(protocol.get("estimator_model_fits", -1)) != 0:
        raise ValueError("Phase 5K v0.2 unexpected hypothesis tests/model fits")
    if protocol.get("causal_oscar_effect_claim_allowed"):
        raise ValueError("Phase 5K v0.2 causal claim unexpectedly allowed")

    print("PASS — all Phase 5K v0.2 frozen-design, support-reconciliation, reception-outcome, matched-control, hash, and non-causal guardrails verified.")


if __name__ == "__main__":
    main()
