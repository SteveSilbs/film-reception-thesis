from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b_v022 import ANALYSIS_STATUS, PHASE6B_V022_VERSION
from dmc_thesis.reproducibility import verify_output_hash_manifest


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["pre_coding_availability_closeout_v022"]
    out = pcfg["outputs"]
    verify_output_hash_manifest(ROOT / out["output_hash_manifest"], relative_to=ROOT)

    summary = _load(ROOT / out["summary"])
    compliance = _load(ROOT / out["compliance"])
    decision = _load(ROOT / out["decision"])
    film = pd.read_csv(ROOT / out["film_coverage"])
    pair = pd.read_csv(ROOT / out["pair_coverage"])

    if summary.get("version") != PHASE6B_V022_VERSION or summary.get("analysis_status") != ANALYSIS_STATUS:
        raise ValueError("Phase 6B v0.2.2 summary version/status mismatch")
    if len(film) != 20 or film["blind_film_id"].nunique() != 20:
        raise ValueError("Phase 6B v0.2.2 film coverage must contain 20 unique blind films")
    if len(pair) != 10 or pair["pair_id"].nunique() != 10:
        raise ValueError("Phase 6B v0.2.2 pair coverage must contain 10 unique pairs")
    if int(film["frozen_review_ids"].sum()) != 120 or int(film["codable_review_ids"].sum()) != int(summary["codable_reviews"]):
        raise ValueError("Phase 6B v0.2.2 film coverage totals disagree with summary")
    if int(film["unavailable_review_ids"].sum()) != int(summary["unavailable_reviews"]):
        raise ValueError("Phase 6B v0.2.2 unavailable review totals disagree with summary")
    if int(film["frozen_reliability_ids"].sum()) != 24 or int(film["codable_reliability_ids"].sum()) != int(summary["codable_reliability_reviews"]):
        raise ValueError("Phase 6B v0.2.2 reliability totals disagree with summary")

    primary = pair["included_in_primary_matched_pair_synthesis"].astype(str).str.casefold().eq("true")
    if int(primary.sum()) != int(pcfg["coverage_policy"]["expected_primary_pairs"]):
        raise ValueError("Phase 6B v0.2.2 primary pair count differs from frozen policy")
    if int((~primary).sum()) != int(pcfg["coverage_policy"]["expected_contextual_pairs"]):
        raise ValueError("Phase 6B v0.2.2 contextual pair count differs from frozen policy")
    threshold = int(pcfg["coverage_policy"]["primary_min_codable_reviews_per_film"])
    if (pair.loc[primary, "minimum_codable_reviews_on_either_side"] < threshold).any():
        raise ValueError("Phase 6B v0.2.2 primary pair falls below coverage threshold")
    if not (pair.loc[~primary, "minimum_codable_reviews_on_either_side"] < threshold).all():
        raise ValueError("Phase 6B v0.2.2 contextual pair does not satisfy frozen downgrade rule")

    if int(decision["primary_matched_pairs"]) != int(primary.sum()) or int(decision["contextual_only_pairs"]) != int((~primary).sum()):
        raise ValueError("Phase 6B v0.2.2 decision disagrees with pair coverage")
    if int(decision["codable_review_id_count"]) + int(decision["unavailable_review_id_count"]) != 120:
        raise ValueError("Phase 6B v0.2.2 decision does not account for 120 frozen reviews")
    if int(decision["codable_reliability_id_count"]) + int(decision["unavailable_reliability_id_count"]) != 24:
        raise ValueError("Phase 6B v0.2.2 decision does not account for 24 frozen recode units")
    if int(decision["post_freeze_review_substitutions"]) != 0 or bool(decision.get("frozen_review_ids_changed")):
        raise ValueError("Phase 6B v0.2.2 changed frozen review design")
    if not bool(decision.get("all_codable_reviews_remain_in_blinded_coding_packet")) or not bool(decision.get("contextual_pair_reviews_still_coded")):
        raise ValueError("Phase 6B v0.2.2 improperly removed contextual reviews from coding scope")

    forbidden_true = [
        "review_text_column_read", "review_prose_examined", "sealed_blind_key_opened_or_parsed",
        "sealed_recode_key_opened_or_parsed", "frozen_review_ids_changed", "frozen_phase6b_v01_pair_sample_changed",
        "model_v1_modified", "model_v2_modified", "phase5_model_development_reopened",
        "causal_interpretation_allowed", "pre_release_prediction_claim_allowed",
    ]
    for key in forbidden_true:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2.2 compliance violation: {key}")
    if int(compliance.get("post_freeze_review_substitutions", -1)) != 0:
        raise ValueError("Phase 6B v0.2.2 compliance shows review substitution")
    if not bool(compliance.get("all_codable_reviews_remain_eligible_for_blinded_coding")):
        raise ValueError("Phase 6B v0.2.2 must retain all codable reviews for coding")

    print("PASS — all Phase 6B v0.2.2 pre-coding availability, pair-hierarchy, no-substitution, blinding-preservation, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
