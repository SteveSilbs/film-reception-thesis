from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b_v022 import (
    ANALYSIS_STATUS,
    PHASE6B_V022_VERSION,
    availability_by_blind_film_v022,
    availability_by_pair_v022,
    coding_coverage_decision_v022,
    validate_phase6b_v022_handoff,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["pre_coding_availability_closeout_v022"]

    v01_manifest = ROOT / pcfg["phase6b_v01_output_hash_manifest"]
    v02_manifest = ROOT / pcfg["phase6b_v02_output_hash_manifest"]
    verify_output_hash_manifest(v01_manifest, relative_to=ROOT)
    verify_output_hash_manifest(v02_manifest, relative_to=ROOT)

    v01_summary = _load_json(ROOT / pcfg["input_phase6b_v01_summary"])
    v01_compliance = _load_json(ROOT / pcfg["input_phase6b_v01_compliance"])
    v02_summary = _load_json(ROOT / pcfg["input_phase6b_v02_summary"])
    v02_compliance = _load_json(ROOT / pcfg["input_phase6b_v02_compliance"])
    v02_audit = _load_json(ROOT / pcfg["input_phase6b_v02_exposure_audit"])
    selected = pd.read_csv(ROOT / pcfg["input_phase6b_v01_selected_review_ids"], dtype={"review_id": str})
    recode = pd.read_csv(ROOT / pcfg["input_phase6b_v01_recode_subset"], dtype={"review_id": str})
    unavailable = pd.read_csv(ROOT / pcfg["input_phase6b_v02_unavailable_reviews"], dtype={"review_id": str})

    validate_phase6b_v022_handoff(v01_summary, v01_compliance, v02_summary, v02_compliance, v02_audit, selected, recode, unavailable)

    threshold = int(pcfg["coverage_policy"]["primary_min_codable_reviews_per_film"])
    per_film = availability_by_blind_film_v022(
        selected, recode, unavailable,
        reviews_per_film=int(pcfg["coverage_policy"]["frozen_reviews_per_film"]),
        primary_min_codable_reviews_per_film=threshold,
    )
    per_pair = availability_by_pair_v022(per_film, primary_min_codable_reviews_per_film=threshold)
    decision = coding_coverage_decision_v022(per_film, per_pair, primary_min_codable_reviews_per_film=threshold)

    expected = pcfg["coverage_policy"]
    if int(decision["primary_matched_pairs"]) != int(expected["expected_primary_pairs"]):
        raise ValueError("Phase 6B v0.2.2 primary pair count differs from frozen availability rule")
    if int(decision["contextual_only_pairs"]) != int(expected["expected_contextual_pairs"]):
        raise ValueError("Phase 6B v0.2.2 contextual pair count differs from frozen availability rule")
    if int(decision["codable_review_id_count"]) != int(v02_summary["primary_blinded_coding_units"]):
        raise ValueError("Phase 6B v0.2.2 codable review count disagrees with v0.2.1 packet")
    if int(decision["codable_reliability_id_count"]) != int(v02_summary["reliability_recode_units"]):
        raise ValueError("Phase 6B v0.2.2 reliability count disagrees with v0.2.1 packet")

    out_dir = ROOT / pcfg["outputs"]["report_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    film_path = out_dir / "phase6b_v022_codable_coverage_by_blind_film.csv"
    pair_path = out_dir / "phase6b_v022_codable_coverage_by_pair.csv"
    decision_path = out_dir / "phase6b_v022_coding_coverage_decision.json"
    write_csv_deterministic(per_film, film_path); outputs.append(film_path)
    write_csv_deterministic(per_pair, pair_path); outputs.append(pair_path)
    write_json_deterministic(decision, decision_path); outputs.append(decision_path)

    protocol = {
        "version": PHASE6B_V022_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "purpose": "freeze_pair_level_qualitative_synthesis_hierarchy_after_frozen_text_availability_is_known_but_before_blinded_coding_begins",
        "primary_pair_rule": f"both blind-film sides must retain at least {threshold} of 6 frozen codable reviews",
        "full_coverage_pair": "both sides retain all 6 frozen reviews",
        "partial_primary_pair": f"both sides retain at least {threshold} but at least one side retains fewer than 6",
        "contextual_only_pair": f"either side retains fewer than {threshold} codable frozen reviews",
        "contextual_pair_review_coding_required": True,
        "contextual_pair_primary_pair_level_synthesis_allowed": False,
        "review_substitution_allowed": False,
        "frozen_120_review_ids_changed": False,
        "review_prose_read_or_inspected_by_v022": False,
        "sealed_key_contents_opened_or_parsed": False,
        "reliability_policy": "use_all_codable_frozen_recode_units_as_overall_consistency_sensitivity_without_pair_balance_requirement",
        "estimator_model_fits": 0,
        "model_v1_or_v2_modification_allowed": False,
        "phase5_model_development_reopen_allowed": False,
        "causal_claim_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "next_stage": decision["next_stage"],
    }
    protocol_path = out_dir / "phase6b_v022_analysis_protocol.json"
    write_json_deterministic(protocol, protocol_path); outputs.append(protocol_path)

    compliance = {
        "analysis_status": ANALYSIS_STATUS,
        "review_text_column_read": False,
        "review_prose_examined": False,
        "sealed_blind_key_opened_or_parsed": False,
        "sealed_recode_key_opened_or_parsed": False,
        "post_freeze_review_substitutions": 0,
        "frozen_review_ids_changed": False,
        "frozen_phase6b_v01_pair_sample_changed": False,
        "all_codable_reviews_remain_eligible_for_blinded_coding": True,
        "contextual_pair_excluded_only_from_primary_pair_level_synthesis": True,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "causal_interpretation_allowed": False,
        "pre_release_prediction_claim_allowed": False,
    }
    compliance_path = out_dir / "phase6b_v022_design_compliance.json"
    write_json_deterministic(compliance, compliance_path); outputs.append(compliance_path)

    summary = {
        "version": PHASE6B_V022_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "frozen_pairs": int(decision["frozen_pair_count"]),
        "primary_matched_pairs": int(decision["primary_matched_pairs"]),
        "contextual_only_pairs": int(decision["contextual_only_pairs"]),
        "frozen_reviews": int(decision["frozen_review_id_count"]),
        "codable_reviews": int(decision["codable_review_id_count"]),
        "unavailable_reviews": int(decision["unavailable_review_id_count"]),
        "frozen_reliability_reviews": int(decision["frozen_reliability_id_count"]),
        "codable_reliability_reviews": int(decision["codable_reliability_id_count"]),
        "unavailable_reliability_reviews": int(decision["unavailable_reliability_id_count"]),
        "post_freeze_review_substitutions": 0,
        "estimator_model_fits_performed": 0,
        "next_stage": decision["next_stage"],
    }
    summary_path = out_dir / "phase6b_v022_summary.json"
    write_json_deterministic(summary, summary_path); outputs.append(summary_path)

    report = (
        "PASS — Phase 6B v0.2.2 pre-coding availability closeout complete.\n"
        f"Frozen matched pairs preserved: {decision['frozen_pair_count']}\n"
        f"Primary matched pairs for pair-level synthesis: {decision['primary_matched_pairs']}\n"
        f"Contextual-only matched pairs: {decision['contextual_only_pairs']} ({', '.join(decision['contextual_pair_ids'])})\n"
        f"Frozen review IDs preserved: {decision['frozen_review_id_count']}\n"
        f"Codable reviews retained for blinded coding: {decision['codable_review_id_count']}\n"
        f"Unavailable frozen reviews: {decision['unavailable_review_id_count']}\n"
        f"Codable reliability recode units: {decision['codable_reliability_id_count']}/{decision['frozen_reliability_id_count']}\n"
        "Post-freeze review substitutions: 0\n"
        "Review prose read or inspected by availability closeout: NO\n"
        "SEALED keys opened or parsed: NO\n"
        "All codable reviews, including contextual-pair reviews, remain in blinded coding scope: YES\n"
        "Model V1/V2 modified: NO\n"
        "Phase 5 model development reopened: NO\n"
        f"Next action: code the existing {decision['codable_review_id_count']}-row blinded packet under the frozen 9-primary/1-contextual pair hierarchy.\n"
    )
    complete_path = out_dir / "phase6b_v022_reports_complete.txt"
    complete_path.write_text(report, encoding="utf-8", newline="\n"); outputs.append(complete_path)

    manifest_path = out_dir / "phase6b_v022_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)
    print(report, end="")


if __name__ == "__main__":
    main()
