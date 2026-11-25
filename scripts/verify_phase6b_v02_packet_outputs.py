from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b_v02 import FORBIDDEN_PACKET_COLUMNS, assert_blinded_packet_v02
from dmc_thesis.reproducibility import sha256_file, verify_output_hash_manifest


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["blinded_close_reading_v02"]
    out = pcfg["outputs"]
    manifest = ROOT / out["output_hash_manifest"]
    verify_output_hash_manifest(manifest, relative_to=ROOT)

    summary = _load_json(ROOT / out["summary"])
    compliance = _load_json(ROOT / out["compliance"])
    audit = _load_json(ROOT / out["review_text_exposure_audit"])
    packet_manifest = pd.read_csv(ROOT / out["private_packet_manifest"])
    unavailable_path = ROOT / out.get("unavailable_frozen_review_texts", "reports/phase6b/phase6b_v02_unavailable_frozen_review_texts.csv")
    unavailable = pd.read_csv(unavailable_path, dtype={"review_id": str})

    if int(summary.get("frozen_selected_reviews", -1)) != 120:
        raise ValueError("Phase 6B v0.2.1 summary does not preserve the frozen 120-review universe")
    primary_n = int(summary.get("primary_blinded_coding_units", -1))
    unavailable_n = int(summary.get("unavailable_frozen_review_texts", -1))
    if primary_n + unavailable_n != 120:
        raise ValueError("Phase 6B v0.2.1 codable plus unavailable frozen reviews must equal 120")
    recode_n = int(summary.get("reliability_recode_units", -1))
    unavailable_recode_n = int(summary.get("unavailable_reliability_recode_ids", -1))
    if recode_n + unavailable_recode_n != 24:
        raise ValueError("Phase 6B v0.2.1 codable plus unavailable reliability reviews must equal 24")
    if int(summary.get("post_freeze_review_substitutions", -1)) != 0:
        raise ValueError("Phase 6B v0.2.1 must not substitute unavailable frozen reviews")
    if int(summary.get("review_text_rows_in_reports", -1)) != 0:
        raise ValueError("Phase 6B v0.2 must not persist review text in reports")
    if not bool(compliance.get("review_text_read_scope_limited_to_frozen_120_review_ids")):
        raise ValueError("Phase 6B v0.2 review-text scope is not frozen")
    for key in ["primary_coding_packet_blind_to_pair_film_review_identity", "primary_coding_packet_blind_to_scores_and_reception_group", "primary_coding_packet_blind_to_critic_and_publication"]:
        if not bool(compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2 blinding guardrail failed: {key}")
    for key in ["phase6b_v01_sample_review_ids_codebook_hypotheses_changed", "model_v1_modified", "model_v2_modified", "phase5_model_development_reopened", "causal_interpretation_allowed", "pre_release_prediction_claim_allowed"]:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2 compliance violation: {key}")
    if int(audit.get("frozen_review_ids_resolved", -1)) != primary_n or int(audit.get("frozen_review_ids_unavailable", -1)) != unavailable_n:
        raise ValueError("Phase 6B v0.2.1 review-text availability audit disagrees with summary")
    if int(audit.get("frozen_review_ids_resolved", -1)) + int(audit.get("frozen_review_ids_unavailable", -1)) != 120:
        raise ValueError("Phase 6B v0.2.1 review-text exposure audit must account for all 120 frozen IDs")
    if int(audit.get("conflicting_review_text_ids", -1)) != 0 or bool(audit.get("post_freeze_review_substitution_performed", True)):
        raise ValueError("Phase 6B v0.2.1 review-text exposure audit failed")
    if len(unavailable) != unavailable_n or unavailable["review_id"].astype(str).nunique() != unavailable_n:
        raise ValueError("Phase 6B v0.2.1 unavailable-review audit table does not match summary")
    allowed_reasons = {"empty_source_review_text", "empty_after_mechanical_cleaning", "source_review_row_missing"}
    if unavailable_n and not set(unavailable["unavailable_reason"].astype(str)).issubset(allowed_reasons):
        raise ValueError("Phase 6B v0.2.1 unavailable-review audit contains unknown reason")

    roles = set(packet_manifest["artifact_role"].astype(str))
    expected_roles = {"primary_blinded_coding_packet", "reliability_recode_packet", "sealed_blind_key_do_not_open", "sealed_recode_key_do_not_open"}
    if roles != expected_roles:
        raise ValueError("Phase 6B v0.2 private packet manifest has unexpected roles")

    for _, r in packet_manifest.iterrows():
        p = ROOT / str(r["path"])
        if not p.is_file() or p.stat().st_size != int(r["bytes"]) or sha256_file(p) != str(r["sha256"]):
            raise ValueError(f"Phase 6B v0.2 private packet integrity mismatch: {p}")

    primary_path = ROOT / packet_manifest.loc[packet_manifest["artifact_role"].eq("primary_blinded_coding_packet"), "path"].iloc[0]
    recode_path = ROOT / packet_manifest.loc[packet_manifest["artifact_role"].eq("reliability_recode_packet"), "path"].iloc[0]
    primary = pd.read_csv(primary_path, keep_default_na=False)
    recode = pd.read_csv(recode_path, keep_default_na=False)
    assert_blinded_packet_v02(primary)
    assert_blinded_packet_v02(recode)
    if len(primary) != primary_n or len(recode) != recode_n:
        raise ValueError("Phase 6B v0.2.1 private packet row counts differ from availability-adjusted frozen design")
    if FORBIDDEN_PACKET_COLUMNS & set(primary.columns):
        raise ValueError("Phase 6B v0.2 primary packet exposes forbidden identity/outcome columns")

    # Version-controlled report tables may refer to review-text exposure, but may not contain a review-text field.
    for p in (ROOT / out["report_dir"]).glob("phase6b_v02_*.csv"):
        cols = set(pd.read_csv(p, nrows=0).columns)
        if "review_text_for_coding" in cols or "reviewText" in cols or "review_text" in cols:
            raise ValueError(f"Phase 6B v0.2 report unexpectedly contains review-text column: {p.name}")

    print("PASS — all Phase 6B v0.2.1 frozen-review availability, no-substitution, private-packet integrity, blinding, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
