from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b_v02 import (
    ANALYSIS_STATUS,
    PHASE6B_V02_VERSION,
    build_primary_coding_packet_v02,
    build_recode_packet_v02,
    private_packet_manifest_records_v02,
    resolve_frozen_review_texts_v02,
    validate_phase6b_v02_handoff,
)
from dmc_thesis.reproducibility import (
    assert_sha256,
    sha256_file,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_manifest_record(path: Path, manifest: dict) -> None:
    rel = path.relative_to(ROOT).as_posix()
    matches = [r for r in manifest.get("files", []) if r.get("path") == rel]
    if len(matches) != 1:
        raise ValueError(f"Frozen manifest does not uniquely identify {rel}")
    rec = matches[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != rec["sha256"] or path.stat().st_size != int(rec["bytes"]):
        raise ValueError(f"Frozen input integrity mismatch: {rel}")


def _read_frozen_review_text_rows(path: Path, selected_ids: set[str], chunksize: int) -> pd.DataFrame:
    pieces = []
    for chunk in pd.read_csv(path, usecols=["reviewId", "reviewText"], chunksize=chunksize, low_memory=False):
        ids = chunk["reviewId"].astype(str).str.replace(r"\.0$", "", regex=True)
        keep = ids.isin(selected_ids)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError("Phase 6B v0.2 found no frozen review text rows")
    return pd.concat(pieces, ignore_index=True)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["blinded_close_reading_v02"]

    manifest_path = ROOT / pcfg["phase6b_v01_output_hash_manifest"]
    manifest = _load_json(manifest_path)
    summary_path = ROOT / pcfg["input_phase6b_v01_summary"]
    compliance_path = ROOT / pcfg["input_phase6b_v01_compliance"]
    selected_path = ROOT / pcfg["input_phase6b_v01_selected_review_ids"]
    recode_path = ROOT / pcfg["input_phase6b_v01_recode_subset"]
    codebook_path = ROOT / pcfg["input_phase6b_v01_codebook"]
    hypotheses_path = ROOT / pcfg["input_phase6b_v01_hypotheses"]
    for p in [summary_path, compliance_path, selected_path, recode_path, codebook_path, hypotheses_path]:
        _assert_manifest_record(p, manifest)

    summary = _load_json(summary_path)
    compliance = _load_json(compliance_path)
    selected = pd.read_csv(selected_path, dtype={"review_id": str})
    recode = pd.read_csv(recode_path, dtype={"review_id": str})
    codebook = pd.read_csv(codebook_path)
    hypotheses = pd.read_csv(hypotheses_path)
    validate_phase6b_v02_handoff(summary, compliance, selected, recode, codebook, hypotheses)

    raw_path = ROOT / pcfg["raw_review_csv"]
    raw_sha = assert_sha256(raw_path, pcfg["raw_review_sha256"])
    frozen_ids = set(selected["review_id"].astype(str))
    raw_rows = _read_frozen_review_text_rows(raw_path, frozen_ids, int(pcfg["review_csv_chunksize"]))
    resolved, exposure_audit = resolve_frozen_review_texts_v02(raw_rows, frozen_ids)
    unavailable = pd.DataFrame(
        exposure_audit.get("unavailable_frozen_reviews", []),
        columns=["review_id", "unavailable_reason"],
    )

    primary_packet, blind_key = build_primary_coding_packet_v02(
        selected, resolved, random_seed=int(pcfg["packet"]["primary_random_seed"])
    )
    recode_packet, recode_key = build_recode_packet_v02(
        recode, blind_key, resolved, random_seed=int(pcfg["packet"]["recode_random_seed"])
    )

    private_dir = ROOT / pcfg["private_output_dir"]
    private_dir.mkdir(parents=True, exist_ok=True)
    private_paths = {
        "primary_blinded_coding_packet": private_dir / "phase6b_v02_primary_blinded_coding_packet.csv",
        "reliability_recode_packet": private_dir / "phase6b_v02_reliability_recode_packet.csv",
        "sealed_blind_key_do_not_open": private_dir / "phase6b_v02_SEALED_blind_key_DO_NOT_OPEN.csv",
        "sealed_recode_key_do_not_open": private_dir / "phase6b_v02_SEALED_recode_key_DO_NOT_OPEN.csv",
    }
    write_csv_deterministic(primary_packet, private_paths["primary_blinded_coding_packet"])
    write_csv_deterministic(recode_packet, private_paths["reliability_recode_packet"])
    write_csv_deterministic(blind_key, private_paths["sealed_blind_key_do_not_open"])
    write_csv_deterministic(recode_key, private_paths["sealed_recode_key_do_not_open"])

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    report_outputs: list[Path] = []

    unavailable_path = report_dir / "phase6b_v02_unavailable_frozen_review_texts.csv"
    write_csv_deterministic(unavailable, unavailable_path); report_outputs.append(unavailable_path)

    records = []
    role_to_rows = {
        "primary_blinded_coding_packet": len(primary_packet),
        "reliability_recode_packet": len(recode_packet),
        "sealed_blind_key_do_not_open": len(blind_key),
        "sealed_recode_key_do_not_open": len(recode_key),
    }
    for role, p in private_paths.items():
        records.append((role, p.relative_to(ROOT).as_posix(), role_to_rows[role], p.stat().st_size, sha256_file(p)))
    packet_manifest = private_packet_manifest_records_v02(records)
    packet_manifest_path = report_dir / "phase6b_v02_private_packet_manifest.csv"
    write_csv_deterministic(packet_manifest, packet_manifest_path); report_outputs.append(packet_manifest_path)

    audit_payload = {
        **exposure_audit,
        "raw_review_sha256_verified": raw_sha,
        "review_text_rows_exposed_to_private_blinded_packet": int(len(primary_packet)),
        "reliability_recode_text_rows_exposed_to_private_packet": int(len(recode_packet)),
        "unavailable_reliability_recode_ids": int(len(recode) - len(recode_packet)),
        "review_text_persisted_in_reports": False,
        "film_titles_persisted_in_primary_packet": False,
        "film_ids_persisted_in_primary_packet": False,
        "scores_or_reception_groups_persisted_in_primary_packet": False,
        "critic_or_publication_identity_persisted_in_primary_packet": False,
    }
    audit_path = report_dir / "phase6b_v02_review_text_exposure_audit.json"
    write_json_deterministic(audit_payload, audit_path); report_outputs.append(audit_path)

    protocol = {
        "version": PHASE6B_V02_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "purpose": "expose_only_codable_text_from_the_frozen_120_review_ids_without_substitution_in_a_private_blinded_coding_packet",
        "review_text_source": "reviewText_for_frozen_phase6b_v01_review_ids_only",
        "coding_text_cleanup": "same_outcome_blind_mechanical_cleanup_as_phase6ar_v0_1",
        "frozen_review_ids": int(len(selected)),
        "primary_packet_rows": int(len(primary_packet)),
        "unavailable_frozen_review_texts": int(len(unavailable)),
        "reliability_recode_rows": int(len(recode_packet)),
        "unavailable_reliability_recode_ids": int(len(recode) - len(recode_packet)),
        "unavailable_review_policy": "retain_frozen_id_as_unavailable_no_substitution",
        "coding_packet_identity_fields_exposed": False,
        "coding_packet_outcome_fields_exposed": False,
        "sealed_key_open_before_primary_coding_lock_allowed": False,
        "recode_packet_begin_before_primary_coding_lock_allowed": False,
        "quote_selection_during_coding_allowed": False,
        "future_quote_pool": "still_limited_to_phase6b_v01_frozen_review_ids",
        "raw_review_text_in_version_controlled_reports_allowed": False,
        "estimator_model_fits": 0,
        "model_v1_or_v2_modification_allowed": False,
        "phase5_model_development_reopen_allowed": False,
        "causal_claim_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "next_stage": "human_blinded_primary_coding_then_frozen_reliability_recode_then_unblinding_analysis",
    }
    protocol_path = report_dir / "phase6b_v02_analysis_protocol.json"
    write_json_deterministic(protocol, protocol_path); report_outputs.append(protocol_path)

    compliance2 = {
        "analysis_status": ANALYSIS_STATUS,
        "review_text_column_read": True,
        "review_text_read_scope_limited_to_frozen_120_review_ids": True,
        "unavailable_frozen_review_texts_substituted": False,
        "unavailable_frozen_review_ids_retained_in_audit": True,
        "review_text_persisted_in_reports": False,
        "primary_coding_packet_blind_to_pair_film_review_identity": True,
        "primary_coding_packet_blind_to_scores_and_reception_group": True,
        "primary_coding_packet_blind_to_critic_and_publication": True,
        "sealed_blind_key_created": True,
        "sealed_blind_key_should_remain_unopened_until_primary_and_recode_coding_locked": True,
        "phase6b_v01_sample_review_ids_codebook_hypotheses_changed": False,
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "causal_interpretation_allowed": False,
        "pre_release_prediction_claim_allowed": False,
    }
    compliance2_path = report_dir / "phase6b_v02_design_compliance.json"
    write_json_deterministic(compliance2, compliance2_path); report_outputs.append(compliance2_path)

    summary2 = {
        "version": PHASE6B_V02_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "frozen_selected_reviews": int(len(selected)),
        "primary_blinded_coding_units": int(len(primary_packet)),
        "reliability_recode_units": int(len(recode_packet)),
        "resolved_frozen_review_texts": int(len(resolved)),
        "unavailable_frozen_review_texts": int(len(unavailable)),
        "unavailable_reliability_recode_ids": int(len(recode) - len(recode_packet)),
        "post_freeze_review_substitutions": 0,
        "private_packet_files": len(private_paths),
        "review_text_rows_in_reports": 0,
        "estimator_model_fits_performed": 0,
        "next_stage": "complete_blinded_primary_coding_without_opening_sealed_key",
    }
    summary2_path = report_dir / "phase6b_v02_summary.json"
    write_json_deterministic(summary2, summary2_path); report_outputs.append(summary2_path)

    report = (
        "PASS — Phase 6B v0.2.1 blinded close-reading packet materialization complete.\n"
        f"Frozen review IDs with codable nonempty text: {len(resolved):,}/120\n"
        f"Frozen review IDs unavailable for coding: {len(unavailable):,} (retained; substitutions: 0)\n"
        f"Primary blinded coding units: {len(primary_packet):,}\n"
        f"Reliability recode units reserved for second pass: {len(recode_packet):,}/24\n"
        "Primary packet exposes film IDs/titles/scores/reception groups: NO\n"
        "Primary packet exposes critic/publication identity: NO\n"
        "Review text persisted in version-controlled reports: NO\n"
        "Frozen Phase 6B v0.1 sample/review IDs/codebook/hypotheses changed: NO\n"
        "Estimator model fits performed: 0\n"
        "Model V1/V2 modified: NO\n"
        "Phase 5 model development reopened: NO\n"
        f"Next action: complete the {len(primary_packet):,}-row blinded primary coding packet without opening either SEALED key.\n"
    )
    complete_path = report_dir / "phase6b_v02_reports_complete.txt"
    complete_path.write_text(report, encoding="utf-8", newline="\n"); report_outputs.append(complete_path)

    manifest2_path = report_dir / "phase6b_v02_output_hashes.json"
    write_output_hash_manifest(report_outputs, manifest2_path, relative_to=ROOT)
    print(report, end="")


if __name__ == "__main__":
    main()
