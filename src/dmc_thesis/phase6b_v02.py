from __future__ import annotations

import hashlib
from typing import Iterable

import pandas as pd

from dmc_thesis.phase6ar import clean_review_text_for_term_sensitivity_v01

PHASE6B_V02_VERSION = "blinded_structured_close_reading_packet_v0.2.1"
ANALYSIS_STATUS = "post_outcome_blinded_close_reading_text_exposure_frozen_sample_no_outcome_unblinding"

FORBIDDEN_PACKET_COLUMNS = {
    "pair_id", "blind_film_id", "film_id", "title", "review_id",
    "critic_score", "audience_score", "score_gap", "gap_direction_class",
    "critic_name", "publication_name", "is_top_critic",
}

CODE_COLUMNS = [f"C{i:02d}" for i in range(1, 12)] + [
    "C12_present", "C12_memo", "coder_confidence", "analytic_memo", "coding_status"
]


def _stable_hash(seed: int, *parts: object) -> str:
    payload = "|".join([str(seed), *map(str, parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_review_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def validate_phase6b_v02_handoff(
    summary: dict,
    compliance: dict,
    selected_reviews: pd.DataFrame,
    recode_subset: pd.DataFrame,
    codebook: pd.DataFrame,
    hypotheses: pd.DataFrame,
) -> None:
    if int(summary.get("selected_pairs", -1)) != 10:
        raise ValueError("Phase 6B v0.2 requires the frozen 10-pair v0.1 sample")
    if int(summary.get("selected_films", -1)) != 20:
        raise ValueError("Phase 6B v0.2 requires the frozen 20-film v0.1 sample")
    if int(summary.get("selected_reviews", -1)) != 120:
        raise ValueError("Phase 6B v0.2 requires exactly 120 frozen review IDs")
    if int(summary.get("review_quotations_examined", -1)) != 0:
        raise ValueError("Phase 6B v0.2 requires a quotation-unexamined v0.1 handoff")

    required_false = [
        "review_text_column_read_during_design_freeze",
        "review_quotations_examined_during_design_freeze",
        "review_wording_used_for_pair_selection",
        "review_language_features_used_for_pair_selection",
        "reception_group_or_scores_exposed_in_blinded_coding_template",
        "model_v1_modified", "model_v2_modified", "phase5_model_development_reopened",
        "causal_interpretation_allowed", "pre_release_prediction_claim_allowed",
    ]
    for key in required_false:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2 handoff violates frozen guardrail: {key}")
    if not bool(compliance.get("future_quote_pool_limited_to_frozen_review_ids")):
        raise ValueError("Phase 6B v0.2 requires the quote pool to remain frozen")

    if len(selected_reviews) != 120 or selected_reviews["review_id"].astype(str).nunique() != 120:
        raise ValueError("Phase 6B v0.2 selected-review table must contain 120 unique review IDs")
    if len(recode_subset) != 24 or recode_subset["review_id"].astype(str).nunique() != 24:
        raise ValueError("Phase 6B v0.2 reliability subset must contain 24 unique review IDs")
    if not set(recode_subset["review_id"].astype(str)).issubset(set(selected_reviews["review_id"].astype(str))):
        raise ValueError("Phase 6B v0.2 reliability subset must be contained in frozen review pool")
    if len(codebook) != 12 or len(hypotheses) != 10:
        raise ValueError("Phase 6B v0.2 codebook/hypothesis registries differ from frozen v0.1 design")


def resolve_frozen_review_texts_v02(
    raw_review_rows: pd.DataFrame,
    frozen_review_ids: Iterable[object],
) -> tuple[pd.DataFrame, dict]:
    """Resolve only frozen review IDs; preserve unavailable IDs without post-freeze substitution.

    A frozen ID with no source prose, no source row, or prose that becomes empty after the
    already-frozen mechanical cleanup is retained in the exposure audit as unavailable.
    Conflicting non-empty prose for the same frozen review ID remains fatal because the
    underlying source text is ambiguous. No replacement review is selected.
    """
    required = {"reviewId", "reviewText"}
    if missing := required - set(raw_review_rows.columns):
        raise ValueError(f"Phase 6B v0.2 raw review input missing columns: {sorted(missing)}")
    frozen = {_normalize_review_id(v) for v in frozen_review_ids}
    frozen.discard("")
    d = raw_review_rows.copy()
    d["review_id"] = d["reviewId"].map(_normalize_review_id)
    d = d.loc[d["review_id"].isin(frozen)].copy()

    rows: list[dict] = []
    unavailable: list[dict] = []
    exact_dupe_rows = 0
    observed_ids: set[str] = set()
    for rid, cell in d.groupby("review_id", sort=True):
        observed_ids.add(str(rid))
        vals = [str(v) for v in cell["reviewText"].tolist() if not pd.isna(v) and str(v).strip()]
        unique = list(dict.fromkeys(vals))
        exact_dupe_rows += max(0, len(cell) - 1)
        if len(unique) == 0:
            unavailable.append({"review_id": str(rid), "unavailable_reason": "empty_source_review_text"})
            continue
        if len(unique) > 1:
            raise ValueError(f"Phase 6B v0.2 frozen review {rid} has conflicting review text rows")
        raw_text = unique[0]
        coding_text = clean_review_text_for_term_sensitivity_v01(raw_text)
        if not coding_text.strip():
            unavailable.append({"review_id": str(rid), "unavailable_reason": "empty_after_mechanical_cleaning"})
            continue
        rows.append({
            "review_id": str(rid),
            "raw_review_text_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            "coding_text_sha256": hashlib.sha256(coding_text.encode("utf-8")).hexdigest(),
            "review_text_for_coding": coding_text,
        })

    for rid in sorted(frozen - observed_ids):
        unavailable.append({"review_id": str(rid), "unavailable_reason": "source_review_row_missing"})

    out = pd.DataFrame(rows, columns=[
        "review_id", "raw_review_text_sha256", "coding_text_sha256", "review_text_for_coding"
    ])
    resolved_ids = set(out["review_id"].astype(str)) if not out.empty else set()
    unavailable_ids = {str(r["review_id"]) for r in unavailable}
    if resolved_ids & unavailable_ids:
        raise ValueError("Phase 6B v0.2 review ID cannot be both resolved and unavailable")
    if resolved_ids | unavailable_ids != frozen:
        missing = sorted(frozen - (resolved_ids | unavailable_ids))
        extra = sorted((resolved_ids | unavailable_ids) - frozen)
        raise ValueError(f"Phase 6B v0.2 frozen review resolution mismatch: missing={missing[:5]} extra={extra[:5]}")
    if out.empty:
        raise ValueError("Phase 6B v0.2 resolved no codable frozen review text")

    unavailable = sorted(unavailable, key=lambda r: (r["review_id"], r["unavailable_reason"]))
    audit = {
        "frozen_review_ids_requested": int(len(frozen)),
        "frozen_review_ids_resolved": int(len(out)),
        "frozen_review_ids_unavailable": int(len(unavailable)),
        "unavailable_frozen_reviews": unavailable,
        "exact_duplicate_source_rows_canonicalized": int(exact_dupe_rows),
        "conflicting_review_text_ids": 0,
        "nonempty_coding_text_rows": int(out["review_text_for_coding"].str.strip().ne("").sum()),
        "post_freeze_review_substitution_performed": False,
        "unavailable_review_policy": "retain_frozen_id_as_unavailable_no_substitution",
        "mechanical_cleaning_policy": "same_outcome_blind_html_archive_boilerplate_cleanup_as_phase6ar_v0_1",
    }
    return out.sort_values("review_id", kind="stable").reset_index(drop=True), audit


def build_primary_coding_packet_v02(
    selected_reviews: pd.DataFrame,
    resolved_texts: pd.DataFrame,
    *,
    random_seed: int = 6620,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"review_id", "pair_id", "blind_film_id", "review_slot", "is_top_critic", "critic_name", "publication_name"}
    if missing := required - set(selected_reviews.columns):
        raise ValueError(f"Phase 6B v0.2 selected reviews missing columns: {sorted(missing)}")
    d = selected_reviews.copy()
    d["review_id"] = d["review_id"].map(_normalize_review_id)
    t = resolved_texts.copy()
    t["review_id"] = t["review_id"].map(_normalize_review_id)
    if not set(t["review_id"]).issubset(set(d["review_id"])):
        raise ValueError("Phase 6B v0.2 resolved-text table contains review IDs outside frozen pool")
    d = d.merge(t, on="review_id", how="inner", validate="one_to_one")
    if len(d) != len(t):
        raise ValueError("Phase 6B v0.2 codable frozen review merge is not one-to-one")
    d["_hash"] = [_stable_hash(random_seed, rid) for rid in d["review_id"]]
    d = d.sort_values(["_hash", "review_id"], kind="stable").reset_index(drop=True)
    d["coding_unit_id"] = [f"P6B_U_{i:03d}" for i in range(1, len(d) + 1)]

    packet = d[["coding_unit_id", "review_text_for_coding"]].copy()
    for col in [f"C{i:02d}" for i in range(1, 12)]:
        packet[col] = ""
    packet["C12_present"] = ""
    packet["C12_memo"] = ""
    packet["coder_confidence"] = ""
    packet["analytic_memo"] = ""
    packet["coding_status"] = "not_started"

    key = d[[
        "coding_unit_id", "review_id", "pair_id", "blind_film_id", "review_slot", "is_top_critic",
        "critic_name", "publication_name", "raw_review_text_sha256", "coding_text_sha256"
    ]].copy()
    assert_blinded_packet_v02(packet)
    return packet, key


def build_recode_packet_v02(
    recode_subset: pd.DataFrame,
    blind_key: pd.DataFrame,
    resolved_texts: pd.DataFrame,
    *,
    random_seed: int = 6621,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec = recode_subset.copy()
    rec["review_id"] = rec["review_id"].map(_normalize_review_id)
    key = blind_key.copy()
    key["review_id"] = key["review_id"].map(_normalize_review_id)
    texts = resolved_texts[["review_id", "review_text_for_coding", "coding_text_sha256"]].copy()
    d = rec[["recode_id", "review_id"]].merge(
        key[["coding_unit_id", "review_id"]], on="review_id", how="inner", validate="one_to_one"
    ).merge(texts, on="review_id", how="inner", validate="one_to_one")
    d["_hash"] = [_stable_hash(random_seed, rid) for rid in d["review_id"]]
    d = d.sort_values(["_hash", "review_id"], kind="stable").reset_index(drop=True)
    d["recode_coding_unit_id"] = [f"P6B_R_{i:03d}" for i in range(1, len(d) + 1)]

    packet = d[["recode_coding_unit_id", "review_text_for_coding"]].copy()
    for col in [f"C{i:02d}" for i in range(1, 12)]:
        packet[col] = ""
    packet["C12_present"] = ""
    packet["C12_memo"] = ""
    packet["coder_confidence"] = ""
    packet["analytic_memo"] = ""
    packet["coding_status"] = "not_started"
    assert_blinded_packet_v02(packet)

    recode_key = d[["recode_coding_unit_id", "recode_id", "coding_unit_id", "review_id", "coding_text_sha256"]].copy()
    return packet, recode_key


def assert_blinded_packet_v02(packet: pd.DataFrame) -> None:
    forbidden = FORBIDDEN_PACKET_COLUMNS & set(packet.columns)
    if forbidden:
        raise ValueError(f"Phase 6B v0.2 blinded coding packet exposes forbidden columns: {sorted(forbidden)}")
    if "review_text_for_coding" not in packet.columns:
        raise ValueError("Phase 6B v0.2 coding packet must contain mechanically normalized review text")
    if packet["review_text_for_coding"].isna().any() or packet["review_text_for_coding"].astype(str).str.strip().eq("").any():
        raise ValueError("Phase 6B v0.2 coding packet contains empty text")
    expected_codes = set(CODE_COLUMNS)
    if not expected_codes.issubset(packet.columns):
        raise ValueError("Phase 6B v0.2 coding packet is missing frozen code fields")


def private_packet_manifest_records_v02(records: list[tuple[str, str, int, int, str]]) -> pd.DataFrame:
    """Create report-safe manifest records without exposing review prose."""
    return pd.DataFrame(records, columns=["artifact_role", "path", "rows", "bytes", "sha256"])
