from __future__ import annotations

import pandas as pd

PHASE6B_V022_VERSION = "pre_coding_availability_closeout_v0.2.2"
ANALYSIS_STATUS = "post_outcome_pre_coding_availability_closeout_no_review_prose_inspection_no_substitution"


def _norm_review_id(v: object) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s


def validate_phase6b_v022_handoff(
    v01_summary: dict,
    v01_compliance: dict,
    v02_summary: dict,
    v02_compliance: dict,
    v02_audit: dict,
    selected_reviews: pd.DataFrame,
    recode_subset: pd.DataFrame,
    unavailable_reviews: pd.DataFrame,
) -> None:
    if int(v01_summary.get("selected_pairs", -1)) != 10 or int(v01_summary.get("selected_films", -1)) != 20:
        raise ValueError("Phase 6B v0.2.2 requires the frozen 10-pair / 20-film v0.1 design")
    if int(v01_summary.get("selected_reviews", -1)) != 120:
        raise ValueError("Phase 6B v0.2.2 requires the frozen 120-review v0.1 universe")
    if int(v01_summary.get("review_quotations_examined", -1)) != 0:
        raise ValueError("Phase 6B v0.2.2 requires a quotation-unexamined v0.1 handoff")

    for key in [
        "review_text_column_read_during_design_freeze",
        "review_quotations_examined_during_design_freeze",
        "review_wording_used_for_pair_selection",
        "review_language_features_used_for_pair_selection",
        "reception_group_or_scores_exposed_in_blinded_coding_template",
        "model_v1_modified", "model_v2_modified", "phase5_model_development_reopened",
        "causal_interpretation_allowed", "pre_release_prediction_claim_allowed",
    ]:
        if bool(v01_compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2.2 v0.1 handoff violates guardrail: {key}")

    if int(v02_summary.get("frozen_selected_reviews", -1)) != 120:
        raise ValueError("Phase 6B v0.2.2 requires the v0.2.1 frozen 120-review universe")
    codable = int(v02_summary.get("primary_blinded_coding_units", -1))
    unavailable = int(v02_summary.get("unavailable_frozen_review_texts", -1))
    if codable + unavailable != 120:
        raise ValueError("Phase 6B v0.2.2 requires codable + unavailable = 120")
    recode = int(v02_summary.get("reliability_recode_units", -1))
    unavailable_recode = int(v02_summary.get("unavailable_reliability_recode_ids", -1))
    if recode + unavailable_recode != 24:
        raise ValueError("Phase 6B v0.2.2 requires codable + unavailable reliability IDs = 24")
    if int(v02_summary.get("post_freeze_review_substitutions", -1)) != 0:
        raise ValueError("Phase 6B v0.2.2 prohibits post-freeze review substitution")

    required_true = [
        "review_text_read_scope_limited_to_frozen_120_review_ids",
        "unavailable_frozen_review_ids_retained_in_audit",
        "primary_coding_packet_blind_to_pair_film_review_identity",
        "primary_coding_packet_blind_to_scores_and_reception_group",
        "primary_coding_packet_blind_to_critic_and_publication",
    ]
    for key in required_true:
        if not bool(v02_compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2.2 v0.2.1 handoff failed guardrail: {key}")
    for key in [
        "unavailable_frozen_review_texts_substituted",
        "review_text_persisted_in_reports",
        "phase6b_v01_sample_review_ids_codebook_hypotheses_changed",
        "model_v1_modified", "model_v2_modified", "phase5_model_development_reopened",
        "causal_interpretation_allowed", "pre_release_prediction_claim_allowed",
    ]:
        if bool(v02_compliance.get(key)):
            raise ValueError(f"Phase 6B v0.2.2 v0.2.1 handoff violates guardrail: {key}")
    if bool(v02_audit.get("post_freeze_review_substitution_performed", True)):
        raise ValueError("Phase 6B v0.2.2 exposure audit shows review substitution")

    if len(selected_reviews) != 120 or selected_reviews["review_id"].map(_norm_review_id).nunique() != 120:
        raise ValueError("Phase 6B v0.2.2 selected-review input must contain 120 unique review IDs")
    if len(recode_subset) != 24 or recode_subset["review_id"].map(_norm_review_id).nunique() != 24:
        raise ValueError("Phase 6B v0.2.2 reliability input must contain 24 unique review IDs")
    if not set(recode_subset["review_id"].map(_norm_review_id)).issubset(set(selected_reviews["review_id"].map(_norm_review_id))):
        raise ValueError("Phase 6B v0.2.2 reliability subset must remain inside the frozen review pool")
    if len(unavailable_reviews) != unavailable:
        raise ValueError("Phase 6B v0.2.2 unavailable-review table disagrees with v0.2.1 summary")
    if unavailable_reviews["review_id"].map(_norm_review_id).nunique() != unavailable:
        raise ValueError("Phase 6B v0.2.2 unavailable-review IDs must be unique")


def availability_by_blind_film_v022(
    selected_reviews: pd.DataFrame,
    recode_subset: pd.DataFrame,
    unavailable_reviews: pd.DataFrame,
    *,
    reviews_per_film: int = 6,
    primary_min_codable_reviews_per_film: int = 4,
    expected_blind_films: int = 20,
) -> pd.DataFrame:
    required = {"pair_id", "blind_film_id", "review_id"}
    if missing := required - set(selected_reviews.columns):
        raise ValueError(f"Phase 6B v0.2.2 selected-review table missing columns: {sorted(missing)}")
    if "review_id" not in recode_subset.columns or "review_id" not in unavailable_reviews.columns:
        raise ValueError("Phase 6B v0.2.2 availability inputs require review_id")

    sel = selected_reviews.copy()
    sel["review_id"] = sel["review_id"].map(_norm_review_id)
    rec = recode_subset.copy(); rec["review_id"] = rec["review_id"].map(_norm_review_id)
    unavailable_ids = set(unavailable_reviews["review_id"].map(_norm_review_id))
    recode_ids = set(rec["review_id"])
    sel["codable"] = ~sel["review_id"].isin(unavailable_ids)
    sel["is_recode"] = sel["review_id"].isin(recode_ids)
    sel["codable_recode"] = sel["is_recode"] & sel["codable"]
    sel["unavailable_recode"] = sel["is_recode"] & ~sel["codable"]

    rows = []
    for (pair_id, blind_film_id), cell in sel.groupby(["pair_id", "blind_film_id"], sort=True):
        frozen_n = int(len(cell))
        if frozen_n != int(reviews_per_film):
            raise ValueError(f"Phase 6B v0.2.2 frozen review count differs from design for {pair_id}/{blind_film_id}")
        codable_n = int(cell["codable"].sum())
        unavailable_n = frozen_n - codable_n
        if codable_n == reviews_per_film:
            film_status = "primary_full_coverage"
        elif codable_n >= int(primary_min_codable_reviews_per_film):
            film_status = "primary_partial_coverage"
        else:
            film_status = "contextual_insufficient_for_primary_pair_synthesis"
        rows.append({
            "pair_id": str(pair_id),
            "blind_film_id": str(blind_film_id),
            "frozen_review_ids": frozen_n,
            "codable_review_ids": codable_n,
            "unavailable_review_ids": unavailable_n,
            "frozen_reliability_ids": int(cell["is_recode"].sum()),
            "codable_reliability_ids": int(cell["codable_recode"].sum()),
            "unavailable_reliability_ids": int(cell["unavailable_recode"].sum()),
            "film_coverage_status": film_status,
        })
    out = pd.DataFrame(rows).sort_values(["pair_id", "blind_film_id"], kind="stable").reset_index(drop=True)
    if len(out) != int(expected_blind_films):
        raise ValueError(f"Phase 6B v0.2.2 availability audit must contain exactly {expected_blind_films} blind films")
    return out


def availability_by_pair_v022(
    film_coverage: pd.DataFrame,
    *,
    primary_min_codable_reviews_per_film: int = 4,
    expected_pairs: int = 10,
) -> pd.DataFrame:
    required = {"pair_id", "blind_film_id", "frozen_review_ids", "codable_review_ids", "unavailable_review_ids",
                "frozen_reliability_ids", "codable_reliability_ids", "unavailable_reliability_ids"}
    if missing := required - set(film_coverage.columns):
        raise ValueError(f"Phase 6B v0.2.2 film coverage missing columns: {sorted(missing)}")
    rows = []
    for pair_id, cell in film_coverage.groupby("pair_id", sort=True):
        if len(cell) != 2:
            raise ValueError(f"Phase 6B v0.2.2 pair {pair_id} must contain exactly two blind films")
        c = cell.sort_values("blind_film_id", kind="stable").reset_index(drop=True)
        min_side = int(c["codable_review_ids"].min())
        total_codable = int(c["codable_review_ids"].sum())
        if min_side >= int(primary_min_codable_reviews_per_film):
            status = "primary_full" if min_side == 6 and total_codable == 12 else "primary_partial"
            included = True
        else:
            status = "contextual_only_insufficient_balanced_text_coverage"
            included = False
        rows.append({
            "pair_id": str(pair_id),
            "blind_film_1": str(c.loc[0, "blind_film_id"]),
            "blind_film_1_codable_reviews": int(c.loc[0, "codable_review_ids"]),
            "blind_film_2": str(c.loc[1, "blind_film_id"]),
            "blind_film_2_codable_reviews": int(c.loc[1, "codable_review_ids"]),
            "pair_frozen_review_ids": int(c["frozen_review_ids"].sum()),
            "pair_codable_review_ids": total_codable,
            "pair_unavailable_review_ids": int(c["unavailable_review_ids"].sum()),
            "pair_frozen_reliability_ids": int(c["frozen_reliability_ids"].sum()),
            "pair_codable_reliability_ids": int(c["codable_reliability_ids"].sum()),
            "pair_unavailable_reliability_ids": int(c["unavailable_reliability_ids"].sum()),
            "minimum_codable_reviews_on_either_side": min_side,
            "pair_synthesis_status": status,
            "included_in_primary_matched_pair_synthesis": included,
            "all_codable_reviews_still_require_blinded_coding": True,
            "post_freeze_review_substitution_allowed": False,
        })
    out = pd.DataFrame(rows).sort_values("pair_id", kind="stable").reset_index(drop=True)
    if len(out) != int(expected_pairs):
        raise ValueError(f"Phase 6B v0.2.2 pair availability audit must contain exactly {expected_pairs} pairs")
    return out


def coding_coverage_decision_v022(
    film_coverage: pd.DataFrame,
    pair_coverage: pd.DataFrame,
    *,
    primary_min_codable_reviews_per_film: int = 4,
) -> dict:
    primary = pair_coverage.loc[pair_coverage["included_in_primary_matched_pair_synthesis"].astype(bool)]
    contextual = pair_coverage.loc[~pair_coverage["included_in_primary_matched_pair_synthesis"].astype(bool)]
    return {
        "version": PHASE6B_V022_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "frozen_pair_count": int(len(pair_coverage)),
        "frozen_film_count": int(len(film_coverage)),
        "frozen_review_id_count": int(film_coverage["frozen_review_ids"].sum()),
        "codable_review_id_count": int(film_coverage["codable_review_ids"].sum()),
        "unavailable_review_id_count": int(film_coverage["unavailable_review_ids"].sum()),
        "frozen_reliability_id_count": int(film_coverage["frozen_reliability_ids"].sum()),
        "codable_reliability_id_count": int(film_coverage["codable_reliability_ids"].sum()),
        "unavailable_reliability_id_count": int(film_coverage["unavailable_reliability_ids"].sum()),
        "primary_minimum_codable_reviews_per_film": int(primary_min_codable_reviews_per_film),
        "primary_matched_pairs": int(len(primary)),
        "contextual_only_pairs": int(len(contextual)),
        "primary_matched_films": int(2 * len(primary)),
        "contextual_only_films": int(2 * len(contextual)),
        "contextual_pair_ids": contextual["pair_id"].astype(str).tolist(),
        "primary_pair_ids": primary["pair_id"].astype(str).tolist(),
        "all_codable_reviews_remain_in_blinded_coding_packet": True,
        "contextual_pair_reviews_still_coded": True,
        "contextual_pair_excluded_from_primary_pair_level_synthesis": True,
        "reliability_analysis_uses_all_codable_frozen_recode_units": True,
        "reliability_balance_required_within_each_pair": False,
        "post_freeze_review_substitutions": 0,
        "frozen_review_ids_changed": False,
        "sealed_keys_opened_or_parsed": False,
        "review_prose_read_or_inspected": False,
        "model_v1_or_v2_modified": False,
        "phase5_model_development_reopened": False,
        "causal_claim_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "next_stage": "complete_blinded_primary_coding_using_frozen_v0.2.2_pair_hierarchy_then_reliability_recode_before_unblinding",
    }
