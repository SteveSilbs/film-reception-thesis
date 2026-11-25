from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b import ANALYSIS_STATUS, ERA_ORDER, STRICT_KEYS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["matched_structured_close_reading_v01"]
    d = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(d / "phase6b_v01_output_hashes.json", relative_to=ROOT)
    summary=json.loads((d/"phase6b_v01_summary.json").read_text(encoding="utf-8"))
    compliance=json.loads((d/"phase6b_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol=json.loads((d/"phase6b_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    pairs=pd.read_csv(d/"phase6b_v01_matched_pair_sample.csv", low_memory=False)
    reviews=pd.read_csv(d/"phase6b_v01_selected_review_ids.csv", low_memory=False)
    recode=pd.read_csv(d/"phase6b_v01_reliability_recode_subset.csv", low_memory=False)
    codebook=pd.read_csv(d/"phase6b_v01_coding_codebook.csv", low_memory=False)
    form=pd.read_csv(d/"phase6b_v01_coding_form_template.csv", low_memory=False)
    hypotheses=pd.read_csv(d/"phase6b_v01_hypothesis_registry.csv", low_memory=False)

    if summary.get("analysis_status") != ANALYSIS_STATUS or int(summary.get("canonical_film_rows",-1)) != 13180:
        raise ValueError("Phase 6B summary differs from frozen design")
    if int(summary.get("selected_pairs",-1)) != int(pcfg["pair_sampling"]["expected_pairs"]):
        raise ValueError("Phase 6B pair count differs from frozen design")
    if int(summary.get("selected_films",-1)) != int(pcfg["pair_sampling"]["expected_films"]):
        raise ValueError("Phase 6B film count differs from frozen design")
    if int(summary.get("selected_reviews",-1)) != int(pcfg["review_sampling"]["expected_selected_reviews"]):
        raise ValueError("Phase 6B review-ID pool differs from frozen design")
    if int(summary.get("review_quotations_examined",-1)) != 0 or int(summary.get("estimator_model_fits_performed",-1)) != 0:
        raise ValueError("Phase 6B design freeze cannot examine quotations or fit estimators")

    forbidden_true=[
        "model_v1_modified","model_v2_modified","phase6a_or_phase6ar_results_replaced",
        "phase5_model_development_reopened","review_text_column_read_during_design_freeze",
        "review_quotations_examined_during_design_freeze","review_wording_used_for_pair_selection",
        "review_language_features_used_for_pair_selection","reception_group_or_scores_exposed_in_blinded_coding_template",
        "causal_interpretation_allowed","pre_release_prediction_claim_allowed",
    ]
    for k in forbidden_true:
        if bool(compliance.get(k)):
            raise ValueError(f"Phase 6B compliance violates frozen guardrail: {k}")
    if not bool(compliance.get("future_quote_pool_limited_to_frozen_review_ids")):
        raise ValueError("Phase 6B future quote pool must be frozen")
    if bool(protocol.get("review_text_column_read_during_design_freeze")) or bool(protocol.get("review_language_feature_used_for_pair_selection")):
        raise ValueError("Phase 6B protocol examined language before freeze")

    if pairs["pair_id"].duplicated().any() or len(pairs) != int(pcfg["pair_sampling"]["expected_pairs"]):
        raise ValueError("Phase 6B pair sample is not unique")
    if set(pairs["release_era"].astype(str)) != set(ERA_ORDER):
        raise ValueError("Phase 6B pair sample does not cover all historical eras")
    if not (pairs["release_era"].value_counts().reindex(ERA_ORDER, fill_value=0) == int(pcfg["pair_sampling"]["pairs_per_era"])).all():
        raise ValueError("Phase 6B era quotas differ from frozen design")
    for k in STRICT_KEYS:
        if k not in pairs.columns:
            raise ValueError(f"Phase 6B pair sample missing strict match key {k}")
    # Group films must be distinct across all pairs.
    film_ids=pd.concat([pairs["critic_higher_film_id"].astype(str),pairs["audience_higher_film_id"].astype(str)])
    if film_ids.nunique()!=len(film_ids):
        raise ValueError("Phase 6B selected film appears in more than one pair")

    if "reviewText" in reviews.columns or "review_text" in reviews.columns:
        raise ValueError("Phase 6B design output must not contain review text")
    if reviews["review_id"].duplicated().any():
        raise ValueError("Phase 6B frozen review IDs must be unique")
    per_film=reviews.groupby("film_id").size()
    if not (per_film == int(pcfg["review_sampling"]["reviews_per_film"])).all():
        raise ValueError("Phase 6B review count per film differs from frozen design")
    if len(recode) != int(round(len(reviews)*float(pcfg["review_sampling"]["reliability_recode_fraction"]))):
        raise ValueError("Phase 6B recode subset differs from frozen fraction")
    if not set(recode["review_id"].astype(str)).issubset(set(reviews["review_id"].astype(str))):
        raise ValueError("Phase 6B recode subset includes non-frozen reviews")

    if len(codebook)!=12 or len(hypotheses)!=10:
        raise ValueError("Phase 6B frozen coding/hypothesis registries differ from design")
    forbidden_form={"film_id","title","critic_score","audience_score","score_gap","gap_direction_class"}
    if forbidden_form & set(form.columns):
        raise ValueError("Phase 6B blinded coding form exposes reception identity/outcomes")
    if set(form["review_id"].astype(str)) != set(reviews["review_id"].astype(str)):
        raise ValueError("Phase 6B coding form is not keyed to the frozen review pool")

    print("PASS — all Phase 6B v0.1 matched-sample, review-ID freeze, blinding, coding-protocol, hash, and no-quotation-examination guardrails verified.")


if __name__ == "__main__":
    main()
