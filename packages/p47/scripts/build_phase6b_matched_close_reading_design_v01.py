from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6b import (
    ANALYSIS_STATUS,
    ERA_ORDER,
    PHASE6B_V01_VERSION,
    coding_codebook_v01,
    coding_form_template_v01,
    prepare_pair_universe_v01,
    reliability_recode_subset_v01,
    select_era_balanced_pairs_v01,
    select_review_metadata_v01,
    strict_pair_candidates_v01,
    validate_phase6b_handoff_v01,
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


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path); outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path); outputs.append(path)


def _read_selected_review_metadata(path: Path, selected_film_ids: set[str], chunksize: int) -> pd.DataFrame:
    usecols = ["id", "reviewId", "criticName", "isTopCritic", "publicatioName"]
    pieces=[]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        keep = chunk["id"].astype(str).isin(selected_film_ids)
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError("Phase 6B found no review metadata for the frozen film sample")
    return pd.concat(pieces, ignore_index=True)


def _hypothesis_registry() -> pd.DataFrame:
    rows = [
        ("H6B01","acting_performance","critic_higher_more","primary_robust","Does matched critic-higher discourse devote more attention to acting/performance?"),
        ("H6B02","emotion_heart","audience_higher_more","primary_robust","Does matched audience-higher discourse devote more attention to emotion/heart?"),
        ("H6B03","humor_fun","critic_higher_more","primary_robust","Does matched critic-higher discourse devote more attention to humor/fun?"),
        ("H6B04","fan_ip_nostalgia","audience_higher_more","primary_robust","Does matched audience-higher discourse devote more attention to fan/IP/nostalgia framing?"),
        ("H6B05","uncertainty_hedging","critic_higher_more","primary_robust","Does matched critic-higher discourse contain more uncertainty/hedging?"),
        ("H6B06","audience_orientation","audience_higher_more","secondary_robust","Does matched audience-higher discourse more often frame the film around viewers/fans/audience fit?"),
        ("H6B07","family_accessibility","audience_higher_more","secondary_robust","Does matched audience-higher discourse more often invoke family/accessibility considerations?"),
        ("H6B08","writing_story","audience_higher_more_tentative","secondary_mixed","Is writing/story emphasis still visible qualitatively after matching?"),
        ("H6B09","blockbuster_spectacle","audience_higher_more_tentative","secondary_mixed","Is blockbuster/spectacle framing still visible qualitatively after matching?"),
        ("H6B10","evaluative_valence","no_independent_directional_claim","contextual","Does matched close reading confirm that raw valence is largely critic-score dependent rather than an independent disagreement explanation?"),
    ]
    return pd.DataFrame(rows, columns=["hypothesis_id","code_name","expected_direction","status","frozen_question"])


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6b"]["matched_structured_close_reading_v01"]

    p6ar_manifest = _load_json(ROOT / pcfg["phase6ar_output_hash_manifest"])
    p6a_manifest = _load_json(ROOT / pcfg["phase6a_output_hash_manifest"])
    p1a_manifest = _load_json(ROOT / pcfg["phase1a_output_hash_manifest"])
    p6ar_summary_path = ROOT / pcfg["input_phase6ar_summary"]
    p6ar_compliance_path = ROOT / pcfg["input_phase6ar_compliance"]
    feature_path = ROOT / pcfg["input_phase6a_film_features"]
    metadata_path = ROOT / pcfg["input_metadata_backbone"]
    for p in [p6ar_summary_path, p6ar_compliance_path]: _assert_manifest_record(p, p6ar_manifest)
    _assert_manifest_record(feature_path, p6a_manifest)
    _assert_manifest_record(metadata_path, p1a_manifest)

    p6ar_summary = _load_json(p6ar_summary_path); p6ar_compliance = _load_json(p6ar_compliance_path)
    validate_phase6b_handoff_v01(p6ar_summary, p6ar_compliance)
    features = pd.read_csv(feature_path, low_memory=False)
    metadata = pd.read_parquet(metadata_path)
    expected = int(pcfg["expected_film_rows"])
    if len(features) != expected or features["film_id"].nunique() != expected or len(metadata) != expected or metadata["film_id"].nunique() != expected:
        raise ValueError("Phase 6B requires the frozen 13,180-film one-row-per-film handoff")

    ps = pcfg["pair_sampling"]
    universe = prepare_pair_universe_v01(
        features, metadata,
        critic_score_bin_width=int(ps["critic_score_bin_width"]),
        min_reviews_per_film=int(ps["min_nonempty_reviews_per_film"]),
    )
    candidates = strict_pair_candidates_v01(universe)
    selected_pairs, era_audit = select_era_balanced_pairs_v01(
        candidates,
        pairs_per_era=int(ps["pairs_per_era"]),
        max_pairs_per_genre=int(ps["max_pairs_per_genre_soft_cap"]),
    )
    if len(selected_pairs) != int(ps["expected_pairs"]):
        raise ValueError("Phase 6B selected-pair count differs from frozen design")
    if selected_pairs["critic_higher_film_id"].nunique() + selected_pairs["audience_higher_film_id"].nunique() != int(ps["expected_films"]):
        raise ValueError("Phase 6B selected-film count differs from frozen design")
    if (selected_pairs["release_era"].value_counts().reindex(ERA_ORDER, fill_value=0) != int(ps["pairs_per_era"])).any():
        raise ValueError("Phase 6B failed the frozen era-balance requirement")

    raw_reviews = ROOT / pcfg["raw_review_csv"]
    raw_sha = assert_sha256(raw_reviews, pcfg["raw_review_sha256"])
    film_ids = set(selected_pairs["critic_higher_film_id"].astype(str)) | set(selected_pairs["audience_higher_film_id"].astype(str))
    review_meta = _read_selected_review_metadata(raw_reviews, film_ids, int(pcfg["review_csv_chunksize"]))
    rs = pcfg["review_sampling"]
    selected_reviews = select_review_metadata_v01(
        review_meta, selected_pairs,
        reviews_per_film=int(rs["reviews_per_film"]),
        target_top_critic_reviews=int(rs["target_top_critic_reviews_per_film"]),
        random_seed=int(rs["stable_hash_seed"]),
    )
    if len(selected_reviews) != int(rs["expected_selected_reviews"]):
        raise ValueError("Phase 6B selected-review count differs from frozen design")
    recode = reliability_recode_subset_v01(
        selected_reviews, fraction=float(rs["reliability_recode_fraction"]), random_seed=int(rs["reliability_seed"])
    )
    codebook = coding_codebook_v01()
    coding_form = coding_form_template_v01(selected_reviews)
    hypotheses = _hypothesis_registry()

    report_dir = ROOT / pcfg["outputs"]["report_dir"]; report_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    tables = {
        "phase6b_v01_matched_pair_sample.csv": selected_pairs,
        "phase6b_v01_pair_selection_audit.csv": era_audit,
        "phase6b_v01_strict_pair_candidates.csv": candidates,
        "phase6b_v01_selected_review_ids.csv": selected_reviews,
        "phase6b_v01_reliability_recode_subset.csv": recode,
        "phase6b_v01_coding_codebook.csv": codebook,
        "phase6b_v01_coding_form_template.csv": coding_form,
        "phase6b_v01_hypothesis_registry.csv": hypotheses,
    }
    for name, df in tables.items(): _write_csv(df, report_dir / name, outputs)

    protocol = {
        "version": PHASE6B_V01_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "purpose": "freeze_matched_qualitative_sample_review_ids_and_codebook_before_review_wording_is_examined",
        "pair_groups": list(ps["pair_groups"]),
        "pair_count": int(ps["expected_pairs"]),
        "film_count": int(ps["expected_films"]),
        "pairs_per_era": int(ps["pairs_per_era"]),
        "eras": ERA_ORDER,
        "strict_matching_keys": list(ps["strict_matching_keys"]),
        "critic_score_bin_width": int(ps["critic_score_bin_width"]),
        "minimum_nonempty_reviews_per_film": int(ps["min_nonempty_reviews_per_film"]),
        "pair_selection_cost": "absolute_critic_score_difference + 0.25*absolute_release_year_difference + 2*absolute_log2_review_support_ratio",
        "review_language_feature_used_for_pair_selection": False,
        "review_wording_examined_for_pair_selection": False,
        "reviews_per_film": int(rs["reviews_per_film"]),
        "target_top_critic_reviews_per_film": int(rs["target_top_critic_reviews_per_film"]),
        "review_selection": "metadata_only_stable_hash_with_publication_diversity",
        "review_text_column_read_during_design_freeze": False,
        "future_close_reading_review_pool_locked_to_selected_review_ids": True,
        "coding_blind_to_reception_group_and_scores": True,
        "reliability_recode_fraction": float(rs["reliability_recode_fraction"]),
        "emergent_code_status": "exploratory_memo_only_not_confirmatory",
        "future_quote_eligibility": "only_reviews_in_frozen_selected_review_ids_table",
        "causal_claim_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "estimator_model_fits": 0,
        "phase5_model_development_reopened": False,
    }
    _write_json(protocol, report_dir / "phase6b_v01_analysis_protocol.json", outputs)

    compliance = {
        "analysis_status": ANALYSIS_STATUS,
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase6a_or_phase6ar_results_replaced": False,
        "phase5_model_development_reopened": False,
        "review_text_column_read_during_design_freeze": False,
        "review_quotations_examined_during_design_freeze": False,
        "review_wording_used_for_pair_selection": False,
        "review_language_features_used_for_pair_selection": False,
        "reception_group_or_scores_exposed_in_blinded_coding_template": False,
        "future_quote_pool_limited_to_frozen_review_ids": True,
        "causal_interpretation_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "raw_review_sha256_verified": raw_sha,
    }
    _write_json(compliance, report_dir / "phase6b_v01_design_compliance.json", outputs)

    summary = {
        "version": PHASE6B_V01_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "canonical_film_rows": expected,
        "eligible_pair_group_films_at_close_reading_support_threshold": int(len(universe)),
        "strict_matched_candidate_strata": int(len(candidates)),
        "selected_pairs": int(len(selected_pairs)),
        "selected_films": int(len(film_ids)),
        "selected_reviews": int(len(selected_reviews)),
        "selected_top_critic_reviews": int(selected_reviews["is_top_critic"].astype(bool).sum()),
        "distinct_selected_publications": int(selected_reviews["publication_name"].replace("", pd.NA).nunique(dropna=True)),
        "reliability_recode_reviews": int(len(recode)),
        "genre_cap_relaxations": int(selected_pairs["genre_cap_relaxed"].astype(bool).sum()),
        "review_quotations_examined": 0,
        "estimator_model_fits_performed": 0,
        "next_stage": "Phase_6B_v0_2_execute_blinded_structured_close_reading_on_frozen_review_ids",
    }
    _write_json(summary, report_dir / "phase6b_v01_summary.json", outputs)

    report = (
        "PASS — Phase 6B v0.1 matched structured close-reading design freeze complete.\n"
        f"Canonical film universe preserved: {expected:,}\n"
        f"Strict matched candidate strata available: {len(candidates):,}\n"
        f"Frozen matched pairs: {len(selected_pairs):,} ({len(film_ids):,} films; two pairs per historical era)\n"
        f"Frozen review IDs for later blinded close reading: {len(selected_reviews):,}\n"
        f"Top Critic reviews in frozen review pool: {summary['selected_top_critic_reviews']:,}\n"
        f"Reliability recode subset: {len(recode):,} reviews\n"
        "Review quotations examined during design freeze: 0\n"
        "Review wording used for pair or review-ID selection: NO\n"
        "Review-language features used for pair selection: NO\n"
        "Estimator model fits performed: 0\n"
        "Model V1/V2 modified: NO\n"
        "Phase 5 model development reopened: NO\n"
        "Next stage: Phase 6B v0.2 blinded structured close reading on the frozen review-ID pool.\n"
    )
    complete = report_dir / "phase6b_reports_complete.txt"; complete.write_text(report, encoding="utf-8", newline="\n"); outputs.append(complete)
    manifest = report_dir / "phase6b_v01_output_hashes.json"; write_output_hash_manifest(outputs, manifest, relative_to=ROOT)
    print(report, end="")


if __name__ == "__main__":
    main()
