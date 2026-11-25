from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/"src") not in sys.path: sys.path.insert(0,str(ROOT/"src"))

from dmc_thesis.phase6a import ANALYSIS_STATUS, GROUP_ORDER, LEGACY_THEME_KEYWORDS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main()->None:
    cfg=yaml.safe_load((ROOT/"config"/"project.yaml").read_text(encoding="utf-8"))
    pcfg=cfg["phase6a"]["review_language_analysis_v01"]; report_dir=ROOT/pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir/"phase6a_v01_output_hashes.json",relative_to=ROOT)
    summary=json.loads((report_dir/"phase6a_v01_summary.json").read_text(encoding="utf-8")); compliance=json.loads((report_dir/"phase6a_v01_design_compliance.json").read_text(encoding="utf-8")); protocol=json.loads((report_dir/"phase6a_v01_analysis_protocol.json").read_text(encoding="utf-8")); source=json.loads((report_dir/"phase6a_v01_source_audit.json").read_text(encoding="utf-8"))
    features=pd.read_csv(report_dir/"phase6a_v01_film_level_review_language_features.csv",low_memory=False)
    omni=pd.read_csv(report_dir/"phase6a_v01_all_critic_language_feature_omnibus_tests.csv",low_memory=False)
    top=pd.read_csv(report_dir/"phase6a_v01_top_critic_language_feature_omnibus_tests.csv",low_memory=False)
    themes=pd.read_csv(report_dir/"phase6a_v01_theme_presence_tests.csv",low_memory=False)
    discovery=pd.read_csv(report_dir/"phase6a_v01_ngram_discovery_terms.csv",low_memory=False)
    replication=pd.read_csv(report_dir/"phase6a_v01_ngram_temporal_replication.csv",low_memory=False)
    tfidf=pd.read_csv(report_dir/"phase6a_v01_tfidf_distinctive_terms_discovery.csv",low_memory=False)
    close=pd.read_csv(report_dir/"phase6a_v01_close_reading_candidate_films.csv",low_memory=False)
    figures=pd.read_csv(report_dir/"phase6a_v01_figure_registry.csv",low_memory=False)
    sensitivity=pd.read_csv(report_dir/"phase6a_v01_review_support_sensitivity.csv",low_memory=False)

    if summary.get("analysis_status")!=ANALYSIS_STATUS or int(summary.get("estimator_model_fits_performed",-1))!=0 or bool(summary.get("model_v2_specs_changed")): raise ValueError("Phase 6A summary violates post-outcome/no-modeling status")
    if int(summary.get("canonical_film_rows",-1))!=13180 or len(features)!=13180 or features["film_id"].nunique()!=13180: raise ValueError("Phase 6A film-level feature table must preserve the 13,180-film universe")
    forbidden_text_columns={"all_review_text","top_critic_review_text","review_text","reviewtext"}
    if any(str(c).strip().casefold() in forbidden_text_columns or str(c).strip().casefold().endswith("_review_text") for c in features.columns):
        raise ValueError("Phase 6A persistent film feature table must not export raw review text")
    if source.get("raw_review_sha256")!=pcfg["raw_review_sha256"] or int(source.get("conflicting_repeated_review_ids",-1))!=0: raise ValueError("Phase 6A source audit does not match the pinned review source/duplicate rules")
    for key in ["raw_review_text_exported_to_reports","movie_synopsis_used","critics_consensus_used","review_state_used_as_language_feature","original_score_used_as_language_feature","score_sentiment_used_as_language_feature"]:
        if bool(source.get(key)): raise ValueError(f"Phase 6A source audit violates text-source policy: {key}")
    forbidden=["phase5_model_development_reopened","model_v1_modified","model_v2_modified","post_outcome_review_language_used_as_predictor","review_text_claimed_pre_release","raw_review_text_exported","movie_description_or_synopsis_mixed_into_review_corpus","global_ngram_vocabulary_learned_from_replication_period","ngram_terms_selected_and_tested_on_same_full_period","causal_language_allowed","2019_2023_claimed_as_new_independent_v2_test"]
    for key in forbidden:
        if bool(compliance.get(key)): raise ValueError(f"Phase 6A compliance violates guardrail: {key}")
    if int(compliance.get("estimator_model_fits_performed",-1))!=0 or int(protocol.get("estimator_model_fits_performed",-1))!=0: raise ValueError("Phase 6A must perform zero estimator fits")
    if protocol.get("critic_review_text_source")!="reviewText_only" or bool(protocol.get("pre_release_prediction_claim_allowed")) or bool(protocol.get("causal_claim_allowed")): raise ValueError("Phase 6A protocol misstates review-language role")
    if set(themes["theme"].astype(str))!=set(LEGACY_THEME_KEYWORDS): raise ValueError("Phase 6A legacy theme registry is incomplete")
    if len(omni)<20 or len(top)<20 or not {"effect_size_epsilon_sq","fdr_bh_q"}.issubset(omni.columns): raise ValueError("Phase 6A numeric language tests are incomplete")
    if len(sensitivity)!=5 or set(sensitivity["minimum_nonempty_reviews"].astype(int))!={1,5,10,20,40}: raise ValueError("Phase 6A review-support sensitivity thresholds differ from the frozen plan")
    if discovery["term"].duplicated().any() or (len(replication) and replication["term"].duplicated().any()): raise ValueError("Phase 6A n-gram tables contain duplicate terms")
    if len(replication) and not set(replication["term"]).issubset(set(discovery.loc[discovery["passes_discovery_gate"].astype(bool),"term"])): raise ValueError("Phase 6A replication contains a term not selected in the discovery period")
    if len(tfidf) and set(tfidf["group"].astype(str))!=set(GROUP_ORDER): raise ValueError("Phase 6A TF-IDF output is missing a reception group")
    if len(close)!=18 or close.groupby("gap_direction_class").size().to_dict()!={g:6 for g in GROUP_ORDER}: raise ValueError("Phase 6A close-reading candidate table must contain six deterministic films per group")
    if len(figures)!=6 or int(figures["reporting_role"].eq("main_text").sum())!=4 or int(figures["reporting_role"].eq("appendix").sum())!=2: raise ValueError("Phase 6A figure registry does not match the frozen reporting plan")
    print("PASS — all Phase 6A v0.1 review-language hashes, discourse-analysis outputs, temporal-replication rules, and post-model-development guardrails verified.")

if __name__=="__main__": main()
