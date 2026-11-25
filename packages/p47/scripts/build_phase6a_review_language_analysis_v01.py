from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6a import (
    ANALYSIS_STATUS,
    GROUP_ORDER,
    LEGACY_THEME_KEYWORDS,
    PHASE6A_V01_VERSION,
    aggregate_review_text_for_films_v01,
    build_film_level_language_features_v01,
    ngram_discovery_and_replication_v01,
    numeric_feature_columns_v01,
    omnibus_language_tests_v01,
    pairwise_language_tests_v01,
    review_support_sensitivity_v01,
    score_gap_correlations_v01,
    select_close_reading_candidates_v01,
    tfidf_distinctive_terms_v01,
    theme_presence_tests_v01,
    theme_temporal_stability_v01,
    validate_phase6a_handoff_v01,
)
from dmc_thesis.reproducibility import (
    assert_sha256,
    sha256_file,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_manifest_record(path: Path, manifest: dict) -> None:
    rel = path.relative_to(ROOT).as_posix()
    matches = [r for r in manifest.get("files", []) if r.get("path") == rel]
    if len(matches) != 1:
        raise ValueError(f"Frozen manifest does not uniquely identify {rel}")
    record = matches[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != record["sha256"] or path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"Frozen input integrity mismatch: {rel}")


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path); outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path); outputs.append(path)


def _savefig(path: Path, outputs: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(path, dpi=180, bbox_inches="tight"); plt.close(); outputs.append(path)


def _plot_effect_sizes(omnibus: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    top = omnibus.sort_values("effect_size_epsilon_sq", ascending=False).head(18).sort_values("effect_size_epsilon_sq")
    plt.figure(figsize=(9, 7)); plt.barh(top["feature"].str.replace("all_", "", regex=False), top["effect_size_epsilon_sq"])
    plt.xlabel("Kruskal–Wallis epsilon-squared"); plt.title("Critic-review language feature effect sizes")
    _savefig(path, outputs)


def _plot_theme_heatmap(features: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    themes=list(LEGACY_THEME_KEYWORDS)
    arr=[]
    for theme in themes:
        col=f"all_theme_{theme}_rate_per_1000_words"
        arr.append([pd.to_numeric(features.loc[features["gap_direction_class"].eq(g),col],errors="coerce").mean() for g in GROUP_ORDER])
    mat=np.asarray(arr,float)
    plt.figure(figsize=(8,8)); im=plt.imshow(mat,aspect="auto")
    plt.colorbar(im,label="Theme mentions per 1,000 words")
    plt.xticks(range(3),["Critic higher","Similar","Audience higher"],rotation=15)
    plt.yticks(range(len(themes)),[x.replace("_"," ") for x in themes]); plt.title("Legacy theme prevalence in archived critic reviews")
    _savefig(path, outputs)


def _plot_replicated_terms(replication: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    if len(replication)==0 or not replication.get("temporally_replicated",pd.Series(dtype=bool)).any():
        plt.figure(figsize=(8,4)); plt.text(0.5,0.5,"No terms met the frozen temporal-replication criterion",ha="center",va="center"); plt.axis("off")
    else:
        top=replication.loc[replication["temporally_replicated"]].sort_values("replication_cramers_v",ascending=False).head(20).sort_values("replication_cramers_v")
        labels=[f"{r.term}  [{r.replication_max_group}]" for r in top.itertuples(index=False)]
        plt.figure(figsize=(10,8)); plt.barh(labels,top["replication_cramers_v"]); plt.xlabel("Replication Cramér's V"); plt.title("Temporally replicated critic-review terms and phrases")
    _savefig(path, outputs)


def _plot_theme_temporal(stability: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    piv=stability.pivot(index="theme",columns="era",values="audience_higher_minus_critic_higher_mean_rate")
    desired=["1970-1989","1990-1999","2000-2009","2010-2018","2019-2023"]
    piv=piv.reindex(columns=desired)
    plt.figure(figsize=(9,8)); im=plt.imshow(piv.to_numpy(float),aspect="auto")
    plt.colorbar(im,label="Audience-higher minus critic-higher theme rate")
    plt.xticks(range(len(piv.columns)),piv.columns,rotation=30); plt.yticks(range(len(piv.index)),[x.replace("_"," ") for x in piv.index]); plt.title("Temporal stability of critic-review theme differences")
    _savefig(path, outputs)


def _plot_valence(features: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    rows=[]
    for g in GROUP_ORDER:
        sub=features.loc[features["gap_direction_class"].eq(g)]
        rows.append((g,pd.to_numeric(sub["all_positive_rate_per_1000_words"],errors="coerce").mean(),pd.to_numeric(sub["all_negative_rate_per_1000_words"],errors="coerce").mean()))
    x=np.arange(3); width=.36
    plt.figure(figsize=(8,5)); plt.bar(x-width/2,[r[1] for r in rows],width,label="Positive"); plt.bar(x+width/2,[r[2] for r in rows],width,label="Negative")
    plt.xticks(x,["Critic higher","Similar","Audience higher"]); plt.ylabel("Lexicon matches per 1,000 words"); plt.title("Evaluative language by critic–audience reception relationship"); plt.legend()
    _savefig(path, outputs)


def _plot_top_critic_sensitivity(all_omni: pd.DataFrame, top_omni: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    a=all_omni[["feature","effect_size_epsilon_sq"]].rename(columns={"effect_size_epsilon_sq":"all_critics"})
    t=top_omni[["feature","effect_size_epsilon_sq"]].rename(columns={"effect_size_epsilon_sq":"top_critics"})
    m=a.merge(t,on="feature",how="inner").dropna().sort_values("all_critics",ascending=False).head(20)
    plt.figure(figsize=(7,6)); plt.scatter(m["all_critics"],m["top_critics"]); lim=max(float(m[["all_critics","top_critics"]].max().max()),.001); plt.plot([0,lim],[0,lim],linestyle="--")
    for r in m.itertuples(index=False): plt.annotate(str(r.feature).replace("all_","").replace("top_",""),(r.all_critics,r.top_critics),fontsize=7)
    plt.xlabel("All-critic epsilon-squared"); plt.ylabel("Top-critic epsilon-squared"); plt.title("All critics versus Top Critic language-effect sizes")
    _savefig(path, outputs)


def main() -> None:
    cfg=yaml.safe_load((ROOT/"config"/"project.yaml").read_text(encoding="utf-8"))
    pcfg=cfg["phase6a"]["review_language_analysis_v01"]

    phase5e_manifest=_load_json(ROOT/pcfg["phase5e_output_hash_manifest"])
    phase1a_manifest=_load_json(ROOT/pcfg["phase1a_output_hash_manifest"])
    phase1c_manifest=_load_json(ROOT/pcfg["phase1c_output_hash_manifest"])
    p5e_summary_path=ROOT/pcfg["input_phase5e_summary"]; p5e_compliance_path=ROOT/pcfg["input_phase5e_compliance"]
    metadata_path=ROOT/pcfg["input_metadata_backbone"]; outcomes_path=ROOT/pcfg["input_outcomes"]
    for p,m in [(p5e_summary_path,phase5e_manifest),(p5e_compliance_path,phase5e_manifest),(metadata_path,phase1a_manifest),(outcomes_path,phase1c_manifest)]: _assert_manifest_record(p,m)
    phase5e_summary=_load_json(p5e_summary_path); phase5e_compliance=_load_json(p5e_compliance_path); validate_phase6a_handoff_v01(phase5e_summary,phase5e_compliance)

    raw_reviews=ROOT/pcfg["raw_review_csv"]
    raw_sha=assert_sha256(raw_reviews,pcfg["raw_review_sha256"])
    metadata=pd.read_parquet(metadata_path); outcomes=pd.read_parquet(outcomes_path)
    expected=int(pcfg["expected_film_rows"])
    if len(metadata)!=expected or len(outcomes)!=expected or metadata["film_id"].nunique()!=expected or outcomes["film_id"].nunique()!=expected: raise ValueError("Phase 6A canonical film handoffs do not match expected one-row-per-film corpus")

    docs,audit=aggregate_review_text_for_films_v01(raw_reviews,film_ids=metadata["film_id"],chunksize=int(pcfg["review_csv_chunksize"]))
    features=build_film_level_language_features_v01(docs,outcomes,metadata)
    primary_min=int(pcfg["principal_min_nonempty_reviews"]); top_min=int(pcfg["top_critic_min_nonempty_reviews"])
    primary=features.loc[features["nonempty_review_text_count"]>=primary_min].copy()
    top=features.loc[features["nonempty_top_critic_review_text_count"]>=top_min].copy()
    if not set(GROUP_ORDER).issubset(set(primary["gap_direction_class"].astype(str))): raise ValueError("Phase 6A primary review corpus does not contain all three reception groups")

    all_cols=numeric_feature_columns_v01("all_"); top_cols=numeric_feature_columns_v01("top_")
    all_omni=omnibus_language_tests_v01(primary,all_cols); all_pair=pairwise_language_tests_v01(primary,all_cols); all_corr=score_gap_correlations_v01(primary,all_cols); all_theme=theme_presence_tests_v01(primary,"all_")
    top_omni=omnibus_language_tests_v01(top,top_cols); top_pair=pairwise_language_tests_v01(top,top_cols); top_corr=score_gap_correlations_v01(top,top_cols); top_theme=theme_presence_tests_v01(top,"top_")

    docs_for_terms=metadata[["film_id","title","release_date_us_rt"]].merge(outcomes[["film_id","gap_direction_class","score_gap"]],on="film_id",validate="one_to_one").merge(docs[["film_id","nonempty_review_text_count","all_review_text"]],on="film_id",how="left",validate="one_to_one")
    docs_for_terms["all_review_text"]=docs_for_terms["all_review_text"].fillna(""); docs_for_terms["nonempty_review_text_count"]=docs_for_terms["nonempty_review_text_count"].fillna(0).astype(int); docs_for_terms["release_year"]=pd.to_datetime(docs_for_terms["release_date_us_rt"],errors="raise").dt.year
    docs_for_terms=docs_for_terms.loc[docs_for_terms["nonempty_review_text_count"]>=primary_min].copy()
    discovery,replication,ngram_audit=ngram_discovery_and_replication_v01(docs_for_terms,discovery_end_year=int(pcfg["ngram"]["discovery_end_year"]),replication_start_year=int(pcfg["ngram"]["replication_start_year"]),min_df=int(pcfg["ngram"]["min_df"]),max_df=float(pcfg["ngram"]["max_df"]),max_features=int(pcfg["ngram"]["max_features"]),discovery_q=float(pcfg["ngram"]["discovery_fdr_q"]),replication_q=float(pcfg["ngram"]["replication_fdr_q"]),min_prevalence_diff=float(pcfg["ngram"]["minimum_prevalence_difference"]))
    tfidf=tfidf_distinctive_terms_v01(docs_for_terms,discovery_end_year=int(pcfg["ngram"]["discovery_end_year"]),min_df=int(pcfg["ngram"]["min_df"]),max_df=float(pcfg["ngram"]["max_df"]),max_features=int(pcfg["ngram"]["max_features"]),top_n=int(pcfg["tfidf_top_terms_per_group"]))
    temporal=theme_temporal_stability_v01(primary,"all_"); sensitivity=review_support_sensitivity_v01(features,list(map(int,pcfg["support_sensitivity_thresholds"]))); close=select_close_reading_candidates_v01(primary,per_group=int(pcfg["close_reading"]["films_per_group"]),median_slots=int(pcfg["close_reading"]["median_gap_slots_per_group"]))

    # Drop all text before persistent export.
    persistent=features.drop(columns=[c for c in features.columns if c.endswith("review_text") or c in {"all_review_text","top_critic_review_text"}],errors="ignore")
    report_dir=ROOT/pcfg["outputs"]["report_dir"]; fig_dir=ROOT/pcfg["outputs"]["figures_dir"]; report_dir.mkdir(parents=True,exist_ok=True); fig_dir.mkdir(parents=True,exist_ok=True)
    outputs=[]
    tables={
      "phase6a_v01_film_level_review_language_features.csv":persistent,
      "phase6a_v01_all_critic_language_feature_omnibus_tests.csv":all_omni,
      "phase6a_v01_all_critic_language_feature_pairwise_tests.csv":all_pair,
      "phase6a_v01_all_critic_language_score_gap_correlations.csv":all_corr,
      "phase6a_v01_top_critic_language_feature_omnibus_tests.csv":top_omni,
      "phase6a_v01_top_critic_language_feature_pairwise_tests.csv":top_pair,
      "phase6a_v01_top_critic_language_score_gap_correlations.csv":top_corr,
      "phase6a_v01_theme_presence_tests.csv":all_theme,
      "phase6a_v01_top_critic_theme_presence_tests.csv":top_theme,
      "phase6a_v01_ngram_discovery_terms.csv":discovery,
      "phase6a_v01_ngram_temporal_replication.csv":replication,
      "phase6a_v01_tfidf_distinctive_terms_discovery.csv":tfidf,
      "phase6a_v01_theme_temporal_stability.csv":temporal,
      "phase6a_v01_review_support_sensitivity.csv":sensitivity,
      "phase6a_v01_close_reading_candidate_films.csv":close,
    }
    for name,df in tables.items(): _write_csv(df,report_dir/name,outputs)
    parquet=report_dir/"phase6a_v01_film_level_review_language_features.parquet"; write_parquet_deterministic(persistent,parquet,pyarrow_version="18.1.0"); outputs.append(parquet)

    figure_registry=[]
    specs=[
      ("P6A_F01","language_feature_effect_sizes","phase6a_fig01_language_feature_effect_sizes.png",_plot_effect_sizes,(all_omni,),"main_text"),
      ("P6A_F02","theme_prevalence_heatmap","phase6a_fig02_theme_prevalence_heatmap.png",_plot_theme_heatmap,(primary,),"main_text"),
      ("P6A_F03","temporally_replicated_terms","phase6a_fig03_temporally_replicated_terms.png",_plot_replicated_terms,(replication,),"main_text"),
      ("P6A_F04","theme_temporal_stability","phase6a_fig04_theme_temporal_stability.png",_plot_theme_temporal,(temporal,),"appendix"),
      ("P6A_F05","evaluative_valence","phase6a_fig05_evaluative_valence.png",_plot_valence,(primary,),"main_text"),
      ("P6A_F06","top_critic_sensitivity","phase6a_fig06_top_critic_sensitivity.png",_plot_top_critic_sensitivity,(all_omni,top_omni),"appendix"),
    ]
    for fid,role,filename,func,args,placement in specs:
        p=fig_dir/filename; func(*args,p,outputs); figure_registry.append({"figure_id":fid,"figure_role":role,"path":p.relative_to(ROOT).as_posix(),"reporting_role":placement,"analysis_status":"post_outcome_descriptive_explanatory_not_predictive"})
    figreg=pd.DataFrame(figure_registry); _write_csv(figreg,report_dir/"phase6a_v01_figure_registry.csv",outputs)

    source_audit={**audit,"raw_review_sha256":raw_sha,"expected_raw_review_sha256":pcfg["raw_review_sha256"],"canonical_film_rows":expected,"primary_min_nonempty_reviews":primary_min,"primary_language_analysis_rows":len(primary),"top_critic_min_nonempty_reviews":top_min,"top_critic_language_analysis_rows":len(top),"raw_review_text_exported_to_reports":False,"movie_synopsis_used":False,"critics_consensus_used":False,"review_state_used_as_language_feature":False,"original_score_used_as_language_feature":False,"score_sentiment_used_as_language_feature":False}
    _write_json(source_audit,report_dir/"phase6a_v01_source_audit.json",outputs)
    protocol={"version":PHASE6A_V01_VERSION,"analysis_status":ANALYSIS_STATUS,"research_question":"If pre-release structural metadata does not adequately explain disagreement, what does post-release critical discourse reveal about the nature of that disagreement?","statistical_unit":"film","critic_review_text_source":"reviewText_only","estimator_model_fits_performed":0,"model_v1_or_v2_modified":False,"review_language_may_influence_frozen_model_selection":False,"causal_claim_allowed":False,"pre_release_prediction_claim_allowed":False,"primary_gap_definition":"existing_phase1c_plus_or_minus_10_directional_outcome","principal_min_nonempty_reviews":primary_min,"top_critic_min_nonempty_reviews":top_min,"numeric_test":"Kruskal-Wallis with BH-FDR; Mann-Whitney follow-ups with Holm correction","continuous_gap_association":"Spearman with BH-FDR","legacy_theme_status":"prespecified_in_earlier_exploratory_notebook_but_not_independent_preregistration","ngram_discovery_period":f"1970-{pcfg['ngram']['discovery_end_year']}","ngram_replication_period":f"{pcfg['ngram']['replication_start_year']}-2023","ngram_replication_status":"held_out_temporal_replication_for_post_outcome_text_associations_not_new_model_test","tfidf_status":"exploratory_descriptive_only","close_reading_status":"candidate_selection_only_no_raw_review_quotes_exported"}
    _write_json(protocol,report_dir/"phase6a_v01_analysis_protocol.json",outputs)
    compliance={"phase5_model_development_reopened":False,"estimator_model_fits_performed":0,"model_v1_modified":False,"model_v2_modified":False,"post_outcome_review_language_used_as_predictor":False,"review_text_claimed_pre_release":False,"raw_review_text_exported":False,"movie_description_or_synopsis_mixed_into_review_corpus":False,"global_ngram_vocabulary_learned_from_replication_period":False,"ngram_terms_selected_and_tested_on_same_full_period":False,"causal_language_allowed":False,"2019_2023_claimed_as_new_independent_v2_test":False}
    _write_json(compliance,report_dir/"phase6a_v01_design_compliance.json",outputs)
    summary={"version":PHASE6A_V01_VERSION,"analysis_status":ANALYSIS_STATUS,"canonical_film_rows":expected,"films_with_nonempty_review_text":source_audit["films_with_nonempty_review_text"],"primary_language_analysis_rows":len(primary),"top_critic_language_analysis_rows":len(top),"estimator_model_fits_performed":0,"model_v2_specs_changed":False,"ngram_vocabulary_terms":ngram_audit["vocabulary_terms"],"ngram_discovery_gate_terms":ngram_audit["discovery_gate_terms"],"temporally_replicated_terms":ngram_audit["temporally_replicated_terms"],"all_critic_numeric_features_fdr05":int((all_omni["fdr_bh_q"]<=.05).sum()),"top_critic_numeric_features_fdr05":int((top_omni["fdr_bh_q"]<=.05).sum()),"close_reading_candidate_films":len(close),"main_text_figures":int(figreg["reporting_role"].eq("main_text").sum()),"appendix_figures":int(figreg["reporting_role"].eq("appendix").sum()),"next_stage":"Phase_6B_optional_structured_close_reading_or_final_thesis_integration"}
    _write_json(summary,report_dir/"phase6a_v01_summary.json",outputs)
    report=(
      "PASS — Phase 6A v0.1 post-outcome critic-review language analysis complete.\n"
      f"Canonical films retained as universe: {expected:,}\n"
      f"Films with nonempty archived critic-review text: {source_audit['films_with_nonempty_review_text']:,}\n"
      f"Principal language-analysis films (>= {primary_min} reviews): {len(primary):,}\n"
      f"Top Critic sensitivity films (>= {top_min} Top Critic reviews): {len(top):,}\n"
      f"Discovery vocabulary terms: {ngram_audit['vocabulary_terms']:,}\n"
      f"Terms passing frozen discovery gate: {ngram_audit['discovery_gate_terms']:,}\n"
      f"Terms meeting held-out temporal replication rule: {ngram_audit['temporally_replicated_terms']:,}\n"
      "Estimator model fits performed: 0\n"
      "Review language used to alter Model V1/V2: NO\n"
      "Pre-release predictive claim from review text: NO\n"
      "Movie synopsis/description mixed into critic-review corpus: NO\n"
      "Raw review text exported to reports: NO\n"
      "2015-2023 term analysis status: HELD-OUT TEMPORAL REPLICATION OF POST-OUTCOME TEXT ASSOCIATIONS\n"
      "Phase 5 model-development status remains: CLOSED\n"
      "Next stage: optional Phase 6B structured close reading and final thesis integration.\n"
    )
    complete=report_dir/"phase6a_reports_complete.txt"; complete.write_text(report,encoding="utf-8",newline="\n"); outputs.append(complete)
    manifest=report_dir/"phase6a_v01_output_hashes.json"; write_output_hash_manifest(outputs,manifest,relative_to=ROOT)
    print(report,end="")

if __name__=="__main__": main()
