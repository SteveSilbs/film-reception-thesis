from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6a import aggregate_review_text_for_films_v01, numeric_feature_columns_v01
from dmc_thesis.phase6ar import (
    ANALYSIS_STATUS,
    PHASE6AR_V01_VERSION,
    cleaned_ngram_sensitivity_v01,
    compare_original_and_cleaned_terms_v01,
    conditioned_direction_persistence_v01,
    conditioned_feature_contrasts_v01,
    unconditioned_pairwise_mean_differences_v01,
    validate_phase6ar_handoff_v01,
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


def _savefig(path: Path, outputs: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(path, dpi=180, bbox_inches="tight"); plt.close(); outputs.append(path)


def _plot_cleaned_term_persistence(comparison: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    counts = comparison["replication_status"].value_counts().reindex(
        ["replicated_both", "cleaned_only", "original_only", "not_replicated"], fill_value=0
    )
    plt.figure(figsize=(8, 5)); plt.bar(counts.index, counts.values)
    plt.ylabel("Terms"); plt.xticks(rotation=20); plt.title("Original versus mechanically cleaned temporal term replication")
    _savefig(path, outputs)


def _plot_conditioned_themes(conditioned: pd.DataFrame, path: Path, outputs: list[Path], *, width: int, tier: str) -> None:
    d = conditioned.loc[
        (conditioned["critic_score_bin_width"].astype(int) == width)
        & conditioned["conditioning_tier"].eq(tier)
        & conditioned["feature"].str.contains("theme_")
        & conditioned["feature"].str.endswith("_rate_per_1000_words")
    ].copy()
    d["label"] = d["feature"].str.replace("all_theme_", "", regex=False).str.replace("_rate_per_1000_words", "", regex=False).str.replace("_", " ")
    d = d.sort_values("audience_higher_minus_critic_higher_conditioned_difference")
    plt.figure(figsize=(10, 7))
    y = np.arange(len(d))
    x = d["audience_higher_minus_critic_higher_conditioned_difference"].to_numpy(float)
    lo = d["bootstrap_ci_low"].to_numpy(float); hi = d["bootstrap_ci_high"].to_numpy(float)
    plt.errorbar(x, y, xerr=np.vstack([x-lo, hi-x]), fmt="o", capsize=3)
    plt.axvline(0, linewidth=1)
    plt.yticks(y, d["label"]); plt.xlabel("Audience-higher minus critic-higher mentions per 1,000 words")
    plt.title("Critic-score and film-composition conditioned theme contrasts")
    _savefig(path, outputs)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6a"]["robustness_extension_v01"]

    phase6a_manifest = _load_json(ROOT / pcfg["phase6a_output_hash_manifest"])
    phase1a_manifest = _load_json(ROOT / pcfg["phase1a_output_hash_manifest"])
    summary_path = ROOT / pcfg["input_phase6a_summary"]
    compliance_path = ROOT / pcfg["input_phase6a_compliance"]
    features_path = ROOT / pcfg["input_phase6a_film_features"]
    original_discovery_path = ROOT / pcfg["input_phase6a_ngram_discovery"]
    original_replication_path = ROOT / pcfg["input_phase6a_ngram_replication"]
    metadata_path = ROOT / pcfg["input_metadata_backbone"]
    for p in [summary_path, compliance_path, features_path, original_discovery_path, original_replication_path]:
        _assert_manifest_record(p, phase6a_manifest)
    _assert_manifest_record(metadata_path, phase1a_manifest)

    phase6a_summary = _load_json(summary_path); phase6a_compliance = _load_json(compliance_path)
    validate_phase6ar_handoff_v01(phase6a_summary, phase6a_compliance)
    features = pd.read_csv(features_path, low_memory=False)
    metadata = pd.read_parquet(metadata_path)
    expected = int(pcfg["expected_film_rows"])
    if len(features) != expected or features["film_id"].nunique() != expected or len(metadata) != expected or metadata["film_id"].nunique() != expected:
        raise ValueError("Phase 6A-R requires the frozen 13,180-film one-row-per-film handoff")

    raw_reviews = ROOT / pcfg["raw_review_csv"]
    raw_sha = assert_sha256(raw_reviews, pcfg["raw_review_sha256"])
    docs, review_audit = aggregate_review_text_for_films_v01(
        raw_reviews, film_ids=features["film_id"], chunksize=int(pcfg["review_csv_chunksize"])
    )
    docs_for_terms = features[["film_id", "title", "release_year", "gap_direction_class", "nonempty_review_text_count"]].merge(
        docs[["film_id", "all_review_text"]], on="film_id", how="left", validate="one_to_one"
    )
    docs_for_terms["all_review_text"] = docs_for_terms["all_review_text"].fillna("")
    docs_for_terms = docs_for_terms.loc[
        pd.to_numeric(docs_for_terms["nonempty_review_text_count"], errors="coerce") >= int(pcfg["principal_min_nonempty_reviews"])
    ].copy()

    ng = pcfg["cleaned_ngram"]
    clean_discovery, clean_replication, clean_tfidf, clean_audit = cleaned_ngram_sensitivity_v01(
        docs_for_terms,
        discovery_end_year=int(ng["discovery_end_year"]),
        replication_start_year=int(ng["replication_start_year"]),
        min_df=int(ng["min_df"]), max_df=float(ng["max_df"]), max_features=int(ng["max_features"]),
        discovery_q=float(ng["discovery_fdr_q"]), replication_q=float(ng["replication_fdr_q"]),
        min_prevalence_diff=float(ng["minimum_prevalence_difference"]), tfidf_top_n=int(ng["tfidf_top_terms_per_group"]),
    )
    original_discovery = pd.read_csv(original_discovery_path, low_memory=False)
    original_replication = pd.read_csv(original_replication_path, low_memory=False)
    term_comparison = compare_original_and_cleaned_terms_v01(
        original_discovery, original_replication, clean_discovery, clean_replication
    )

    all_features = numeric_feature_columns_v01("all_")
    conditioned_features = [f for f in all_features if f not in {"all_review_word_count", "all_unique_word_count", "all_sentence_count"}]
    unconditioned = unconditioned_pairwise_mean_differences_v01(
        features, conditioned_features, min_reviews=int(pcfg["principal_min_nonempty_reviews"])
    )
    conditioned_runs=[]; coverage_runs=[]
    for width in map(int, pcfg["conditioning"]["critic_score_bin_widths"]):
        con, cov = conditioned_feature_contrasts_v01(
            features, metadata, conditioned_features,
            critic_score_bin_width=width,
            min_reviews=int(pcfg["principal_min_nonempty_reviews"]),
            bootstrap_replicates=int(pcfg["conditioning"]["bootstrap_replicates"]),
            random_seed=int(pcfg["conditioning"]["random_seed"]) + width,
        )
        conditioned_runs.append(con); coverage_runs.append(cov)
    conditioned = pd.concat(conditioned_runs, ignore_index=True) if conditioned_runs else pd.DataFrame()
    coverage = pd.concat(coverage_runs, ignore_index=True) if coverage_runs else pd.DataFrame()
    persistence = conditioned_direction_persistence_v01(conditioned, unconditioned)

    report_dir = ROOT / pcfg["outputs"]["report_dir"]; fig_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    tables = {
        "phase6ar_v01_cleaned_ngram_discovery_terms.csv": clean_discovery,
        "phase6ar_v01_cleaned_ngram_temporal_replication.csv": clean_replication,
        "phase6ar_v01_cleaned_tfidf_distinctive_terms_discovery.csv": clean_tfidf,
        "phase6ar_v01_original_vs_cleaned_term_persistence.csv": term_comparison,
        "phase6ar_v01_conditioning_coverage.csv": coverage,
        "phase6ar_v01_conditioned_language_feature_contrasts.csv": persistence,
        "phase6ar_v01_unconditioned_pairwise_mean_differences.csv": unconditioned,
    }
    for name, df in tables.items(): _write_csv(df, report_dir / name, outputs)

    f1 = fig_dir / "phase6ar_fig01_cleaned_term_replication_persistence.png"
    _plot_cleaned_term_persistence(term_comparison, f1, outputs)
    f2 = fig_dir / "phase6ar_fig02_conditioned_theme_contrasts.png"
    _plot_conditioned_themes(persistence, f2, outputs, width=int(pcfg["conditioning"]["primary_critic_score_bin_width"]), tier="plus_primary_genre")
    figreg = pd.DataFrame([
        {"figure_id":"P6AR_F01","figure_role":"cleaned_term_replication_persistence","path":f1.relative_to(ROOT).as_posix(),"reporting_role":"appendix","analysis_status":ANALYSIS_STATUS},
        {"figure_id":"P6AR_F02","figure_role":"conditioned_theme_contrasts","path":f2.relative_to(ROOT).as_posix(),"reporting_role":"main_text_candidate","analysis_status":ANALYSIS_STATUS},
    ])
    _write_csv(figreg, report_dir / "phase6ar_v01_figure_registry.csv", outputs)

    artifact_terms = {str(x).casefold() for x in pcfg["cleaned_ngram"]["artifact_sentinel_terms"]}
    cleaned_replicated = set(clean_replication.loc[clean_replication.get("temporally_replicated", False).astype(bool), "term"].astype(str).str.casefold()) if len(clean_replication) else set()
    standalone_numeric_cleaned = int(clean_discovery["term"].astype(str).str.fullmatch(r"\d+").sum()) if len(clean_discovery) else 0
    audit = {
        **review_audit,
        **clean_audit,
        "raw_review_sha256": raw_sha,
        "expected_raw_review_sha256": pcfg["raw_review_sha256"],
        "artifact_sentinel_terms": sorted(artifact_terms),
        "artifact_sentinel_terms_remaining_among_cleaned_replicated_terms": sorted(artifact_terms & cleaned_replicated),
        "standalone_numeric_terms_in_cleaned_discovery_vocabulary": standalone_numeric_cleaned,
        "outcome_dependent_term_blacklist_used": False,
    }
    _write_json(audit, report_dir / "phase6ar_v01_cleaning_source_audit.json", outputs)

    protocol = {
        "version": PHASE6AR_V01_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "purpose": "Robustness extension for Phase 6A review-language findings; frozen Phase 6A v0.1 remains unchanged.",
        "estimator_model_fits_performed": 0,
        "model_v1_or_v2_modified": False,
        "phase6a_v01_results_replaced": False,
        "cleaning_rules_outcome_blind": True,
        "cleaning_sensitivity_status": "mechanical_html_archive_boilerplate_and_numeric_token_sensitivity",
        "conditioning_status": "coarsened_exact_matching_style_descriptive_conditioning_not_causal",
        "conditioning_pair": "audience_higher_vs_critic_higher",
        "critic_score_bin_widths": list(map(int, pcfg["conditioning"]["critic_score_bin_widths"])),
        "primary_critic_score_bin_width": int(pcfg["conditioning"]["primary_critic_score_bin_width"]),
        "conditioning_tiers": [
            "critic_score+release_era+review_support",
            "+primary_genre",
            "+MPA_rating+TMDb_US_theatrical_release_pattern",
        ],
        "matched_stratum_weight": "minimum_of_critic_higher_and_audience_higher_film_counts",
        "bootstrap_unit": "film_within_matched_stratum_and_reception_group",
        "bootstrap_replicates": int(pcfg["conditioning"]["bootstrap_replicates"]),
        "causal_claim_allowed": False,
        "pre_release_prediction_claim_allowed": False,
        "2015_2023_new_independent_model_test_claim_allowed": False,
    }
    _write_json(protocol, report_dir / "phase6ar_v01_analysis_protocol.json", outputs)
    compliance = {
        "phase5_model_development_reopened": False,
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase6a_v01_outputs_modified_or_replaced": False,
        "review_language_used_as_pre_release_predictor": False,
        "outcome_dependent_text_cleaning_or_term_blacklist_used": False,
        "causal_interpretation_allowed": False,
        "2019_2023_claimed_as_new_independent_v2_test": False,
    }
    _write_json(compliance, report_dir / "phase6ar_v01_design_compliance.json", outputs)

    primary_width = int(pcfg["conditioning"]["primary_critic_score_bin_width"])
    primary_cov = coverage.loc[(coverage["critic_score_bin_width"].astype(int)==primary_width)&coverage["conditioning_tier"].eq("plus_primary_genre")]
    primary_cond = persistence.loc[(persistence["critic_score_bin_width"].astype(int)==primary_width)&persistence["conditioning_tier"].eq("plus_primary_genre")]
    summary = {
        "version": PHASE6AR_V01_VERSION,
        "analysis_status": ANALYSIS_STATUS,
        "canonical_film_rows": expected,
        "estimator_model_fits_performed": 0,
        "phase6a_v01_results_replaced": False,
        "cleaned_vocabulary_terms": int(clean_audit.get("cleaned_vocabulary_terms", 0)),
        "cleaned_discovery_gate_terms": int(clean_audit.get("cleaned_discovery_gate_terms", 0)),
        "cleaned_temporally_replicated_terms": int(clean_audit.get("cleaned_temporally_replicated_terms", 0)),
        "original_temporally_replicated_terms": int(original_replication.get("temporally_replicated", pd.Series(dtype=bool)).astype(bool).sum()) if len(original_replication) else 0,
        "cleaned_replication_artifact_sentinel_terms_remaining": len(artifact_terms & cleaned_replicated),
        "primary_conditioning_matched_strata": int(primary_cov.iloc[0]["matched_strata"]) if len(primary_cov) else 0,
        "primary_conditioning_critic_higher_films": int(primary_cov.iloc[0]["critic_higher_films_in_matched_strata"]) if len(primary_cov) else 0,
        "primary_conditioning_audience_higher_films": int(primary_cov.iloc[0]["audience_higher_films_in_matched_strata"]) if len(primary_cov) else 0,
        "primary_conditioning_features_ci_excluding_zero": int(primary_cond["ci_excludes_zero"].astype(bool).sum()) if len(primary_cond) else 0,
        "next_stage": "Phase_6B_structured_close_reading_after_robustness_interpretation",
    }
    _write_json(summary, report_dir / "phase6ar_v01_summary.json", outputs)

    report = (
        "PASS — Phase 6A-R v0.1 review-language robustness extension complete.\n"
        f"Canonical film universe preserved: {expected:,}\n"
        f"Mechanically cleaned discovery vocabulary terms: {summary['cleaned_vocabulary_terms']:,}\n"
        f"Cleaned terms passing discovery gate: {summary['cleaned_discovery_gate_terms']:,}\n"
        f"Cleaned terms meeting temporal replication rule: {summary['cleaned_temporally_replicated_terms']:,}\n"
        f"Original Phase 6A temporally replicated terms retained as frozen reference: {summary['original_temporally_replicated_terms']:,}\n"
        f"Artifact sentinel terms remaining among cleaned replicated terms: {summary['cleaned_replication_artifact_sentinel_terms_remaining']}\n"
        f"Primary conditioned matched strata: {summary['primary_conditioning_matched_strata']:,}\n"
        f"Primary conditioned critic-higher films: {summary['primary_conditioning_critic_higher_films']:,}\n"
        f"Primary conditioned audience-higher films: {summary['primary_conditioning_audience_higher_films']:,}\n"
        f"Conditioned language features with bootstrap 95% CI excluding zero: {summary['primary_conditioning_features_ci_excluding_zero']:,}\n"
        "Estimator model fits performed: 0\n"
        "Frozen Phase 6A v0.1 results replaced: NO\n"
        "Model V1/V2 modified: NO\n"
        "Outcome-dependent text cleaning used: NO\n"
        "Conditioned contrasts interpreted causally: NO\n"
        "Next stage: Phase 6B structured close reading after robustness interpretation.\n"
    )
    complete = report_dir / "phase6ar_reports_complete.txt"; complete.write_text(report, encoding="utf-8", newline="\n"); outputs.append(complete)
    manifest = report_dir / "phase6ar_v01_output_hashes.json"; write_output_hash_manifest(outputs, manifest, relative_to=ROOT)
    print(report, end="")

if __name__ == "__main__":
    main()
