from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase6ar import ANALYSIS_STATUS, CONDITIONING_TIERS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase6a"]["robustness_extension_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir / "phase6ar_v01_output_hashes.json", relative_to=ROOT)

    summary = json.loads((report_dir / "phase6ar_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase6ar_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase6ar_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((report_dir / "phase6ar_v01_cleaning_source_audit.json").read_text(encoding="utf-8"))
    discovery = pd.read_csv(report_dir / "phase6ar_v01_cleaned_ngram_discovery_terms.csv", low_memory=False)
    replication = pd.read_csv(report_dir / "phase6ar_v01_cleaned_ngram_temporal_replication.csv", low_memory=False)
    comparison = pd.read_csv(report_dir / "phase6ar_v01_original_vs_cleaned_term_persistence.csv", low_memory=False)
    coverage = pd.read_csv(report_dir / "phase6ar_v01_conditioning_coverage.csv", low_memory=False)
    conditioned = pd.read_csv(report_dir / "phase6ar_v01_conditioned_language_feature_contrasts.csv", low_memory=False)
    figures = pd.read_csv(report_dir / "phase6ar_v01_figure_registry.csv", low_memory=False)

    if summary.get("analysis_status") != ANALYSIS_STATUS:
        raise ValueError("Phase 6A-R summary has unexpected analysis status")
    if int(summary.get("canonical_film_rows", -1)) != 13180:
        raise ValueError("Phase 6A-R must preserve the 13,180-film canonical universe")
    if int(summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 6A-R must perform zero estimator fits")
    if bool(summary.get("phase6a_v01_results_replaced")):
        raise ValueError("Phase 6A-R cannot replace frozen Phase 6A v0.1 results")

    forbidden = [
        "phase5_model_development_reopened", "model_v1_modified", "model_v2_modified",
        "phase6a_v01_outputs_modified_or_replaced", "review_language_used_as_pre_release_predictor",
        "outcome_dependent_text_cleaning_or_term_blacklist_used", "causal_interpretation_allowed",
        "2019_2023_claimed_as_new_independent_v2_test",
    ]
    for key in forbidden:
        if bool(compliance.get(key)):
            raise ValueError(f"Phase 6A-R compliance violates guardrail: {key}")
    if int(compliance.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 6A-R compliance must record zero estimator fits")
    if bool(protocol.get("causal_claim_allowed")) or bool(protocol.get("pre_release_prediction_claim_allowed")):
        raise ValueError("Phase 6A-R protocol overstates conditioned robustness analysis")
    if bool(protocol.get("phase6a_v01_results_replaced")):
        raise ValueError("Phase 6A-R protocol cannot replace Phase 6A v0.1")

    if discovery["term"].duplicated().any() or (len(replication) and replication["term"].duplicated().any()):
        raise ValueError("Phase 6A-R cleaned n-gram outputs contain duplicate terms")
    if discovery["term"].astype(str).str.fullmatch(r"\d+").any():
        raise ValueError("Phase 6A-R mechanical cleaning failed to remove standalone numeric terms")
    sentinels = {str(x).casefold() for x in pcfg["cleaned_ngram"]["artifact_sentinel_terms"]}
    replicated_terms = set(replication.loc[replication.get("temporally_replicated", False).astype(bool), "term"].astype(str).str.casefold()) if len(replication) else set()
    if sentinels & replicated_terms:
        raise ValueError(f"Phase 6A-R cleaned replicated terms retain artifact sentinels: {sorted(sentinels & replicated_terms)}")
    if int(audit.get("standalone_numeric_terms_in_cleaned_discovery_vocabulary", -1)) != 0:
        raise ValueError("Phase 6A-R cleaning audit reports standalone numeric terms")
    if bool(audit.get("outcome_dependent_term_blacklist_used")):
        raise ValueError("Phase 6A-R cleaning must be outcome-blind")

    widths = set(map(int, pcfg["conditioning"]["critic_score_bin_widths"]))
    if set(coverage["critic_score_bin_width"].astype(int)) != widths:
        raise ValueError("Phase 6A-R conditioning coverage does not include all frozen critic-score bin widths")
    if set(coverage["conditioning_tier"].astype(str)) != set(CONDITIONING_TIERS):
        raise ValueError("Phase 6A-R conditioning tiers differ from the frozen design")
    if set(conditioned["conditioning_tier"].astype(str)) != set(CONDITIONING_TIERS):
        raise ValueError("Phase 6A-R conditioned feature table is missing a conditioning tier")
    required = {
        "audience_higher_minus_critic_higher_conditioned_difference", "bootstrap_ci_low", "bootstrap_ci_high",
        "same_direction_as_unconditioned", "absolute_attenuation_ratio", "ci_excludes_zero",
    }
    if not required.issubset(conditioned.columns):
        raise ValueError("Phase 6A-R conditioned feature table is incomplete")
    if not (conditioned["bootstrap_replicates"].astype(int) == int(pcfg["conditioning"]["bootstrap_replicates"])).all():
        raise ValueError("Phase 6A-R conditioned bootstrap replicate count differs from the frozen plan")
    primary_width = int(pcfg["conditioning"]["primary_critic_score_bin_width"])
    primary_cov = coverage.loc[(coverage["critic_score_bin_width"].astype(int)==primary_width)&coverage["conditioning_tier"].eq("plus_primary_genre")]
    if len(primary_cov) != 1 or int(primary_cov.iloc[0]["matched_strata"]) <= 0:
        raise ValueError("Phase 6A-R primary conditioned analysis has no matched strata")
    if int(primary_cov.iloc[0]["critic_higher_films_in_matched_strata"]) <= 0 or int(primary_cov.iloc[0]["audience_higher_films_in_matched_strata"]) <= 0:
        raise ValueError("Phase 6A-R primary conditioning lacks one reception group")

    if len(comparison) == 0 or not {"original_temporally_replicated","cleaned_temporally_replicated","replication_status"}.issubset(comparison.columns):
        raise ValueError("Phase 6A-R original-vs-cleaned term persistence audit is incomplete")
    if len(figures) != 2 or set(figures["figure_id"].astype(str)) != {"P6AR_F01", "P6AR_F02"}:
        raise ValueError("Phase 6A-R figure registry differs from the frozen plan")

    print("PASS — all Phase 6A-R v0.1 cleaning-sensitivity, conditioned-discourse, hash, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
