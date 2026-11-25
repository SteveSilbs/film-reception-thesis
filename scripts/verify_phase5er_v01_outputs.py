from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5er import SUPPORT_THRESHOLDS, SENSITIVITY_THRESHOLDS, PHASE5ER_EXPECTED_ROWS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5er"]["reception_atlas_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir / "phase5er_v01_output_hashes.json", relative_to=ROOT)
    summary = json.loads((report_dir / "phase5er_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5er_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase5er_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    rankings = pd.read_csv(report_dir / "phase5er_v01_all_entity_reception_rankings.csv", low_memory=False)
    source_audit = pd.read_csv(report_dir / "phase5er_v01_source_audit.csv", low_memory=False)
    support = pd.read_csv(report_dir / "phase5er_v01_support_audit.csv", low_memory=False)
    sensitivity = pd.read_csv(report_dir / "phase5er_v01_support_threshold_sensitivity.csv", low_memory=False)
    figures = pd.read_csv(report_dir / "phase5er_v01_figure_registry.csv", low_memory=False)
    top15 = pd.read_csv(report_dir / "phase5er_v01_top15_rankings.csv", low_memory=False)

    if int(summary.get("corpus_rows", -1)) != PHASE5ER_EXPECTED_ROWS:
        raise ValueError("Phase 5E-R summary does not preserve the canonical corpus")
    if not bool(summary.get("reception_atlas_executed_after_model_v2_freeze")) or bool(summary.get("reception_atlas_influenced_model_v2_selection")):
        raise ValueError("Phase 5E-R summary violates the post-freeze Atlas boundary")
    if bool(summary.get("production_company_substituted_with_distributor")) or bool(summary.get("model_v2_specifications_changed")):
        raise ValueError("Phase 5E-R summary violates source/model lock guardrails")
    if protocol.get("principal_support_thresholds") != SUPPORT_THRESHOLDS:
        raise ValueError("Phase 5E-R support thresholds differ from the frozen protocol")
    if protocol.get("support_threshold_sensitivity") != {k: list(v) for k, v in SENSITIVITY_THRESHOLDS.items()}:
        raise ValueError("Phase 5E-R support sensitivity grid changed")
    if bool(protocol.get("production_company_substitution_with_distributor")) or bool(protocol.get("atlas_may_influence_model_v2_selection")):
        raise ValueError("Phase 5E-R protocol violates source/selection policy")

    expected_types = set(SUPPORT_THRESHOLDS)
    if set(rankings["entity_type"].astype(str)) != expected_types or set(source_audit["entity_type"].astype(str)) != expected_types or set(support["entity_type"].astype(str)) != expected_types:
        raise ValueError("Phase 5E-R entity-type coverage is incomplete")
    if not rankings["principal_support_eligible"].astype(bool).all():
        raise ValueError("Phase 5E-R rankings contain support-ineligible entities")
    expected_thresholds = rankings["entity_type"].map(SUPPORT_THRESHOLDS).astype(int)
    if not pd.to_numeric(rankings["principal_support_threshold"], errors="raise").astype(int).equals(expected_thresholds.reset_index(drop=True)):
        raise ValueError("Phase 5E-R rankings do not preserve principal support thresholds")
    for entity_type in expected_types:
        work = rankings.loc[rankings["entity_type"].eq(entity_type)]
        for col in ["divisiveness_rank", "highest_joint_rank", "lowest_joint_rank"]:
            if int(pd.to_numeric(work[col], errors="raise").min()) != 1:
                raise ValueError(f"Phase 5E-R {entity_type} {col} lacks rank 1")
    prob_cols = ["bootstrap_top10_divisiveness_probability", "bootstrap_top10_high_probability", "bootstrap_bottom10_probability"]
    if not rankings[prob_cols].apply(pd.to_numeric, errors="raise").apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Phase 5E-R bootstrap rank probabilities are outside [0,1]")
    expected_roles = {"top_divisiveness_dumbbell", "highest_joint_reception_dumbbell", "lowest_joint_reception_dumbbell", "critic_audience_reception_plane"}
    if len(figures) != 20 or figures["may_influence_model_selection"].astype(bool).any():
        raise ValueError("Phase 5E-R must register exactly twenty post-freeze Atlas figures")
    if set(figures["figure_role"].astype(str)) != expected_roles:
        raise ValueError("Phase 5E-R figure registry does not cover all four frozen Atlas figure roles")
    if not figures.groupby("entity_type")["figure_role"].nunique().eq(4).all():
        raise ValueError("Phase 5E-R each entity type must receive four Atlas figures")
    if not figures["post_freeze_target_derived"].astype(bool).all():
        raise ValueError("Phase 5E-R figures must be explicitly target-derived/post-freeze")
    if source_audit.loc[source_audit["entity_type"].eq("production_company"), "distributor_substitution"].astype(bool).any():
        raise ValueError("Phase 5E-R source audit substituted distributor for production company")
    if len(top15) == 0 or set(top15["ranking_family"].astype(str)) != {"divisiveness", "highest_joint_reception", "lowest_joint_reception"}:
        raise ValueError("Phase 5E-R top-15 ranking summary is incomplete")
    raw_links = int(summary.get("person_link_rows_raw", -1))
    unique_links = int(summary.get("person_link_rows_after_film_person_role_deduplication", -1))
    removed_links = int(summary.get("person_link_duplicate_rows_removed", -1))
    if raw_links < unique_links or raw_links - unique_links != removed_links or removed_links < 0:
        raise ValueError("Phase 5E-R person-link deduplication audit is internally inconsistent")
    if int(protocol.get("person_link_duplicate_rows_removed", -1)) != removed_links:
        raise ValueError("Phase 5E-R protocol/summary person-link deduplication audit differs")
    for key in ["minimum_support_thresholds_frozen_before_rankings_viewed", "raw_and_reliability_adjusted_statistics_reported", "bootstrap_rank_stability_reported", "era_adjusted_descriptive_statistics_reported", "person_link_duplicates_canonicalized_before_entity_bridge", "person_link_deduplication_matches_phase1b"]:
        if not bool(compliance.get(key)):
            raise ValueError(f"Phase 5E-R compliance missing required safeguard: {key}")
    if bool(compliance.get("production_company_substituted_with_distributor")) or bool(compliance.get("causal_claim_allowed")) or bool(compliance.get("model_v2_specifications_modified")):
        raise ValueError("Phase 5E-R compliance violates source, causality, or V2 lock policy")
    print("PASS — all Phase 5E-R v0.1 Reception & Divisiveness Atlas hashes, rankings, uncertainty, and post-freeze guardrails verified.")


if __name__ == "__main__":
    main()
