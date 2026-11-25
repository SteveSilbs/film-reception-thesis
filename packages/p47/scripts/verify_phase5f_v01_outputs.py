from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5f import ENTITY_TYPES, RANKING_FAMILIES, TOP_N
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5f"]["tier1_entity_reception_synthesis_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir / "phase5f_v01_output_hashes.json", relative_to=ROOT)

    map_data = pd.read_csv(report_dir / "phase5f_v01_entity_reception_map_data.csv", low_memory=False)
    top10 = pd.read_csv(report_dir / "phase5f_v01_top10_rankings.csv", low_memory=False)
    champions = pd.read_csv(report_dir / "phase5f_v01_rank1_champions.csv", low_memory=False)
    figures = pd.read_csv(report_dir / "phase5f_v01_figure_registry.csv", low_memory=False)
    summary = json.loads((report_dir / "phase5f_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5f_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase5f_v01_analysis_protocol.json").read_text(encoding="utf-8"))

    if set(map_data["entity_type"].astype(str)) != set(ENTITY_TYPES):
        raise ValueError("Phase 5F map-data entity types are incomplete")
    calc_gap = pd.to_numeric(map_data["mean_audience_score"]) - pd.to_numeric(map_data["mean_critic_score"])
    if not (calc_gap.round(10) == pd.to_numeric(map_data["audience_minus_critic_mean"]).round(10)).all():
        raise ValueError("Phase 5F map-data score differences are inconsistent")
    expected_pairs = {(e, f) for e in ENTITY_TYPES for f in RANKING_FAMILIES}
    observed_pairs = set(zip(top10["entity_type"].astype(str), top10["ranking_family"].astype(str)))
    if observed_pairs != expected_pairs:
        raise ValueError("Phase 5F top-10 ranking family/entity coverage is incomplete")
    if not pd.to_numeric(top10["rank"], errors="raise").between(1, TOP_N).all():
        raise ValueError("Phase 5F top-10 table contains ranks outside 1..10")
    champion_pairs = set(zip(champions["entity_type"].astype(str), champions["ranking_family"].astype(str)))
    if champion_pairs != expected_pairs or not pd.to_numeric(champions["rank"], errors="raise").eq(1).all():
        raise ValueError("Phase 5F rank-1 champion coverage is incomplete")
    if len(figures) != len(ENTITY_TYPES) or set(figures["entity_type"].astype(str)) != set(ENTITY_TYPES):
        raise ValueError("Phase 5F must register exactly one reception map per entity type")
    if figures["may_influence_model_selection"].astype(bool).any() or not figures["post_freeze_target_derived"].astype(bool).all():
        raise ValueError("Phase 5F figure registry violates post-freeze descriptive boundary")
    if int(summary.get("estimator_model_fits_performed", -1)) != 0 or bool(summary.get("model_v2_modified")):
        raise ValueError("Phase 5F summary violates no-model-reopening boundary")
    for key in ["phase5er_output_hashes_verified", "phase5er_rankings_reused_without_reranking", "raw_entity_average_scores_used_for_xy_maps", "reliability_adjusted_phase5er_ranks_used_for_top10_tables"]:
        if not bool(compliance.get(key)):
            raise ValueError(f"Phase 5F compliance missing safeguard: {key}")
    if bool(compliance.get("phase5_model_development_reopened")) or bool(compliance.get("causal_claim_allowed")):
        raise ValueError("Phase 5F compliance violates model lock or descriptive-only boundary")
    if int(protocol.get("new_estimator_fits", -1)) != 0 or int(protocol.get("new_bootstrap_replicates", -1)) != 0:
        raise ValueError("Phase 5F protocol unexpectedly performs new fitting/bootstrap work")
    print("PASS — all Phase 5F v0.1 Tier 1 map, ranking-reuse, hash, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
