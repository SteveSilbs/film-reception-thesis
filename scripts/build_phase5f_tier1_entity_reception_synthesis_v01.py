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

from dmc_thesis.phase5f import (
    ENTITY_TYPES, PHASE5F_V01_VERSION, TOP_N,
    entity_type_summary_v01, rank1_champions_v01, reception_map_data_v01,
    top10_rankings_v01, validate_phase5f_input_v01,
)
from dmc_thesis.reproducibility import (
    verify_output_hash_manifest, write_csv_deterministic, write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_reception_plane(entity_type: str, map_data: pd.DataFrame, path: Path) -> None:
    work = map_data.loc[map_data["entity_type"].eq(entity_type)].copy()
    fig, ax = plt.subplots(figsize=(8.25, 7.25))
    sizes = 16 + 7 * np.sqrt(pd.to_numeric(work["film_count"], errors="raise").to_numpy(dtype=float))
    ax.scatter(work["mean_critic_score"], work["mean_audience_score"], s=sizes, alpha=0.35)
    ax.plot([0, 100], [0, 100], linestyle="--", linewidth=1, alpha=0.6)
    for row in work.loc[work["headline_label"].astype(bool)].itertuples(index=False):
        ax.annotate(str(row.entity_name), (float(row.mean_critic_score), float(row.mean_audience_score)), fontsize=7.5,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Mean Rotten Tomatoes critic score")
    ax.set_ylabel("Mean Rotten Tomatoes audience score")
    ax.set_title(f"Tier 1 critic–audience reception map — {entity_type.replace('_', ' ')}")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5f"]["tier1_entity_reception_synthesis_v01"]

    manifest_path = ROOT / pcfg["phase5er_output_hash_manifest"]
    verify_output_hash_manifest(manifest_path, relative_to=ROOT)
    rankings_path = ROOT / pcfg["input_phase5er_rankings"]
    summary_path = ROOT / pcfg["input_phase5er_summary"]
    compliance_path = ROOT / pcfg["input_phase5er_compliance"]
    for p in [rankings_path, summary_path, compliance_path]:
        if not p.is_file():
            raise FileNotFoundError(p)

    p5er_summary = _load_json(summary_path)
    p5er_compliance = _load_json(compliance_path)
    if not bool(p5er_summary.get("reception_atlas_executed_after_model_v2_freeze", False)):
        raise ValueError("Phase 5F requires the completed post-freeze Phase 5E-R Atlas")
    if bool(p5er_summary.get("reception_atlas_influenced_model_v2_selection", True)):
        raise ValueError("Phase 5F requires a Phase 5E-R Atlas that did not influence Model V2 selection")
    if bool(p5er_compliance.get("causal_claim_allowed", True)):
        raise ValueError("Phase 5F is descriptive and cannot inherit causal interpretation")
    if bool(p5er_compliance.get("model_v2_specifications_modified", True)):
        raise ValueError("Phase 5F cannot proceed if Phase 5E-R modified frozen Model V2 specifications")

    rankings = pd.read_csv(rankings_path, low_memory=False)
    audit = validate_phase5f_input_v01(rankings)
    map_data = reception_map_data_v01(rankings)
    top10 = top10_rankings_v01(rankings, top_n=int(pcfg.get("top_n", TOP_N)))
    champions = rank1_champions_v01(top10)
    entity_summary = entity_type_summary_v01(rankings)

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    figures_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for df, path in [
        (map_data, report_dir / "phase5f_v01_entity_reception_map_data.csv"),
        (top10, report_dir / "phase5f_v01_top10_rankings.csv"),
        (champions, report_dir / "phase5f_v01_rank1_champions.csv"),
        (entity_summary, report_dir / "phase5f_v01_entity_type_summary.csv"),
    ]:
        write_csv_deterministic(df, path); outputs.append(path)

    fig_rows = []
    for i, et in enumerate(ENTITY_TYPES, start=1):
        path = figures_dir / f"phase5f_v01_{et}_critic_audience_map.png"
        _save_reception_plane(et, map_data, path); outputs.append(path)
        fig_rows.append({
            "figure_id": f"P5F_F{i:02d}", "entity_type": et,
            "figure_role": "tier1_critic_audience_reception_map",
            "path": path.relative_to(ROOT).as_posix(),
            "x_metric": "raw_mean_critic_score", "y_metric": "raw_mean_audience_score",
            "point_size_metric": "film_count", "diagonal": "audience_equals_critic",
            "labels": "union_of_phase5er_top5_divisive_highest_joint_lowest_joint",
            "post_freeze_target_derived": True, "may_influence_model_selection": False,
        })
    fig_registry = pd.DataFrame(fig_rows)
    fig_registry_path = report_dir / "phase5f_v01_figure_registry.csv"
    write_csv_deterministic(fig_registry, fig_registry_path); outputs.append(fig_registry_path)

    protocol = {
        "version": PHASE5F_V01_VERSION,
        "analysis_status": "post_model_v2_freeze_descriptive_synthesis_of_frozen_phase5er_rankings",
        "input_scope": "phase5er_principal_support_eligible_entity_rankings_only",
        "entity_types": list(ENTITY_TYPES),
        "top_n": int(pcfg.get("top_n", TOP_N)),
        "map_x": "mean_critic_score_raw_entity_average",
        "map_y": "mean_audience_score_raw_entity_average",
        "map_point_size": "film_count",
        "map_reference_line": "audience_score_equals_critic_score",
        "divisiveness_ranking_reused_without_recalculation": "phase5er_divisiveness_rank",
        "highest_joint_ranking_reused_without_recalculation": "phase5er_highest_joint_rank",
        "lowest_joint_ranking_reused_without_recalculation": "phase5er_lowest_joint_rank",
        "new_estimator_fits": 0,
        "new_bootstrap_replicates": 0,
        "causal_claim_allowed": False,
    }
    compliance = {
        "phase5er_output_hashes_verified": True,
        "phase5er_rankings_reused_without_reranking": True,
        "raw_entity_average_scores_used_for_xy_maps": True,
        "reliability_adjusted_phase5er_ranks_used_for_top10_tables": True,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "phase6_work_modified": False,
        "causal_claim_allowed": False,
    }
    summary = {
        "version": PHASE5F_V01_VERSION,
        "entity_rows": audit.entity_rows,
        "entity_types": audit.entity_types,
        "top10_rows": int(len(top10)),
        "rank1_champion_rows": int(len(champions)),
        "figures": int(len(fig_registry)),
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "next_stage": "Tier_2_temporal_score_and_genre_composition_signal_hunting_if_requested",
    }
    for payload, name in [
        (protocol, "phase5f_v01_analysis_protocol.json"),
        (compliance, "phase5f_v01_design_compliance.json"),
        (summary, "phase5f_v01_summary.json"),
    ]:
        path = report_dir / name; write_json_deterministic(payload, path); outputs.append(path)

    complete = report_dir / "phase5f_reports_complete.txt"
    lines = [
        "PASS — Phase 5F v0.1 Tier 1 entity reception synthesis complete.",
        f"Frozen Phase 5E-R eligible entity rows reused: {audit.entity_rows:,}",
        f"Entity types mapped: {audit.entity_types}",
        f"Top-10 ranking rows: {len(top10)} (5 entity types × 3 ranking families × 10 entities; Phase 5E-R rank ties are deterministically ordered by entity name/id)",
        f"Rank-1 champion rows: {len(champions)}",
        f"Critic-vs-audience reception maps: {len(fig_registry)}",
        "Phase 5E-R ranking formulas recalculated: NO",
        "Estimator model fits performed: 0",
        "Model V1/V2 modified: NO",
        "Phase 5 model development reopened: NO",
        "Causal interpretation allowed: NO",
    ]
    complete.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n"); outputs.append(complete)

    manifest_out = report_dir / "phase5f_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_out, relative_to=ROOT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
