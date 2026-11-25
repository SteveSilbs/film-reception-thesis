from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5er import (
    PHASE5ER_BOOTSTRAP_REPLICATES,
    PHASE5ER_EXPECTED_ROWS,
    PHASE5ER_SHRINKAGE_PRIOR_STRENGTH,
    PHASE5ER_TOP_N,
    PHASE5ER_V01_VERSION,
    SUPPORT_THRESHOLDS,
    SENSITIVITY_THRESHOLDS,
    atlas_top_tables_v01,
    entity_film_bridge_v01,
    film_outcome_frame_v01,
    reception_rankings_v01,
    source_audit_table_v01,
    validate_phase5er_inputs_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_record(manifest: dict, relative_path: str) -> dict:
    matches = [r for r in manifest.get("files", []) if r.get("path") == relative_path]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one manifest record for {relative_path}; observed {len(matches)}")
    return matches[0]


def _assert_record(path: Path, record: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != record["sha256"] or path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"Frozen input integrity mismatch: {path.relative_to(ROOT).as_posix()}")


def _write_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    write_csv_deterministic(df, path); outputs.append(path)


def _write_json(payload: dict, path: Path, outputs: list[Path]) -> None:
    write_json_deterministic(payload, path); outputs.append(path)


def _save(fig, path: Path, outputs: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Software": "matplotlib"})
    plt.close(fig); outputs.append(path)


def _divisiveness_dumbbell(entity_type: str, rankings: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    work = rankings.loc[rankings["entity_type"].eq(entity_type)].sort_values(
        ["divisiveness_rank", "entity_name"], kind="stable"
    ).head(PHASE5ER_TOP_N).copy()
    work = work.iloc[::-1].reset_index(drop=True)
    fig_h = max(5.5, 0.38 * len(work) + 2.0)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    y = np.arange(len(work))
    for i, row in work.iterrows():
        ax.plot([row.mean_critic_score, row.mean_audience_score], [i, i], linewidth=2, alpha=0.65)
    ax.scatter(work["mean_critic_score"], y, label="Critics", zorder=3)
    ax.scatter(work["mean_audience_score"], y, label="Audiences", zorder=3)
    labels = [f"{n} (n={int(c)})" for n, c in zip(work["entity_name"], work["film_count"])]
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mean Rotten Tomatoes score")
    ax.set_title(f"Most divisive {entity_type.replace('_', ' ')}s — critic vs audience means")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.22)
    _save(fig, path, outputs)


def _joint_reception_dumbbell(
    entity_type: str,
    rankings: pd.DataFrame,
    path: Path,
    outputs: list[Path],
    *,
    ranking_family: str,
) -> None:
    if ranking_family == "highest":
        rank_col = "highest_joint_rank"
        title_prefix = "Highest joint reception"
    elif ranking_family == "lowest":
        rank_col = "lowest_joint_rank"
        title_prefix = "Lowest joint reception"
    else:
        raise ValueError(f"Unknown joint-reception ranking family: {ranking_family}")
    work = rankings.loc[rankings["entity_type"].eq(entity_type)].sort_values(
        [rank_col, "entity_name"], kind="stable"
    ).head(PHASE5ER_TOP_N).copy()
    work = work.iloc[::-1].reset_index(drop=True)
    fig_h = max(5.5, 0.38 * len(work) + 2.0)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    y = np.arange(len(work))
    for i, row in work.iterrows():
        ax.plot([row.mean_critic_score, row.mean_audience_score], [i, i], linewidth=2, alpha=0.65)
    ax.scatter(work["mean_critic_score"], y, label="Critics", zorder=3)
    ax.scatter(work["mean_audience_score"], y, label="Audiences", zorder=3)
    labels = [f"{n} (n={int(c)})" for n, c in zip(work["entity_name"], work["film_count"])]
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mean Rotten Tomatoes score")
    ax.set_title(f"{title_prefix} — {entity_type.replace('_', ' ')}s")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.22)
    _save(fig, path, outputs)


def _reception_plane(entity_type: str, rankings: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    work = rankings.loc[rankings["entity_type"].eq(entity_type)].copy()
    fig, ax = plt.subplots(figsize=(8.0, 7.0))
    sizes = 18 + 7 * np.sqrt(work["film_count"].to_numpy(dtype=float))
    ax.scatter(work["mean_critic_score"], work["mean_audience_score"], s=sizes, alpha=0.35)
    ax.plot([0, 100], [0, 100], linestyle="--", linewidth=1, alpha=0.55)
    # Label union of headline high, low, and divisive entities.
    label_ids = set(work.nsmallest(5, "highest_joint_rank")["entity_id"]) | set(work.nsmallest(5, "lowest_joint_rank")["entity_id"]) | set(work.nsmallest(5, "divisiveness_rank")["entity_id"])
    for row in work.loc[work["entity_id"].isin(label_ids)].itertuples(index=False):
        ax.annotate(str(row.entity_name), (float(row.mean_critic_score), float(row.mean_audience_score)), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Mean critic score")
    ax.set_ylabel("Mean audience score")
    ax.set_title(f"Critic–audience reception plane — {entity_type.replace('_', ' ')}s")
    ax.grid(alpha=0.20)
    _save(fig, path, outputs)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5er"]["reception_atlas_v01"]

    # Immediate precondition: Phase 5D has consumed the historical benchmark and locked V2.
    p5d_manifest_path = ROOT / pcfg["phase5d_output_hash_manifest"]
    p5d_manifest = _load_json(p5d_manifest_path)
    p5d_summary_path = ROOT / pcfg["input_phase5d_summary"]
    p5d_compliance_path = ROOT / pcfg["input_phase5d_compliance"]
    p5d_lock_path = ROOT / pcfg["input_phase5d_post_benchmark_lock"]
    for path in [p5d_summary_path, p5d_compliance_path, p5d_lock_path]:
        _assert_record(path, _manifest_record(p5d_manifest, path.relative_to(ROOT).as_posix()))
    p5d_summary = _load_json(p5d_summary_path)
    p5d_compliance = _load_json(p5d_compliance_path)
    p5d_lock = _load_json(p5d_lock_path)
    if p5d_summary.get("historical_benchmark_status") != "previously_exposed_post_primary_historical_benchmark":
        raise ValueError("Phase 5E-R requires completed Phase 5D with correctly labeled historical benchmark")
    if bool(p5d_summary.get("retuning_after_historical_benchmark_allowed")) or bool(p5d_lock.get("specification_changed_in_phase5d")):
        raise ValueError("Phase 5E-R requires a locked, non-retuned Model V2")
    if bool(p5d_compliance.get("phase5c_frozen_v2_specifications_modified")):
        raise ValueError("Phase 5E-R cannot proceed after a frozen V2 specification change")

    p1a_manifest = _load_json(ROOT / pcfg["phase1a_output_hash_manifest"])
    p1c_manifest = _load_json(ROOT / pcfg["phase1c_output_hash_manifest"])
    pc_manifest_path = ROOT / pcfg["production_company_output_hash_manifest"]
    pc_manifest = _load_json(pc_manifest_path)
    metadata_path = ROOT / pcfg["input_metadata_backbone"]
    person_path = ROOT / pcfg["input_person_links"]
    outcomes_path = ROOT / pcfg["input_outcomes"]
    company_path = ROOT / pcfg["input_production_company_links"]
    company_snapshot_path = ROOT / pcfg["input_production_company_source_snapshot"]
    for path, manifest in [
        (metadata_path, p1a_manifest), (person_path, p1a_manifest), (outcomes_path, p1c_manifest),
        (company_path, pc_manifest), (company_snapshot_path, pc_manifest),
    ]:
        _assert_record(path, _manifest_record(manifest, path.relative_to(ROOT).as_posix()))

    metadata = pd.read_parquet(metadata_path)
    person_links = pd.read_parquet(person_path)
    outcomes = pd.read_parquet(outcomes_path)
    companies = pd.read_parquet(company_path)
    audit = validate_phase5er_inputs_v01(metadata, outcomes, person_links, companies)
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, person_links, companies)
    rankings, sensitivity, support_audit = reception_rankings_v01(
        films,
        bridge,
        bootstrap_replicates=int(pcfg.get("bootstrap_replicates", PHASE5ER_BOOTSTRAP_REPLICATES)),
        seed=int(pcfg.get("random_seed", 853)),
        prior_strength=float(pcfg.get("shrinkage_prior_strength_films", PHASE5ER_SHRINKAGE_PRIOR_STRENGTH)),
    )
    source_audit = source_audit_table_v01(metadata, person_links, companies)
    top_tables = atlas_top_tables_v01(rankings, top_n=int(pcfg.get("top_n", PHASE5ER_TOP_N)))

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    figures_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True); figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    bridge_path = report_dir / "phase5er_v01_entity_film_bridge.csv.gz"
    write_gzip_csv_deterministic(bridge, bridge_path); outputs.append(bridge_path)
    _write_csv(source_audit, report_dir / "phase5er_v01_source_audit.csv", outputs)
    _write_csv(support_audit, report_dir / "phase5er_v01_support_audit.csv", outputs)
    _write_csv(sensitivity, report_dir / "phase5er_v01_support_threshold_sensitivity.csv", outputs)
    _write_csv(rankings, report_dir / "phase5er_v01_all_entity_reception_rankings.csv", outputs)

    for entity_type in SUPPORT_THRESHOLDS:
        entity = rankings.loc[rankings["entity_type"].eq(entity_type)].copy()
        _write_csv(entity, report_dir / f"phase5er_v01_{entity_type}_reception_rankings.csv", outputs)
    top_summary_parts = []
    for key, table in top_tables.items():
        entity_type, family = key.rsplit("_", 1) if not key.endswith("divisiveness") else (key[:-13].rstrip("_"), "divisiveness")
        # key parsing above is only for label; table itself retains entity type.
        temp = table.copy()
        if key.endswith("_highest"):
            temp["ranking_family"] = "highest_joint_reception"
        elif key.endswith("_lowest"):
            temp["ranking_family"] = "lowest_joint_reception"
        else:
            temp["ranking_family"] = "divisiveness"
        top_summary_parts.append(temp)
    top_summary = pd.concat(top_summary_parts, ignore_index=True)
    _write_csv(top_summary, report_dir / "phase5er_v01_top15_rankings.csv", outputs)

    era_summary = films.groupby("era", observed=False).agg(
        film_count=("film_id", "nunique"), mean_critic_score=("critic_score", "mean"), mean_audience_score=("audience_score", "mean"), mean_signed_gap=("score_gap", "mean"), mean_absolute_gap=("absolute_gap", "mean")
    ).reset_index()
    _write_csv(era_summary, report_dir / "phase5er_v01_era_reception_summary.csv", outputs)

    figure_rows = []
    for entity_type in SUPPORT_THRESHOLDS:
        dpath = figures_dir / f"phase5er_v01_{entity_type}_divisiveness_dumbbell.png"
        _divisiveness_dumbbell(entity_type, rankings, dpath, outputs)
        figure_rows.append({"figure_id": f"P5ER_F{len(figure_rows)+1:02d}", "entity_type": entity_type, "figure_role": "top_divisiveness_dumbbell", "path": dpath.relative_to(ROOT).as_posix(), "post_freeze_target_derived": True, "may_influence_model_selection": False})

        hpath = figures_dir / f"phase5er_v01_{entity_type}_highest_joint_reception_dumbbell.png"
        _joint_reception_dumbbell(entity_type, rankings, hpath, outputs, ranking_family="highest")
        figure_rows.append({"figure_id": f"P5ER_F{len(figure_rows)+1:02d}", "entity_type": entity_type, "figure_role": "highest_joint_reception_dumbbell", "path": hpath.relative_to(ROOT).as_posix(), "post_freeze_target_derived": True, "may_influence_model_selection": False})

        lpath = figures_dir / f"phase5er_v01_{entity_type}_lowest_joint_reception_dumbbell.png"
        _joint_reception_dumbbell(entity_type, rankings, lpath, outputs, ranking_family="lowest")
        figure_rows.append({"figure_id": f"P5ER_F{len(figure_rows)+1:02d}", "entity_type": entity_type, "figure_role": "lowest_joint_reception_dumbbell", "path": lpath.relative_to(ROOT).as_posix(), "post_freeze_target_derived": True, "may_influence_model_selection": False})

        rpath = figures_dir / f"phase5er_v01_{entity_type}_reception_plane.png"
        _reception_plane(entity_type, rankings, rpath, outputs)
        figure_rows.append({"figure_id": f"P5ER_F{len(figure_rows)+1:02d}", "entity_type": entity_type, "figure_role": "critic_audience_reception_plane", "path": rpath.relative_to(ROOT).as_posix(), "post_freeze_target_derived": True, "may_influence_model_selection": False})
    figure_registry = pd.DataFrame(figure_rows)
    _write_csv(figure_registry, report_dir / "phase5er_v01_figure_registry.csv", outputs)

    company_snapshot = _load_json(company_snapshot_path)
    input_hashes = {
        "phase5d_output_hash_manifest_sha256": sha256_file(p5d_manifest_path),
        "phase5d_post_benchmark_lock_sha256": sha256_file(p5d_lock_path),
        "phase1a_metadata_backbone_sha256": sha256_file(metadata_path),
        "phase1a_person_links_sha256": sha256_file(person_path),
        "phase1c_outcomes_sha256": sha256_file(outcomes_path),
        "phase5er_production_company_links_sha256": sha256_file(company_path),
        "phase5er_production_company_source_snapshot_sha256": sha256_file(company_snapshot_path),
    }
    protocol = {
        "phase": PHASE5ER_V01_VERSION,
        "status": "post_freeze_target_derived_descriptive_atlas",
        "corpus_rows": PHASE5ER_EXPECTED_ROWS,
        "person_link_rows_raw": int(audit.person_link_rows),
        "person_link_rows_after_film_person_role_deduplication": int(audit.person_link_unique_rows),
        "person_link_duplicate_rows_removed": int(audit.person_link_duplicate_rows_removed),
        "person_link_deduplication_rule": "drop_duplicates(film_id, person_id, credit_role, keep=first), matching Phase 1B",
        "entity_types": list(SUPPORT_THRESHOLDS),
        "principal_support_thresholds": SUPPORT_THRESHOLDS,
        "support_threshold_sensitivity": {k: list(v) for k, v in SENSITIVITY_THRESHOLDS.items()},
        "divisiveness_definition": "absolute(audience_score_minus_critic_score)",
        "principal_divisiveness_ranking": "empirical_Bayes_style_fixed_prior_strength_shrinkage_mean_absolute_gap",
        "highest_joint_reception_principal_ranking": "adjusted_joint_min_score",
        "lowest_joint_reception_principal_ranking": "adjusted_joint_mean_score",
        "shrinkage_prior_strength_films": float(pcfg.get("shrinkage_prior_strength_films", PHASE5ER_SHRINKAGE_PRIOR_STRENGTH)),
        "bootstrap_replicates": int(pcfg.get("bootstrap_replicates", PHASE5ER_BOOTSTRAP_REPLICATES)),
        "bootstrap_unit": "film_within_entity",
        "era_adjustment": "subtract_era_mean_add_global_mean_descriptive_standardization",
        "genres_overlap": True,
        "actor_scope": "IMDb_principal_cast_only",
        "production_company_source": company_snapshot.get("endpoint"),
        "production_company_substitution_with_distributor": False,
        "model_v2_selection_already_frozen": True,
        "atlas_may_influence_model_v2_selection": False,
        "input_hashes": input_hashes,
    }
    _write_json(protocol, report_dir / "phase5er_v01_analysis_protocol.json", outputs)

    headline = {}
    for entity_type in SUPPORT_THRESHOLDS:
        work = rankings.loc[rankings["entity_type"].eq(entity_type)]
        headline[entity_type] = {
            "most_divisive": work.sort_values("divisiveness_rank").iloc[0]["entity_name"],
            "highest_joint_reception": work.sort_values("highest_joint_rank").iloc[0]["entity_name"],
            "lowest_joint_reception": work.sort_values("lowest_joint_rank").iloc[0]["entity_name"],
        }
    summary = {
        "phase": PHASE5ER_V01_VERSION,
        "status": "reception_divisiveness_atlas_complete_after_model_v2_freeze",
        "corpus_rows": int(audit.corpus_rows),
        "entity_film_bridge_rows": int(len(bridge)),
        "person_link_rows_raw": int(audit.person_link_rows),
        "person_link_rows_after_film_person_role_deduplication": int(audit.person_link_unique_rows),
        "person_link_duplicate_rows_removed": int(audit.person_link_duplicate_rows_removed),
        "support_eligible_entities": int(len(rankings)),
        "production_company_film_coverage": int(audit.production_company_film_coverage),
        "production_company_unique_entities": int(rankings.loc[rankings["entity_type"].eq("production_company"), "entity_id"].nunique()),
        "bootstrap_replicates": int(pcfg.get("bootstrap_replicates", PHASE5ER_BOOTSTRAP_REPLICATES)),
        "reception_atlas_executed_after_model_v2_freeze": True,
        "reception_atlas_influenced_model_v2_selection": False,
        "production_company_substituted_with_distributor": False,
        "model_v2_specifications_changed": False,
        "headline_rank_1_entities": headline,
        "input_hashes": input_hashes,
        "next_stage": "Phase_5E_definitive_Model_V2_analysis_package",
    }
    _write_json(summary, report_dir / "phase5er_v01_summary.json", outputs)
    compliance = {
        "phase": PHASE5ER_V01_VERSION,
        "executed_only_after_phase5d_model_v2_lock": True,
        "uses_target_scores": True,
        "target_derived_results_may_influence_model_selection": False,
        "production_company_source_audited": True,
        "production_company_substituted_with_distributor": False,
        "minimum_support_thresholds_frozen_before_rankings_viewed": True,
        "raw_and_reliability_adjusted_statistics_reported": True,
        "bootstrap_rank_stability_reported": True,
        "era_adjusted_descriptive_statistics_reported": True,
        "genre_groups_are_overlapping": True,
        "actor_scope_is_principal_cast": True,
        "person_link_duplicates_canonicalized_before_entity_bridge": True,
        "person_link_deduplication_matches_phase1b": True,
        "causal_claim_allowed": False,
        "model_v2_specifications_modified": False,
    }
    _write_json(compliance, report_dir / "phase5er_v01_design_compliance.json", outputs)

    complete_lines = [
        "PASS — Phase 5E-R v0.1 Reception & Divisiveness Atlas complete.",
        f"Canonical films analyzed: {audit.corpus_rows:,} (1970-2023 complete corpus)",
        f"Support-eligible recurring entities ranked: {len(rankings):,}",
        f"Entity-film bridge rows: {len(bridge):,}",
        f"Phase 1A person-link rows: {audit.person_link_rows:,} raw -> {audit.person_link_unique_rows:,} unique film/person/role rows ({audit.person_link_duplicate_rows_removed:,} duplicate rows canonicalized)",
        f"Production-company film coverage: {audit.production_company_film_coverage:,}",
        f"Bootstrap replicates per eligible entity type ranking: {int(pcfg.get('bootstrap_replicates', PHASE5ER_BOOTSTRAP_REPLICATES)):,}",
        "Entity types analyzed: actor, genre, writer, director, production_company",
        "Ranking families analyzed: divisiveness, highest joint reception, lowest joint reception",
        "Production company substituted with distributor: NO",
        "Reception Atlas executed after Model V2 freeze: YES",
        "Reception Atlas influenced Model V2 selection: NO",
        "Model V2 specifications changed by Atlas: NO",
        "Next stage: Phase 5E definitive Model V2 analysis package.",
        "",
    ]
    complete = "\n".join(complete_lines)
    cpath = report_dir / "phase5er_reports_complete.txt"
    cpath.write_text(complete, encoding="utf-8", newline="\n"); outputs.append(cpath)
    manifest_path = report_dir / "phase5er_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)
    print(complete, end="")


if __name__ == "__main__":
    main()
