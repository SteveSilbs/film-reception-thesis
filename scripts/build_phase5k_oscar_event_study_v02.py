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

from dmc_thesis.phase5k_v02 import (
    PHASE5K_V02_VERSION,
    OUTCOMES,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    build_analysis_unit_registry_v02,
    build_person_film_panel_v02,
    summarize_person_prepost_v02,
    winner_prepost_results_v02,
    matched_event_contrasts_v02,
    matched_results_summary_v02,
    category_results_v02,
    audit_v02,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _read(path: Path) -> pd.DataFrame:
    n = path.name.lower()
    if n.endswith(".csv") or n.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    if n.endswith(".parquet"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported Phase 5K v0.2 table: {path}")


def _assert_pinned(path: Path, manifest: Path) -> None:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
    records = {str(r["path"]): r for r in payload.get("files", [])}
    if rel not in records:
        raise ValueError(f"Phase 5K v0.2 input {rel} is not pinned by {manifest.relative_to(ROOT)}")
    r = records[rel]
    observed_hash = sha256_file(path)
    observed_bytes = path.stat().st_size
    if observed_hash != r["sha256"] or observed_bytes != r["bytes"]:
        raise ValueError(f"Phase 5K v0.2 input integrity mismatch for {rel}")


def _plot_winner_changes(summary: pd.DataFrame, path: Path) -> None:
    d = summary[summary["unit_type"].eq("winner")]
    vals = [d[f"delta_{o}_median"].to_numpy(float) for o in OUTCOMES]
    labels = ["Critic", "Audience", "Signed gap", "Absolute gap"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(vals, tick_labels=labels, showfliers=False)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_ylabel("POST median minus PRE median (points)")
    ax.set_title("First acting-Oscar winners: within-person reception changes")
    ax.grid(axis="y", alpha=.15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_matched_contrasts(contrasts: pd.DataFrame, path: Path) -> None:
    vals = [
        contrasts.loc[contrasts["outcome"].eq(o), "winner_minus_control_median_change"].to_numpy(float)
        for o in OUTCOMES
    ]
    labels = ["Critic", "Audience", "Signed gap", "Absolute gap"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(vals, tick_labels=labels, showfliers=False)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_ylabel("Winner change minus matched-control-set median change (points)")
    ax.set_title("Same-year/category nominee matched change contrasts")
    ax.grid(axis="y", alpha=.15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_category_contrasts(category: pd.DataFrame, path: Path) -> None:
    d = category[
        category["analysis"].eq("matched_change_contrast_by_category")
    ].copy()
    categories = sorted(d["award_category"].unique())
    outcomes = list(OUTCOMES)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=False)
    for ax, outcome in zip(axes.ravel(), outcomes):
        g = d[d["outcome"].eq(outcome)].set_index("award_category").reindex(categories)
        x = np.arange(len(categories))
        ax.scatter(x, g["median"], s=45)
        ax.vlines(x, g["median_bootstrap_ci_low"], g["median_bootstrap_ci_high"], linewidth=1.2)
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_xticks(x, [c.replace("_", "\n") for c in categories], fontsize=8)
        ax.set_title(outcome.replace("_", " "))
        ax.set_ylabel("Median matched change contrast")
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("Matched change contrasts by acting category")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
    c = cfg["phase5k"]["oscar_event_study_v02"]

    v01_manifest = ROOT / c["phase5k_v01_output_hash_manifest"]
    p1a_manifest = ROOT / c["phase1a_output_hash_manifest"]
    p1c_manifest = ROOT / c["phase1c_output_hash_manifest"]
    verify_output_hash_manifest(v01_manifest, relative_to=ROOT)
    verify_output_hash_manifest(p1a_manifest, relative_to=ROOT)
    verify_output_hash_manifest(p1c_manifest, relative_to=ROOT)

    v01_summary = json.loads((ROOT / c["input_phase5k_v01_summary"]).read_text(encoding="utf-8"))
    v01_compliance = json.loads((ROOT / c["input_phase5k_v01_compliance"]).read_text(encoding="utf-8"))
    v01_protocol = json.loads((ROOT / c["input_phase5k_v01_protocol"]).read_text(encoding="utf-8"))
    if v01_summary.get("version") != "oscar_acting_event_study_enrichment_design_freeze_v0.1.3":
        raise ValueError("Phase 5K v0.2 requires frozen Phase 5K v0.1.3")
    if not v01_summary.get("design_freeze_ready_for_v02") or not v01_compliance.get("design_freeze_ready_for_v02"):
        raise ValueError("Phase 5K v0.2 cannot run until v0.1.3 design freeze is ready")
    if v01_protocol.get("reception_outcomes_loaded"):
        raise ValueError("Phase 5K v0.1.3 design freeze unexpectedly reports reception outcome exposure")

    paths = {
        "events": ROOT / c["input_first_win_event_registry"],
        "controls": ROOT / c["input_control_registry"],
        "crosswalk": ROOT / c["input_identity_crosswalk"],
        "person_links": ROOT / c["input_person_links"],
        "metadata": ROOT / c["input_metadata_backbone"],
        "outcomes": ROOT / c["input_outcomes"],
    }
    for key in ("events", "controls", "crosswalk"):
        _assert_pinned(paths[key], v01_manifest)
    for key in ("person_links", "metadata"):
        _assert_pinned(paths[key], p1a_manifest)
    _assert_pinned(paths["outcomes"], p1c_manifest)

    events = _read(paths["events"])
    controls = _read(paths["controls"])
    crosswalk = _read(paths["crosswalk"])
    person_links = _read(paths["person_links"])
    metadata = _read(paths["metadata"])
    outcomes = _read(paths["outcomes"])

    units = build_analysis_unit_registry_v02(events, controls, crosswalk)
    panel = build_person_film_panel_v02(
        units, person_links, metadata, outcomes,
        expected_film_rows=int(c["expected_film_rows"]),
    )
    prepost = summarize_person_prepost_v02(units, panel)
    reps = int(c["bootstrap_reps"])
    winner_results = winner_prepost_results_v02(prepost, reps=reps)
    contrasts = matched_event_contrasts_v02(prepost)
    matched_results = matched_results_summary_v02(contrasts, reps=reps)
    category_results = category_results_v02(prepost, contrasts, reps=reps)
    audit = audit_v02(units, panel)

    expected = {
        "winner_units": int(c["expected_winner_units"]),
        "eligible_control_rows": int(c["expected_eligible_control_rows"]),
        "matched_winner_events": int(c["expected_matched_winner_events"]),
        "matched_control_rows": int(c["expected_matched_control_rows"]),
        "unmatched_winner_events": int(c["expected_unmatched_winner_events"]),
        "unused_eligible_control_rows": int(c["expected_unused_eligible_control_rows"]),
    }
    observed = {
        "winner_units": audit.winner_units,
        "eligible_control_rows": audit.eligible_control_rows,
        "matched_winner_events": audit.matched_winner_events,
        "matched_control_rows": audit.matched_control_rows,
        "unmatched_winner_events": audit.unmatched_winner_events,
        "unused_eligible_control_rows": audit.unused_eligible_control_rows,
    }
    if observed != expected:
        raise ValueError(f"Phase 5K v0.2 frozen-sample count drift: expected {expected}, observed {observed}")

    # Verify every person-level support count exactly reconciles to v0.1.3.
    check = units[["unit_id", "frozen_pre_film_count", "frozen_post_film_count"]].merge(
        prepost[["unit_id", "pre_film_count", "post_film_count"]], on="unit_id", validate="one_to_one"
    )
    support_reconciled = bool(
        check["frozen_pre_film_count"].eq(check["pre_film_count"]).all()
        and check["frozen_post_film_count"].eq(check["post_film_count"]).all()
    )
    if not support_reconciled:
        raise ValueError("Phase 5K v0.2 support counts do not reconcile to the v0.1.3 freeze")

    report_dir = ROOT / c["outputs"]["report_dir"]
    figures_dir = ROOT / c["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    table_specs = [
        (units, "phase5k_v02_analysis_unit_registry.csv", False),
        (panel, "phase5k_v02_person_film_panel.csv.gz", True),
        (prepost, "phase5k_v02_person_prepost_summary.csv", False),
        (winner_results, "phase5k_v02_winner_prepost_results.csv", False),
        (contrasts, "phase5k_v02_matched_event_contrasts.csv", False),
        (matched_results, "phase5k_v02_matched_results_summary.csv", False),
        (category_results, "phase5k_v02_category_results.csv", False),
    ]
    for df, name, gz in table_specs:
        p = report_dir / name
        if gz:
            write_gzip_csv_deterministic(df, p)
        else:
            write_csv_deterministic(df, p)
        outputs.append(p)

    fig_specs = [
        ("phase5k_v02_fig01_winner_prepost_changes", "Winner within-person PRE/POST median-change distributions", figures_dir / "phase5k_v02_fig01_winner_prepost_changes.png", lambda p: _plot_winner_changes(prepost, p)),
        ("phase5k_v02_fig02_matched_change_contrasts", "Winner minus same-year/category control-set median change", figures_dir / "phase5k_v02_fig02_matched_change_contrasts.png", lambda p: _plot_matched_contrasts(contrasts, p)),
        ("phase5k_v02_fig03_category_matched_contrasts", "Matched change contrasts by acting category", figures_dir / "phase5k_v02_fig03_category_matched_contrasts.png", lambda p: _plot_category_contrasts(category_results, p)),
    ]
    figure_rows = []
    for fid, desc, path, fn in fig_specs:
        fn(path)
        outputs.append(path)
        figure_rows.append({"figure_id": fid, "description": desc, "path": path.relative_to(ROOT).as_posix()})
    figure_registry = report_dir / "phase5k_v02_figure_registry.csv"
    write_csv_deterministic(pd.DataFrame(figure_rows), figure_registry)
    outputs.append(figure_registry)

    protocol = {
        "version": PHASE5K_V02_VERSION,
        "source_design_freeze": "phase5k-v0.1.3 / oscar_acting_event_study_enrichment_design_freeze_v0.1.3",
        "primary_event": "first_competitive_acting_oscar_win",
        "winner_primary_sample": "v0.1.3 primary_support_eligible == true",
        "matched_control_sample": "v0.1.3 control_eligible == true AND focal winner primary_support_eligible == true",
        "pre_window": "award_year_minus_4_through_award_year_excluding_nominated_event_film",
        "washout": "award_year_plus_1_excluded",
        "post_window": "award_year_plus_2_through_award_year_plus_6",
        "film_level_outcomes": ["critic_score", "audience_score", "score_gap", "absolute_score_gap"],
        "score_gap_definition": "audience_score_minus_critic_score",
        "absolute_score_gap_definition": "absolute_value_of_audience_minus_critic_score",
        "person_period_primary_statistic": "median_across_qualifying_films",
        "winner_change": "post_person_median_minus_pre_person_median",
        "matched_primary_contrast": "winner_change_minus_median_of_eligible_control_person_changes_within_same_award_year_and_category",
        "matched_secondary_contrast": "winner_change_minus_mean_of_eligible_control_person_changes_within_same_award_year_and_category",
        "matched_event_weighting": "one_focal_Oscar_event_one_row_in_cross_event_summaries",
        "uncertainty": f"deterministic_percentile_bootstrap_{reps}_resamples_across_event_or_person_change_rows",
        "bootstrap_seed": int(c["bootstrap_seed"]),
        "formal_null_hypothesis_tests": 0,
        "estimator_model_fits": 0,
        "causal_oscar_effect_claim_allowed": False,
        "film_score_as_actor_performance_quality_claim_allowed": False,
        "snapshot_semantics": "Rotten Tomatoes outcomes are frozen point-in-time snapshot reception, not release-week reception",
    }
    compliance = {
        "phase5k_v01_output_hashes_verified": True,
        "phase1a_output_hashes_verified": True,
        "phase1c_output_hashes_verified": True,
        "phase5k_v01_design_freeze_ready": True,
        "phase5k_v01_design_reopened": False,
        "winner_support_counts_reconciled_to_v01": support_reconciled,
        "control_contamination_filter_preserved": True,
        "event_films_excluded": True,
        "washout_year_excluded": True,
        "score_gap_consistency_verified": True,
        "complete_reception_outcomes_required": True,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "phase6_work_modified": False,
        "causal_interpretation_allowed": False,
    }
    summary = {
        "version": PHASE5K_V02_VERSION,
        "winner_units": audit.winner_units,
        "eligible_control_rows_in_frozen_registry": audit.eligible_control_rows,
        "primary_matched_winner_events": audit.matched_winner_events,
        "primary_matched_control_rows": audit.matched_control_rows,
        "winner_events_without_eligible_matched_control": audit.unmatched_winner_events,
        "eligible_control_rows_not_used_because_focal_winner_support_ineligible": audit.unused_eligible_control_rows,
        "person_film_rows": audit.person_film_rows,
        "primary_outcomes": len(OUTCOMES),
        "bootstrap_reps": reps,
        "estimator_model_fits_performed": 0,
        "formal_null_hypothesis_tests_performed": 0,
        "causal_claim_allowed": False,
    }
    interpretation = {
        "critic_score_delta_positive": "post-window films have higher median critic reception than pre-window films",
        "audience_score_delta_positive": "post-window films have higher median audience reception than pre-window films",
        "score_gap_delta_positive": "post-window reception shifts toward audiences relative to critics",
        "absolute_score_gap_delta_positive": "post-window critic-audience disagreement is larger",
        "matched_contrast_positive": "winner PRE-to-POST change exceeds the same-year/category eligible control-set change on that outcome",
        "causal_warning": "All contrasts are descriptive. They do not identify a causal effect of winning an Oscar.",
        "performance_quality_warning": "Film-level reception is not an estimate of the nominee's acting performance quality.",
    }

    for payload, name in [
        (protocol, "phase5k_v02_analysis_protocol.json"),
        (compliance, "phase5k_v02_design_compliance.json"),
        (summary, "phase5k_v02_summary.json"),
        (interpretation, "phase5k_v02_interpretation_guide.json"),
    ]:
        p = report_dir / name
        write_json_deterministic(payload, p)
        outputs.append(p)

    complete = report_dir / "phase5k_v02_reports_complete.txt"
    complete.write_text(
        "PASS — Phase 5K v0.2 frozen Oscar acting event-study reception analysis complete.\n"
        f"Winner units: {audit.winner_units}\n"
        f"Eligible controls in frozen registry: {audit.eligible_control_rows}\n"
        f"Primary matched winner events: {audit.matched_winner_events}\n"
        f"Primary matched control rows: {audit.matched_control_rows}\n"
        f"Winner events without eligible matched controls: {audit.unmatched_winner_events}\n"
        "Estimator/model fits performed: 0\n"
        "Formal null-hypothesis tests performed: 0\n"
        "Causal Oscar-effect claim allowed: NO\n",
        encoding="utf-8",
        newline="\n",
    )
    outputs.append(complete)

    manifest = report_dir / "phase5k_v02_output_hashes.json"
    write_output_hash_manifest(outputs, manifest, relative_to=ROOT)

    print("PASS — Phase 5K v0.2 frozen Oscar acting event-study reception analysis complete.")
    print(f"Winner units: {audit.winner_units}")
    print(f"Eligible control rows in frozen v0.1.3 registry: {audit.eligible_control_rows}")
    print(f"Primary matched winner events: {audit.matched_winner_events}")
    print(f"Primary matched control rows: {audit.matched_control_rows}")
    print(f"Winner events without eligible matched controls: {audit.unmatched_winner_events}")
    print(f"Person-film analysis rows: {audit.person_film_rows}")
    print("Reception outcomes read: YES — permitted only after v0.1.3 freeze")
    print("Estimator/model fits performed: 0")
    print("Formal null-hypothesis tests performed: 0")
    print("Causal Oscar-effect claim allowed: NO")


if __name__ == "__main__":
    main()
