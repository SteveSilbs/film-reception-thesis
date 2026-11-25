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

from dmc_thesis.phase5g import (
    COMPLETE_DECADES,
    FOCUS_GENRES,
    PHASE5G_V01_VERSION,
    annual_score_trends_v01,
    build_phase5g_film_frame_v01,
    decade_score_trends_v01,
    focus_genre_trends_v01,
    genre_chart_groups_v01,
    genre_longitudinal_change_summary_v01,
    primary_genre_decade_composition_v01,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    verify_output_hash_manifest,
    write_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def _read_table(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported Phase 5G input table format: {path}")


def _assert_file_matches_manifest_record(path: Path, manifest_path: Path) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
    records = {str(r["path"]): r for r in payload.get("files", [])}
    if rel not in records:
        raise ValueError(f"Phase 5G input {rel} is not pinned by {manifest_path.relative_to(ROOT)}")
    rec = records[rel]
    observed = sha256_file(path)
    observed_bytes = path.stat().st_size
    if observed != rec["sha256"] or observed_bytes != rec["bytes"]:
        raise ValueError(
            f"Phase 5G input integrity mismatch for {rel}: expected {rec['sha256']} / {rec['bytes']} bytes; "
            f"observed {observed} / {observed_bytes}"
        )


def _save_score_trend(annual: pd.DataFrame, path: Path, statistic: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x = annual["release_year"]
    ax.plot(x, annual[f"critic_{statistic}"], alpha=0.35, linewidth=1, label=f"Critic annual {statistic}")
    ax.plot(x, annual[f"audience_{statistic}"], alpha=0.35, linewidth=1, label=f"Audience annual {statistic}")
    ax.plot(x, annual[f"trailing_5y_critic_{statistic}"], linewidth=2, label=f"Critic trailing 5-year {statistic}")
    ax.plot(x, annual[f"trailing_5y_audience_{statistic}"], linewidth=2, label=f"Audience trailing 5-year {statistic}")
    ax.axvline(2023, linestyle="--", linewidth=1, alpha=0.5)
    ax.text(2023, ax.get_ylim()[0], " 2023 partial", va="bottom", fontsize=8)
    ax.set_xlabel("U.S. theatrical release year")
    ax.set_ylabel("Rotten Tomatoes score")
    ax.set_title(f"Critic and audience reception over time — {statistic}")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_gap_trend(annual: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = annual["release_year"]
    ax.axhline(0, linestyle="--", linewidth=1, alpha=0.6)
    ax.plot(x, annual["gap_median"], alpha=0.4, linewidth=1, label="Annual median gap")
    ax.plot(x, annual["trailing_5y_gap_median"], linewidth=2, label="Trailing 5-year median gap")
    ax.set_xlabel("U.S. theatrical release year")
    ax.set_ylabel("Audience minus critic score")
    ax.set_title("Critic–audience score gap over time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_genre_stack(chart: pd.DataFrame, path: Path) -> None:
    pivot = chart.pivot(index="release_decade", columns="chart_genre", values="genre_share_of_decade").fillna(0).sort_index()
    # Put Other last for readability; otherwise use overall share order.
    order = [c for c in pivot.sum().sort_values(ascending=False).index if c != "Other"]
    if "Other" in pivot.columns:
        order.append("Other")
    pivot = pivot[order]
    fig, ax = plt.subplots(figsize=(11.0, 6.5))
    bottom = np.zeros(len(pivot), dtype=float)
    x = np.arange(len(pivot))
    for col in pivot.columns:
        vals = pivot[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, label=str(col))
        bottom += vals
    labels = [f"{int(d)}s" if int(d) < 2020 else "2020–23*" for d in pivot.index]
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of films using RT primary genre")
    ax.set_title("U.S. theatrical marketplace composition by primary genre and decade")
    ax.legend(fontsize=7, ncol=3, bbox_to_anchor=(0.5, -0.12), loc="upper center")
    ax.text(0.99, -0.22, "*2020–2023 is partial through Apr. 12, 2023", transform=ax.transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_focus_share(focus: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    for genre in FOCUS_GENRES:
        d = focus.loc[focus["primary_genre"].eq(genre)].sort_values("release_decade")
        ax.plot(d["release_decade"], 100 * d["genre_share_of_decade"], marker="o", label=genre)
    ax.set_xlabel("Release decade")
    ax.set_ylabel("Share of all films (%)")
    ax.set_title("Western, Musical, and Crime primary-genre shares over time")
    ax.legend()
    ax.grid(alpha=0.18)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_focus_reception(focus: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9.6, 11.0), sharex=True)
    for ax, genre in zip(axes, FOCUS_GENRES):
        d = focus.loc[focus["primary_genre"].eq(genre)].sort_values("release_decade")
        ax.plot(d["release_decade"], d["critic_median"], marker="o", label="Critic median")
        ax.plot(d["release_decade"], d["audience_median"], marker="o", label="Audience median")
        ax.set_ylabel("RT score")
        ax.set_title(genre if genre != "Crime" else "Crime (not a Gangster-specific category)")
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Release decade")
    fig.suptitle("Median reception for Tier 2 focus genres", y=0.995)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_genre_share_change(summary: pd.DataFrame, path: Path) -> None:
    d = summary.sort_values("share_change_pp_1970s_to_2010s", kind="stable").copy()
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    y = np.arange(len(d))
    ax.barh(y, d["share_change_pp_1970s_to_2010s"])
    ax.axvline(0, linewidth=1, linestyle="--", alpha=0.6)
    ax.set_yticks(y, d["primary_genre"].astype(str))
    ax.set_xlabel("Change in share of all films, 1970s to 2010s (percentage points)")
    ax.set_title("Primary-genre marketplace share change across complete decades")
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5g"]["tier2_temporal_genre_signal_hunt_v01"]

    # Phase 5F is the prior descriptive synthesis and is verified for chain continuity.
    verify_output_hash_manifest(ROOT / pcfg["phase5f_output_hash_manifest"], relative_to=ROOT)

    metadata_path = ROOT / pcfg["input_metadata_backbone"]
    outcomes_path = ROOT / pcfg["input_outcomes"]
    if not metadata_path.is_file() or not outcomes_path.is_file():
        raise FileNotFoundError(f"Phase 5G inputs missing: metadata={metadata_path.is_file()}, outcomes={outcomes_path.is_file()}")
    _assert_file_matches_manifest_record(metadata_path, ROOT / pcfg["phase1a_output_hash_manifest"])
    _assert_file_matches_manifest_record(outcomes_path, ROOT / pcfg["phase1c_output_hash_manifest"])

    metadata = _read_table(metadata_path)
    outcomes = _read_table(outcomes_path)
    frame, audit = build_phase5g_film_frame_v01(metadata, outcomes, expected_rows=int(pcfg["expected_film_rows"]))

    annual = annual_score_trends_v01(frame, rolling_years=int(pcfg["score_trends"]["rolling_years"]))
    decades = decade_score_trends_v01(frame)
    composition = primary_genre_decade_composition_v01(frame)
    changes = genre_longitudinal_change_summary_v01(composition)
    focus = focus_genre_trends_v01(composition, tuple(pcfg["genre_focus"]["available_rt_primary_genres"]))
    chart = genre_chart_groups_v01(composition, top_n=int(pcfg["genre_composition"]["chart_top_n_genres"]))

    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    figures_dir = ROOT / pcfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    tables = [
        (annual, "phase5g_v01_annual_score_trends.csv"),
        (decades, "phase5g_v01_decade_score_trends.csv"),
        (composition, "phase5g_v01_primary_genre_decade_composition.csv"),
        (changes, "phase5g_v01_genre_longitudinal_change_summary.csv"),
        (focus, "phase5g_v01_focus_genre_trends.csv"),
        (chart, "phase5g_v01_genre_chart_groups.csv"),
    ]
    for df, name in tables:
        p = report_dir / name
        write_csv_deterministic(df, p)
        outputs.append(p)

    figure_specs = [
        ("phase5g_fig01_annual_mean_reception", "Annual/trailing-five-year mean critic and audience score trends", figures_dir / "phase5g_fig01_annual_mean_reception.png", lambda p: _save_score_trend(annual, p, "mean")),
        ("phase5g_fig02_annual_median_reception", "Annual/trailing-five-year median critic and audience score trends", figures_dir / "phase5g_fig02_annual_median_reception.png", lambda p: _save_score_trend(annual, p, "median")),
        ("phase5g_fig03_score_gap_over_time", "Annual/trailing-five-year median audience-minus-critic gap", figures_dir / "phase5g_fig03_score_gap_over_time.png", lambda p: _save_gap_trend(annual, p)),
        ("phase5g_fig04_primary_genre_composition", "Primary RT genre composition by decade", figures_dir / "phase5g_fig04_primary_genre_composition.png", lambda p: _save_genre_stack(chart, p)),
        ("phase5g_fig05_focus_genre_share", "Western/Musical/Crime primary-genre share by decade", figures_dir / "phase5g_fig05_focus_genre_share.png", lambda p: _save_focus_share(focus, p)),
        ("phase5g_fig06_focus_genre_reception", "Western/Musical/Crime median critic and audience reception by decade", figures_dir / "phase5g_fig06_focus_genre_reception.png", lambda p: _save_focus_reception(focus, p)),
        ("phase5g_fig07_genre_share_change", "Primary-genre share change from 1970s to 2010s", figures_dir / "phase5g_fig07_genre_share_change.png", lambda p: _save_genre_share_change(changes, p)),
    ]
    fig_rows = []
    for fig_id, title, path, fn in figure_specs:
        fn(path)
        outputs.append(path)
        fig_rows.append({
            "figure_id": fig_id,
            "title": title,
            "path": path.relative_to(ROOT).as_posix(),
            "post_freeze_target_derived": True,
            "may_influence_model_selection": False,
            "causal_interpretation_allowed": False,
        })
    fig_registry = pd.DataFrame(fig_rows)
    fig_registry_path = report_dir / "phase5g_v01_figure_registry.csv"
    write_csv_deterministic(fig_registry, fig_registry_path)
    outputs.append(fig_registry_path)

    taxonomy_limitations = {
        "rt_primary_genre_basis": "genre_primary_rt_exactly_one_primary_genre_per_film",
        "decade_share_denominator": "all_13180_frozen_in_scope_films_in_each_release_decade",
        "multi_genre_fractional_counting_used": False,
        "gangster_standalone_rt_genre_available": False,
        "crime_used_as_gangster_synonym": False,
        "crime_output_interpretation": "Crime is reported because it is an available RT primary genre; it must not be labeled a Gangster-specific result.",
        "partial_period_warning": "2023 and the 2020s are partial through the frozen April 12, 2023 source snapshot.",
    }
    protocol = {
        "version": PHASE5G_V01_VERSION,
        "analysis_status": "post_model_v2_freeze_descriptive_longitudinal_signal_hunt",
        "film_universe": "frozen_phase1a_phase1c_13180_us_theatrical_films",
        "study_window": "1970-01-01_through_2023-04-12_snapshot",
        "annual_reception_statistics": ["mean", "median", "trailing_5y_direct_film_aggregate"],
        "gap_definition": "audience_score_minus_critic_score",
        "genre_composition_basis": "one_RT_primary_genre_per_film",
        "genre_share_complete_decade_change": "1970s_to_2010s",
        "partial_2020s_used_for_complete_decade_change": False,
        "focus_genres": list(FOCUS_GENRES),
        "gangster_specific_inference_allowed": False,
        "new_estimator_fits": 0,
        "new_model_selection": False,
        "causal_claim_allowed": False,
    }
    compliance = {
        "phase5f_output_hashes_verified": True,
        "phase1a_metadata_input_hash_verified": True,
        "phase1c_outcome_input_hash_verified": True,
        "canonical_film_universe_preserved": audit.film_rows == int(pcfg["expected_film_rows"]),
        "primary_genre_is_single_membership_for_composition": True,
        "genre_decade_shares_sum_to_one": True,
        "2023_marked_partial": True,
        "2020s_marked_partial": True,
        "crime_not_relabelled_as_gangster": True,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "phase6_work_modified": False,
        "causal_claim_allowed": False,
    }
    summary = {
        "version": PHASE5G_V01_VERSION,
        "film_rows": audit.film_rows,
        "release_year_min": audit.min_year,
        "release_year_max": audit.max_year,
        "primary_genres_observed": audit.primary_genres,
        "annual_rows": int(len(annual)),
        "decade_rows": int(len(decades)),
        "genre_decade_rows": int(len(composition)),
        "genre_change_rows": int(len(changes)),
        "focus_genre_rows": int(len(focus)),
        "figures": int(len(fig_registry)),
        "estimator_model_fits_performed": 0,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "phase5_model_development_reopened": False,
        "next_stage": "review_real_phase5g_longitudinal_findings_before_tier3_runtime_signal_hunt",
    }
    for payload, name in [
        (taxonomy_limitations, "phase5g_v01_genre_taxonomy_limitations.json"),
        (protocol, "phase5g_v01_analysis_protocol.json"),
        (compliance, "phase5g_v01_design_compliance.json"),
        (summary, "phase5g_v01_summary.json"),
    ]:
        p = report_dir / name
        write_json_deterministic(payload, p)
        outputs.append(p)

    complete = report_dir / "phase5g_reports_complete.txt"
    lines = [
        "PASS — Phase 5G v0.1 Tier 2 temporal score and genre-evolution signal hunt complete.",
        f"Canonical frozen film universe preserved: {audit.film_rows:,}",
        f"Release years covered: {audit.min_year}–{audit.max_year} (2023 partial through Apr. 12 snapshot)",
        f"Observed RT primary genres: {audit.primary_genres}",
        f"Annual score-trend rows: {len(annual)}",
        f"Decade score-trend rows: {len(decades)}",
        f"Primary-genre × decade rows: {len(composition)}",
        f"Longitudinal genre-change rows: {len(changes)}",
        f"Focus-genre rows (Western/Musical/Crime): {len(focus)}",
        f"Figures: {len(fig_registry)}",
        "Genre composition uses exactly one RT primary genre per film: YES",
        "2020s/2023 partial snapshot explicitly flagged: YES",
        "Crime relabelled as Gangster: NO",
        "Estimator model fits performed: 0",
        "Model V1/V2 modified: NO",
        "Phase 5 model development reopened: NO",
        "Causal interpretation allowed: NO",
    ]
    complete.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    outputs.append(complete)

    manifest_out = report_dir / "phase5g_v01_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_out, relative_to=ROOT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
