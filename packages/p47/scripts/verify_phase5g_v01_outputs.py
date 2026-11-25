from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5g import EXPECTED_FILM_ROWS, FOCUS_GENRES, SNAPSHOT_YEAR
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5g"]["tier2_temporal_genre_signal_hunt_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    verify_output_hash_manifest(report_dir / "phase5g_v01_output_hashes.json", relative_to=ROOT)

    annual = pd.read_csv(report_dir / "phase5g_v01_annual_score_trends.csv")
    decades = pd.read_csv(report_dir / "phase5g_v01_decade_score_trends.csv")
    comp = pd.read_csv(report_dir / "phase5g_v01_primary_genre_decade_composition.csv")
    changes = pd.read_csv(report_dir / "phase5g_v01_genre_longitudinal_change_summary.csv")
    focus = pd.read_csv(report_dir / "phase5g_v01_focus_genre_trends.csv")
    chart = pd.read_csv(report_dir / "phase5g_v01_genre_chart_groups.csv")
    figures = pd.read_csv(report_dir / "phase5g_v01_figure_registry.csv")
    summary = json.loads((report_dir / "phase5g_v01_summary.json").read_text(encoding="utf-8"))
    compliance = json.loads((report_dir / "phase5g_v01_design_compliance.json").read_text(encoding="utf-8"))
    protocol = json.loads((report_dir / "phase5g_v01_analysis_protocol.json").read_text(encoding="utf-8"))
    limits = json.loads((report_dir / "phase5g_v01_genre_taxonomy_limitations.json").read_text(encoding="utf-8"))

    expected_rows = int(pcfg.get("expected_film_rows", EXPECTED_FILM_ROWS))
    if int(pd.to_numeric(annual["film_count"]).sum()) != expected_rows:
        raise ValueError("Phase 5G annual film counts do not reconstruct the frozen universe")
    if int(pd.to_numeric(decades["film_count"]).sum()) != expected_rows:
        raise ValueError("Phase 5G decade film counts do not reconstruct the frozen universe")
    if int(pd.to_numeric(comp.groupby("release_decade")["genre_film_count"].sum()).sum()) != expected_rows:
        raise ValueError("Phase 5G primary-genre composition does not reconstruct the frozen universe")

    shares = comp.groupby("release_decade")["genre_share_of_decade"].sum().to_numpy(dtype=float)
    if not np.allclose(shares, 1.0, atol=1e-10):
        raise ValueError("Phase 5G primary-genre shares do not sum to one within decade")
    chart_shares = chart.groupby("release_decade")["genre_share_of_decade"].sum().to_numpy(dtype=float)
    if not np.allclose(chart_shares, 1.0, atol=1e-10):
        raise ValueError("Phase 5G chart genre shares do not sum to one within decade")

    if not annual.loc[annual["release_year"].eq(SNAPSHOT_YEAR), "is_partial_snapshot_year"].astype(bool).all():
        raise ValueError("Phase 5G 2023 annual row is not marked partial")
    if not decades.loc[decades["release_decade"].eq(2020), "is_partial_decade"].astype(bool).all():
        raise ValueError("Phase 5G 2020s decade row is not marked partial")
    if not comp.loc[comp["release_decade"].eq(2020), "is_partial_decade"].astype(bool).all():
        raise ValueError("Phase 5G 2020s genre rows are not marked partial")

    observed_focus = set(focus["primary_genre"].astype(str))
    if observed_focus != set(FOCUS_GENRES):
        raise ValueError(f"Phase 5G focus genres differ from frozen scope: {sorted(observed_focus)}")
    crime_labels = set(focus.loc[focus["primary_genre"].eq("Crime"), "focus_label"].astype(str))
    if not crime_labels or any("Gangster" not in x for x in crime_labels):
        raise ValueError("Phase 5G Crime focus label must explicitly note non-Gangster-specific status")
    if bool(limits.get("gangster_standalone_rt_genre_available")) or bool(limits.get("crime_used_as_gangster_synonym")):
        raise ValueError("Phase 5G taxonomy limitations incorrectly claim Gangster-specific identification")

    if len(figures) != 7 or figures["may_influence_model_selection"].astype(bool).any() or figures["causal_interpretation_allowed"].astype(bool).any():
        raise ValueError("Phase 5G figure registry violates descriptive-only boundaries")
    if not figures["post_freeze_target_derived"].astype(bool).all():
        raise ValueError("Phase 5G figures must be marked post-freeze target-derived")

    for key in [
        "phase5f_output_hashes_verified", "phase1a_metadata_input_hash_verified", "phase1c_outcome_input_hash_verified",
        "canonical_film_universe_preserved", "primary_genre_is_single_membership_for_composition",
        "genre_decade_shares_sum_to_one", "2023_marked_partial", "2020s_marked_partial", "crime_not_relabelled_as_gangster",
    ]:
        if not bool(compliance.get(key)):
            raise ValueError(f"Phase 5G compliance missing safeguard: {key}")
    if bool(compliance.get("phase5_model_development_reopened")) or bool(compliance.get("model_v2_modified")) or bool(compliance.get("causal_claim_allowed")):
        raise ValueError("Phase 5G compliance violates model-lock/descriptive boundary")
    if int(summary.get("film_rows", -1)) != expected_rows or int(summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 5G summary violates frozen population/no-fit boundary")
    if int(protocol.get("new_estimator_fits", -1)) != 0 or bool(protocol.get("new_model_selection")) or bool(protocol.get("causal_claim_allowed")):
        raise ValueError("Phase 5G protocol unexpectedly permits fitting/model selection/causal claims")
    if bool(protocol.get("gangster_specific_inference_allowed")):
        raise ValueError("Phase 5G protocol incorrectly permits Gangster-specific inference")

    # Complete-decade change summary must use 1970s and 2010s, not partial 2020s.
    if not {"share_1970s", "share_2010s", "share_2020s_partial"}.issubset(changes.columns):
        raise ValueError("Phase 5G longitudinal genre-change table is missing complete/partial-period columns")

    print("PASS — all Phase 5G v0.1 Tier 2 temporal-score, genre-composition, partial-period, taxonomy, hash, and no-model-reopening guardrails verified.")


if __name__ == "__main__":
    main()
