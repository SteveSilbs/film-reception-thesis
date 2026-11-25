from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt
import pandas as pd

from dmc_thesis.phase5k_v02 import build_analysis_unit_registry_v02
from dmc_thesis.phase5k_v04 import (
    BALANCE_COVARIATES,
    VERSION,
    build_balance_covariates,
    event_level_balance_differences,
    summarize_balance,
)

R = ROOT / "reports" / "phase5k"
F = ROOT / "reports" / "figures" / "phase5k"
SOURCE_TAG = "phase5k-v0.3.2"
SOURCE_PATHS = [
    "reports/phase5k/phase5k_v01_first_win_event_registry.csv",
    "reports/phase5k/phase5k_v01_control_registry.csv",
    "reports/phase5k/phase5k_v01_identity_crosswalk.csv",
    "reports/phase5k/phase5k_v01_academy_acting_registry.csv",
    "data/processed/phase1a_imdb_person_links_v01.csv.gz",
    "data/processed/phase1a_metadata_backbone_v01.csv.gz",
]
OUTPUTS = [
    "reports/phase5k/phase5k_v04_balance_unit_covariates.csv",
    "reports/phase5k/phase5k_v04_balance_summary.csv",
    "reports/phase5k/phase5k_v04_event_level_balance_differences.csv",
    "reports/phase5k/phase5k_v04_balance_design_compliance.json",
    "reports/phase5k/phase5k_v04_summary.json",
    "reports/phase5k/phase5k_v04_reports_complete.txt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.12g")


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def require_source_freeze() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", f"{SOURCE_TAG}^{{commit}}"], cwd=ROOT, text=True).strip()
    except Exception as exc:
        raise SystemExit("STOP — Phase 5K v0.4 requires the published phase5k-v0.3.2 source tag.") from exc
    changed = subprocess.run(["git", "diff", "--quiet", SOURCE_TAG, "--", *SOURCE_PATHS], cwd=ROOT)
    if changed.returncode != 0:
        raise SystemExit("STOP — frozen Phase 5K/Phase 1A source inputs differ from phase5k-v0.3.2.")
    return commit


def make_love_plot(summary: pd.DataFrame) -> None:
    p = summary.sort_values("absolute_standardized_mean_difference", ascending=True, kind="stable")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(p["absolute_standardized_mean_difference"], p["display_label"], s=55)
    ax.axvline(0.10, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Absolute standardized mean difference")
    ax.set_ylabel("")
    ax.set_title("Phase 5K v0.4 — Pre-event covariate balance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / "phase5k_v04_pre_event_balance_love_plot.png", dpi=220)
    fig.savefig(F / "phase5k_v04_pre_event_balance_love_plot.svg")
    plt.close(fig)


def main() -> None:
    source_commit = require_source_freeze()
    for rel in SOURCE_PATHS:
        if not (ROOT / rel).is_file():
            raise FileNotFoundError(ROOT / rel)

    events = pd.read_csv(R / "phase5k_v01_first_win_event_registry.csv", low_memory=False)
    controls = pd.read_csv(R / "phase5k_v01_control_registry.csv", low_memory=False)
    crosswalk = pd.read_csv(R / "phase5k_v01_identity_crosswalk.csv", low_memory=False)
    academy = pd.read_csv(R / "phase5k_v01_academy_acting_registry.csv", low_memory=False)
    person_links = pd.read_csv(ROOT / "data/processed/phase1a_imdb_person_links_v01.csv.gz", compression="gzip", low_memory=False)
    metadata = pd.read_csv(ROOT / "data/processed/phase1a_metadata_backbone_v01.csv.gz", compression="gzip", low_memory=False)

    # This constructor uses only frozen event/control/crosswalk fields. Do not call the v0.2 outcome panel.
    units = build_analysis_unit_registry_v02(events, controls, crosswalk)
    matched_units = units[units["primary_matched_analysis_eligible"].astype(bool)].copy()
    covariates = build_balance_covariates(matched_units, person_links, metadata, academy, crosswalk)
    balance = summarize_balance(covariates)
    event_diffs = event_level_balance_differences(covariates)

    write_csv(covariates, R / "phase5k_v04_balance_unit_covariates.csv")
    write_csv(balance, R / "phase5k_v04_balance_summary.csv")
    write_csv(event_diffs, R / "phase5k_v04_event_level_balance_differences.csv")
    make_love_plot(balance)

    max_abs_smd = float(balance["absolute_standardized_mean_difference"].max())
    flagged = int(balance["abs_smd_ge_0_10_flag"].astype(bool).sum())
    balance_status = "no_covariate_abs_smd_ge_0_10" if flagged == 0 else "one_or_more_covariates_abs_smd_ge_0_10"
    source_hashes = {rel: sha256_file(ROOT / rel) for rel in SOURCE_PATHS}

    compliance = {
        "version": VERSION,
        "source_freeze_tag": SOURCE_TAG,
        "source_freeze_commit": source_commit,
        "source_input_sha256": source_hashes,
        "matched_sets_modified": False,
        "matching_rules_modified": False,
        "reception_outcomes_read": False,
        "phase1c_outcomes_file_opened": False,
        "new_reception_comparisons_performed": 0,
        "estimator_model_fits_performed": 0,
        "formal_null_hypothesis_tests_performed": 0,
        "p_values_computed": 0,
        "propensity_model_fit": False,
        "causal_claim_allowed": False,
        "control_weighting": "each matched event contributes total control weight 1; each winner event weight 1",
        "smd_definition": "(winner weighted mean - control event-weighted mean) / sqrt((winner weighted variance + control weighted variance)/2)",
        "smd_0_10_role": "diagnostic convention only; not a significance threshold",
        "covariates": list(BALANCE_COVARIATES),
    }
    write_json(compliance, R / "phase5k_v04_balance_design_compliance.json")

    summary = {
        "version": VERSION,
        "source_freeze_tag": SOURCE_TAG,
        "source_freeze_commit": source_commit,
        "matched_winner_events": int(covariates.loc[covariates["unit_type"].eq("winner"), "event_id"].nunique()),
        "matched_control_event_rows": int((covariates["unit_type"].eq("control")).sum()),
        "matched_total_unit_rows": int(len(covariates)),
        "balance_covariates": int(len(balance)),
        "max_absolute_standardized_mean_difference": max_abs_smd,
        "covariates_abs_smd_ge_0_10": flagged,
        "balance_diagnostic_status": balance_status,
        "adjusted_sensitivity_triggered_automatically": False,
        "reception_outcomes_read": False,
        "new_reception_comparisons_performed": 0,
        "estimator_model_fits_performed": 0,
        "formal_null_hypothesis_tests_performed": 0,
        "causal_claim_allowed": False,
    }
    write_json(summary, R / "phase5k_v04_summary.json")

    reports_complete = (
        "PASS — Phase 5K v0.4 outcome-blind pre-event covariate-balance audit complete.\n"
        f"Source freeze: {SOURCE_TAG} @ {source_commit}\n"
        f"Matched winner events: {summary['matched_winner_events']}\n"
        f"Matched control-event rows: {summary['matched_control_event_rows']}\n"
        f"Balance covariates: {summary['balance_covariates']}\n"
        f"Maximum absolute SMD: {max_abs_smd:.6f}\n"
        f"Covariates with |SMD| >= 0.10: {flagged}\n"
        f"Balance diagnostic status: {balance_status}\n"
        "Reception outcomes read: NO\nNew reception comparisons performed: 0\nEstimator/model fits performed: 0\n"
        "Formal null-hypothesis tests performed: 0\nFrozen matched sets modified: NO\nCausal Oscar-effect claim allowed: NO\n"
    )
    (R / "phase5k_v04_reports_complete.txt").write_text(reports_complete, encoding="utf-8", newline="\n")

    hash_manifest = {}
    for rel in OUTPUTS:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        hash_manifest[rel] = sha256_file(p)
    write_json({"version": VERSION, "source_freeze_tag": SOURCE_TAG, "files": hash_manifest, "self_hash_included": False}, R / "phase5k_v04_output_hashes.json")

    print("PASS — Phase 5K v0.4 outcome-blind pre-event covariate-balance audit complete.")
    print(f"Source freeze: {SOURCE_TAG} @ {source_commit}")
    print(f"Matched winner events: {summary['matched_winner_events']}")
    print(f"Matched control-event rows: {summary['matched_control_event_rows']}")
    print(f"Balance covariates: {summary['balance_covariates']}")
    print(f"Maximum absolute SMD: {max_abs_smd:.6f}")
    print(f"Covariates with |SMD| >= 0.10: {flagged}")
    print(f"Balance diagnostic status: {balance_status}")
    print("Reception outcomes read: NO")
    print("Matched sets modified: NO")
    print("Estimator/model fits performed: 0")
    print("Formal null-hypothesis tests performed: 0")
    print("Causal Oscar-effect claim allowed: NO")


if __name__ == "__main__":
    main()
