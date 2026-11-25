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

import pandas as pd

from dmc_thesis.phase5k_v05 import (
    BALANCE_COVARIATES,
    VERSION,
    build_prepost_balance_summary,
    build_weight_diagnostics,
    build_weight_registry,
    calibrate_bounded_entropy_weights,
)

R = ROOT / "reports" / "phase5k"
SOURCE_TAG = "phase5k-v0.4"

SOURCE_FILES = [
    "reports/phase5k/phase5k_v04_balance_unit_covariates.csv",
    "reports/phase5k/phase5k_v04_balance_summary.csv",
    "reports/phase5k/phase5k_v04_balance_design_compliance.json",
    "reports/phase5k/phase5k_v04_summary.json",
    "reports/phase5k/phase5k_v04_output_hashes.json",
]

OUTPUT_FILES = [
    "reports/phase5k/phase5k_v05_calibration_weights.csv",
    "reports/phase5k/phase5k_v05_calibration_coefficients.csv",
    "reports/phase5k/phase5k_v05_prepost_balance_summary.csv",
    "reports/phase5k/phase5k_v05_weight_diagnostics.json",
    "reports/phase5k/phase5k_v05_design_compliance.json",
    "reports/phase5k/phase5k_v05_summary.json",
    "reports/phase5k/phase5k_v05_reports_complete.txt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.12g",
    )


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def require_source_freeze() -> str:
    commit = subprocess.check_output(
        ["git", "rev-parse", f"{SOURCE_TAG}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()

    diff = subprocess.run(
        ["git", "diff", "--quiet", SOURCE_TAG, "--", *SOURCE_FILES],
        cwd=ROOT,
    )
    if diff.returncode != 0:
        raise SystemExit(
            "STOP — one or more frozen v0.4 inputs differ from phase5k-v0.4."
        )

    manifest = json.loads(
        (R / "phase5k_v04_output_hashes.json").read_text(encoding="utf-8-sig")
    )
    key = "reports/phase5k/phase5k_v04_balance_unit_covariates.csv"
    expected = manifest.get("files", {}).get(key)
    if not expected or sha256_file(ROOT / key) != expected:
        raise SystemExit("STOP — v0.4 balance-unit hash verification failed.")

    compliance = json.loads(
        (R / "phase5k_v04_balance_design_compliance.json").read_text(
            encoding="utf-8-sig"
        )
    )
    if compliance.get("reception_outcomes_read") is not False:
        raise SystemExit("STOP — v0.4 source does not verify outcome blindness.")
    return commit


def main() -> None:
    source_commit = require_source_freeze()
    cov = pd.read_csv(R / "phase5k_v04_balance_unit_covariates.csv", low_memory=False)

    result, winners, controls, winner_mean, scales, base = (
        calibrate_bounded_entropy_weights(cov)
    )
    weights = build_weight_registry(result, controls, base)
    balance = build_prepost_balance_summary(
        winners, controls, base, result.weights, scales
    )
    diagnostics = build_weight_diagnostics(weights, balance, result)

    spec = pd.DataFrame(
        {
            "covariate": list(BALANCE_COVARIATES),
            "winner_target_mean": winner_mean,
            "frozen_v04_pooled_sd": scales,
            "approximate_balance_tolerance_smd_units": [0.10] * len(BALANCE_COVARIATES),
        }
    )

    write_csv(weights, R / "phase5k_v05_calibration_weights.csv")
    write_csv(spec, R / "phase5k_v05_calibration_coefficients.csv")
    write_csv(balance, R / "phase5k_v05_prepost_balance_summary.csv")
    write_json(diagnostics, R / "phase5k_v05_weight_diagnostics.json")

    compliance = {
        "version": VERSION,
        "source_freeze_tag": SOURCE_TAG,
        "source_freeze_commit": source_commit,
        "source_inputs_sha256": {
            rel: sha256_file(ROOT / rel) for rel in SOURCE_FILES
        },
        "weighting_method": "bounded_event_normalized_approximate_entropy_balancing",
        "matched_sets_modified": False,
        "matched_units_removed": 0,
        "matched_units_added": 0,
        "event_total_control_weight_constraint": 1.0,
        "winner_event_weight": 1.0,
        "calibration_covariates": list(BALANCE_COVARIATES),
        "multi_control_minimum_multiplier_vs_base": 0.20,
        "multi_control_maximum_event_weight": 0.80,
        "singleton_control_weight": 1.0,
        "reception_outcomes_read": False,
        "phase1c_outcomes_file_opened": False,
        "new_reception_comparisons_performed": 0,
        "estimator_reception_model_fits_performed": 0,
        "formal_null_hypothesis_tests_performed": 0,
        "p_values_computed": 0,
        "causal_claim_allowed": False,
        "weight_acceptance_rule_predeclared_before_reception_application": True,
        "adjusted_reception_sensitivity_authorized": diagnostics[
            "adjusted_reception_sensitivity_authorized"
        ],
        "authorization_status": diagnostics["authorization_status"],
        "pre_freeze_unconstrained_prototype_note": (
            "An outcome-blind unconstrained exact-tilting prototype was rejected "
            "before freeze because it failed convergence and collapsed nearly all "
            "multi-control events toward a single control. No reception outcomes "
            "were accessed before replacement by this bounded design."
        ),
    }
    write_json(compliance, R / "phase5k_v05_design_compliance.json")

    summary = {
        "version": VERSION,
        "source_freeze_tag": SOURCE_TAG,
        "source_freeze_commit": source_commit,
        "matched_winner_events": 62,
        "matched_control_event_rows": 112,
        "calibration_covariates": 5,
        "linear_balance_problem_feasible": diagnostics[
            "linear_balance_problem_feasible"
        ],
        "optimizer_success": diagnostics["optimizer_success"],
        "maximum_post_weight_absolute_smd": diagnostics[
            "maximum_post_weight_absolute_smd"
        ],
        "base_control_ess": diagnostics["base_control_ess"],
        "calibrated_control_ess": diagnostics["calibrated_control_ess"],
        "calibrated_to_base_ess_ratio": diagnostics[
            "calibrated_to_base_ess_ratio"
        ],
        "maximum_multi_control_weight": diagnostics[
            "maximum_multi_control_weight"
        ],
        "minimum_multi_control_weight_multiplier_vs_base": diagnostics[
            "minimum_multi_control_weight_multiplier_vs_base"
        ],
        "multi_control_events_with_max_weight_ge_0_95": diagnostics[
            "multi_control_events_with_max_weight_ge_0_95"
        ],
        "adjusted_reception_sensitivity_authorized": diagnostics[
            "adjusted_reception_sensitivity_authorized"
        ],
        "authorization_status": diagnostics["authorization_status"],
        "reception_outcomes_read": False,
        "new_reception_comparisons_performed": 0,
        "formal_null_hypothesis_tests_performed": 0,
        "causal_claim_allowed": False,
    }
    write_json(summary, R / "phase5k_v05_summary.json")

    complete = (
        "PASS — Phase 5K v0.5 outcome-blind bounded calibration-weight freeze complete.\n"
        f"Source freeze: {SOURCE_TAG} @ {source_commit}\n"
        "Matched winner events: 62\n"
        "Matched control-event rows: 112\n"
        "Calibration covariates: 5\n"
        f"Linear balance problem feasible: {'YES' if diagnostics['linear_balance_problem_feasible'] else 'NO'}\n"
        f"Entropy optimizer success: {'YES' if diagnostics['optimizer_success'] else 'NO'}\n"
        f"Maximum post-weight absolute SMD: {diagnostics['maximum_post_weight_absolute_smd']:.6f}\n"
        f"Base control ESS: {diagnostics['base_control_ess']:.6f}\n"
        f"Calibrated control ESS: {diagnostics['calibrated_control_ess']:.6f}\n"
        f"ESS ratio: {diagnostics['calibrated_to_base_ess_ratio']:.6f}\n"
        f"Maximum multi-control weight: {diagnostics['maximum_multi_control_weight']:.6f}\n"
        f"Minimum multi-control multiplier vs base: {diagnostics['minimum_multi_control_weight_multiplier_vs_base']:.6f}\n"
        f"Multi-control events with max weight >=0.95: {diagnostics['multi_control_events_with_max_weight_ge_0_95']}\n"
        f"Adjusted reception sensitivity authorized: {'YES' if diagnostics['adjusted_reception_sensitivity_authorized'] else 'NO'}\n"
        f"Authorization status: {diagnostics['authorization_status']}\n"
        "Reception outcomes read: NO\n"
        "New reception comparisons performed: 0\n"
        "Matched sets modified: NO\n"
        "Formal null-hypothesis tests performed: 0\n"
        "Causal Oscar-effect claim allowed: NO\n"
    )
    (R / "phase5k_v05_reports_complete.txt").write_text(
        complete,
        encoding="utf-8",
        newline="\n",
    )

    hashes = {rel: sha256_file(ROOT / rel) for rel in OUTPUT_FILES}
    write_json(
        {
            "version": VERSION,
            "source_freeze_tag": SOURCE_TAG,
            "files": hashes,
            "self_hash_included": False,
        },
        R / "phase5k_v05_output_hashes.json",
    )

    print("PASS — Phase 5K v0.5 outcome-blind bounded calibration-weight freeze complete.")
    print(f"Source freeze: {SOURCE_TAG} @ {source_commit}")
    print("Matched winner events: 62")
    print("Matched control-event rows: 112")
    print("Calibration covariates: 5")
    print(
        "Linear balance problem feasible: "
        f"{'YES' if diagnostics['linear_balance_problem_feasible'] else 'NO'}"
    )
    print(
        "Entropy optimizer success: "
        f"{'YES' if diagnostics['optimizer_success'] else 'NO'}"
    )
    print(
        "Maximum post-weight absolute SMD: "
        f"{diagnostics['maximum_post_weight_absolute_smd']:.6f}"
    )
    print(f"Base control ESS: {diagnostics['base_control_ess']:.6f}")
    print(f"Calibrated control ESS: {diagnostics['calibrated_control_ess']:.6f}")
    print(f"ESS ratio: {diagnostics['calibrated_to_base_ess_ratio']:.6f}")
    print(
        "Maximum multi-control weight: "
        f"{diagnostics['maximum_multi_control_weight']:.6f}"
    )
    print(
        "Minimum multi-control multiplier vs base: "
        f"{diagnostics['minimum_multi_control_weight_multiplier_vs_base']:.6f}"
    )
    print(
        "Multi-control events with max weight >=0.95: "
        f"{diagnostics['multi_control_events_with_max_weight_ge_0_95']}"
    )
    print(
        "Adjusted reception sensitivity authorized: "
        f"{'YES' if diagnostics['adjusted_reception_sensitivity_authorized'] else 'NO'}"
    )
    print(f"Authorization status: {diagnostics['authorization_status']}")
    print("Reception outcomes read: NO")
    print("Matched sets modified: NO")
    print("Formal null-hypothesis tests performed: 0")
    print("Causal Oscar-effect claim allowed: NO")


if __name__ == "__main__":
    main()
