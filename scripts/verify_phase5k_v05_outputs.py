from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports" / "phase5k"
SOURCE_TAG = "phase5k-v0.4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


summary = json.loads((R / "phase5k_v05_summary.json").read_text(encoding="utf-8-sig"))
compliance = json.loads(
    (R / "phase5k_v05_design_compliance.json").read_text(encoding="utf-8-sig")
)
diag = json.loads(
    (R / "phase5k_v05_weight_diagnostics.json").read_text(encoding="utf-8-sig")
)
manifest = json.loads(
    (R / "phase5k_v05_output_hashes.json").read_text(encoding="utf-8-sig")
)
weights = pd.read_csv(R / "phase5k_v05_calibration_weights.csv")
balance = pd.read_csv(R / "phase5k_v05_prepost_balance_summary.csv")
spec = pd.read_csv(R / "phase5k_v05_calibration_coefficients.csv")

tag_commit = subprocess.check_output(
    ["git", "rev-parse", f"{SOURCE_TAG}^{{commit}}"],
    cwd=ROOT,
    text=True,
).strip()

assert summary["source_freeze_tag"] == SOURCE_TAG
assert summary["source_freeze_commit"] == tag_commit
assert compliance["source_freeze_commit"] == tag_commit
assert len(weights) == 112
assert weights["event_id"].nunique() == 62
assert len(balance) == 5
assert len(spec) == 5

event_sums = weights.groupby("event_id")["calibration_weight"].sum().to_numpy(dtype=float)
assert np.allclose(event_sums, 1.0, atol=1e-8)
assert np.isclose(weights["calibration_weight"].sum(), 62.0, atol=1e-8)
assert (weights["calibration_weight"] > 0).all()

multi = weights[weights["multi_control_event"].astype(bool)]
single = weights[~weights["multi_control_event"].astype(bool)]
assert np.allclose(single["calibration_weight"].to_numpy(dtype=float), 1.0, atol=1e-10)
assert (multi["calibration_weight"] <= 0.80 + 1e-8).all()
assert (multi["weight_multiplier_vs_base"] >= 0.20 - 1e-8).all()

prohibited = {"critic_score", "audience_score", "score_gap", "absolute_score_gap"}
for df in (weights, balance, spec):
    assert prohibited.isdisjoint(df.columns)

assert compliance["matched_sets_modified"] is False
assert compliance["matched_units_removed"] == 0
assert compliance["matched_units_added"] == 0
assert compliance["reception_outcomes_read"] is False
assert compliance["phase1c_outcomes_file_opened"] is False
assert compliance["new_reception_comparisons_performed"] == 0
assert compliance["estimator_reception_model_fits_performed"] == 0
assert compliance["formal_null_hypothesis_tests_performed"] == 0
assert compliance["p_values_computed"] == 0
assert compliance["causal_claim_allowed"] is False
assert compliance["weight_acceptance_rule_predeclared_before_reception_application"] is True

gates = diag["acceptance_gates"]
expected_auth = bool(all(bool(v) for v in gates.values()))
assert diag["adjusted_reception_sensitivity_authorized"] == expected_auth
assert summary["adjusted_reception_sensitivity_authorized"] == expected_auth
assert diag["authorization_status"] == summary["authorization_status"]

for rel, expected in manifest["files"].items():
    p = ROOT / rel
    assert p.is_file(), p
    assert sha256_file(p) == expected, rel

print(
    "PASS — all Phase 5K v0.5 frozen-input, bounded event-normalized "
    "entropy-balance, stability, hash, outcome-blind, and non-causal "
    "guardrails verified."
)
