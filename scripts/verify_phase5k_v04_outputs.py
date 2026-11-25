from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports" / "phase5k"
SOURCE_TAG = "phase5k-v0.3.2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


summary = json.loads((R / "phase5k_v04_summary.json").read_text(encoding="utf-8-sig"))
compliance = json.loads((R / "phase5k_v04_balance_design_compliance.json").read_text(encoding="utf-8-sig"))
manifest = json.loads((R / "phase5k_v04_output_hashes.json").read_text(encoding="utf-8-sig"))
cov = pd.read_csv(R / "phase5k_v04_balance_unit_covariates.csv")
bal = pd.read_csv(R / "phase5k_v04_balance_summary.csv")
evt = pd.read_csv(R / "phase5k_v04_event_level_balance_differences.csv")

tag_commit = subprocess.check_output(["git", "rev-parse", f"{SOURCE_TAG}^{{commit}}"], cwd=ROOT, text=True).strip()
assert summary["source_freeze_tag"] == SOURCE_TAG
assert summary["source_freeze_commit"] == tag_commit
assert compliance["source_freeze_commit"] == tag_commit
assert summary["matched_winner_events"] == 62
assert summary["matched_control_event_rows"] == 112
assert summary["matched_total_unit_rows"] == 174
assert summary["balance_covariates"] == 5
assert len(cov) == 174
assert len(bal) == 5
assert len(evt) == 62 * 5

w = cov[cov["unit_type"].astype(str).eq("winner")]
c = cov[cov["unit_type"].astype(str).eq("control")]
assert len(w) == 62 and len(c) == 112
assert w["event_id"].nunique() == 62 and c["event_id"].nunique() == 62
assert np.isclose(w["balance_weight"].sum(), 62.0)
assert np.isclose(c["balance_weight"].sum(), 62.0)
assert np.allclose(c.groupby("event_id")["balance_weight"].sum().to_numpy(dtype=float), 1.0)

prohibited = {"critic_score", "audience_score", "score_gap", "absolute_score_gap"}
for df in (cov, bal, evt):
    assert prohibited.isdisjoint(df.columns)

assert compliance["matched_sets_modified"] is False
assert compliance["matching_rules_modified"] is False
assert compliance["reception_outcomes_read"] is False
assert compliance["phase1c_outcomes_file_opened"] is False
assert compliance["new_reception_comparisons_performed"] == 0
assert compliance["estimator_model_fits_performed"] == 0
assert compliance["formal_null_hypothesis_tests_performed"] == 0
assert compliance["p_values_computed"] == 0
assert compliance["propensity_model_fit"] is False
assert compliance["causal_claim_allowed"] is False

for rel, expected_hash in manifest["files"].items():
    p = ROOT / rel
    assert p.is_file(), p
    assert sha256_file(p) == expected_hash, rel

print("PASS — all Phase 5K v0.4 frozen-roster, equal-event-weight, outcome-blind balance, hash, no-model, and non-causal guardrails verified.")
