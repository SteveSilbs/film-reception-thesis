from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5k_v03 import deterministic_sha256

R = ROOT / "reports" / "phase5k"

summary = json.loads((R / "phase5k_v03_summary.json").read_text(encoding="utf-8-sig"))
compliance = json.loads((R / "phase5k_v03_design_compliance.json").read_text(encoding="utf-8-sig"))
hashes = json.loads((R / "phase5k_v03_output_hashes.json").read_text(encoding="utf-8-sig"))

assert summary["source_freeze_tag"] == "phase5k-v0.2"
assert summary["canonical_result_registry_rows"] == 20
assert summary["claims_registry_rows"] == 8
assert summary["limitations_registry_rows"] == 12
assert summary["research_question_evidence_rows"] == 5
assert summary["estimator_model_fits_performed"] == 0
assert summary["formal_null_hypothesis_tests_performed"] == 0
assert summary["new_reception_comparisons_performed"] == 0
assert summary["new_model_feature_hyperparameter_selection_performed"] is False
assert summary["phase5k_v02_results_modified"] is False
assert summary["phase4a_results_modified"] is False
assert summary["causal_claim_allowed"] is False

assert compliance["source_phase5k_v02_tag_verified"] is True
assert compliance["phase5k_v02_primary_results_recomputed"] is False
assert compliance["phase5k_v02_files_modified"] is False
assert compliance["phase4a_files_modified"] is False
assert compliance["new_reception_outcomes_read_from_phase1c"] is False
assert compliance["new_estimator_fits"] == 0
assert compliance["new_formal_null_tests"] == 0
assert compliance["new_selection"] is False
assert compliance["causal_claim_allowed"] is False

registry = pd.read_csv(R / "phase5k_v03_canonical_results_registry.csv")
claims = pd.read_csv(R / "phase5k_v03_claims_registry.csv")
limitations = pd.read_csv(R / "phase5k_v03_limitations_registry.csv")
rq = pd.read_csv(R / "phase5k_v03_research_question_evidence_bridge.csv")

assert len(registry) == 20
assert len(claims) == 8
assert len(limitations) == 12
assert len(rq) == 5

principal = registry[
    (registry["result_family"] == "matched_same_year_category_change_contrast")
    & (registry["result_tier"] == "principal")
]
assert len(principal) == 4
assert ((principal["mean_ci_low"] <= 0) & (principal["mean_ci_high"] >= 0)).all()
assert (~principal["causal_interpretation_allowed"].astype(bool)).all()

for item in hashes["files"]:
    p = ROOT / item["path"]
    assert p.is_file(), p
    assert int(p.stat().st_size) == int(item["bytes"]), p
    assert deterministic_sha256(p) == item["sha256"], p

print(
    "PASS — all Phase 5K v0.3 reporting-closeout provenance, hierarchy, "
    "hash, no-new-analysis, and non-causal guardrails verified."
)
