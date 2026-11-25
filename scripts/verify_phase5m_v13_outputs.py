from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v13 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_bounded_ipcw_freeze_v13.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.3 output {key}: {p}")

    support = pd.read_csv(paths["support_audit"])
    trigger = pd.read_csv(paths["v12_trigger_audit"])
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(support["role"]) == {"actor", "director", "writer"}
    assert (support["target_rows"] > 0).all()
    assert (support["novice_rows"] > 0).all()
    assert (support["established_rows"] > 0).all()

    assert len(trigger) == 6
    threshold = float(CFG["diagnostic_trigger"]["require_any_v12_denominator_clip_share_gt"])
    actual = pd.to_numeric(trigger["den_prediction_clip_share"], errors="raise") > threshold
    recorded = trigger["triggered_bounded_model_sensitivity"].astype(str).str.casefold().eq("true")
    assert (actual == recorded).all()
    assert actual.any()

    assert comp["v11_hash_manifest_verified"] is True
    assert comp["v12_hash_manifest_verified"] is True
    assert comp["bounded_branch_triggered_by_frozen_v12_diagnostic"] is True
    assert comp["trigger_depends_on_weight_diagnostic_not_trajectory_direction"] is True
    assert comp["same_v11_v12_target_rows_frozen_for_v14"] is True
    assert comp["same_v12_trajectory_spec_frozen_for_v14"] is True
    assert comp["logistic_primary_C_1_frozen"] is True
    assert comp["logistic_C_0_1_and_10_sensitivities_frozen"] is True
    assert comp["primary_1_99_truncation_retained"] is True
    assert comp["sensitivity_5_95_truncation_retained"] is True
    assert comp["one_step_non_cumulative_weighting_retained"] is True
    assert comp["bounded_propensity_models_fit"] == 0
    assert comp["weighted_reception_models_fit"] == 0
    assert comp["reception_columns_loaded"] is False
    assert comp["post_v12_model_form_sensitivity_explicit"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["models_fit_in_v13"] == 0
    assert protocol["reception_columns_loaded_in_v13"] is False
    assert protocol["causal_claim_allowed"] is False
    assert summary["ready_for_v14"] is True

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.3 v1.2-diagnostic-trigger, frozen-target, "
        "bounded-logistic-specification, penalty-sensitivity, weight-truncation, "
        "post-result-timing, no-new-model, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
