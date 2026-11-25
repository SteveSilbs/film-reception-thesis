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

from dmc_thesis.phase5m_v09 import (
    assert_reception_blind_columns,
    sha256_file,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_continuation_freeze_v09.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.9 output {key}: {p}")

    bridge = pd.read_csv(paths["continuation_bridge"], low_memory=False)
    support = pd.read_csv(paths["support_audit"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_reception_blind_columns(
        bridge.columns,
        CFG["reception_blind_guardrails"]["forbidden_column_fragments"],
    )

    gap = pd.to_numeric(
        bridge["years_to_next_qualifying_role_movie_credit"], errors="coerce"
    ).dropna()
    assert (gap > 0).all()

    # Fully observed 5y and 3y samples obey predeclared index-year boundaries.
    five = bridge[bridge["continue_within_5y"].notna()]
    three = bridge[bridge["continue_within_3y"].notna()]
    assert (
        pd.to_numeric(five["release_year"], errors="raise")
        <= CFG["continuation_definition"]["primary_last_fully_observed_index_year"]
    ).all()
    assert (
        pd.to_numeric(three["release_year"], errors="raise")
        <= CFG["continuation_definition"]["sensitivity_last_fully_observed_index_year"]
    ).all()

    assert set(support["role"]) == {"actor", "director", "writer"}
    assert set(support["horizon_years"]) == {3, 5}
    assert support["continuation_rate"].between(0, 1).all()

    assert comp["v03_hash_manifest_verified"] is True
    assert comp["reception_columns_loaded"] is False
    assert comp["reception_models_fit"] == 0
    assert comp["continuation_horizons_frozen_before_reception_join"] is True
    assert comp["right_censoring_rules_frozen_before_reception_join"] is True
    assert comp["primary_lpm_specification_frozen_before_reception_join"] is True
    assert comp["primary_six_test_bh_family_frozen_before_reception_join"] is True
    assert comp["three_year_sensitivity_frozen_before_reception_join"] is True
    assert comp["age_band_sensitivity_frozen_before_reception_join"] is True
    assert comp["true_career_stage_sensitivity_frozen_before_reception_join"] is True
    assert comp["stage_interaction_frozen_before_reception_join"] is True
    assert comp["ipcw_gate_frozen_before_reception_join"] is True
    assert comp["same_year_credit_not_ordered"] is True
    assert comp["actor_principal_credit_limitation_explicit"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["reception_columns_loaded"] is False
    assert protocol["reception_models_fit"] == 0
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.9 continuation-horizon, same-year-ordering, "
        "right-censoring, reception-blind, FE-support, future-model-freeze, "
        "actor-source-limitation, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
