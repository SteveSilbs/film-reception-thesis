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

from dmc_thesis.phase5m_v11 import (
    assert_reception_blind_columns,
    sha256_file,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_ipcw_freeze_v11.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.1 output {key}: {p}")

    target = pd.read_csv(paths["lagged_target_bridge"], low_memory=False)
    selection = pd.read_csv(paths["selection_year_bridge"], low_memory=False)
    support = pd.read_csv(paths["support_audit"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_reception_blind_columns(
        target.columns,
        CFG["reception_blind_v11"]["forbidden_column_fragments"],
    )
    assert_reception_blind_columns(
        selection.columns,
        CFG["reception_blind_v11"]["forbidden_column_fragments"],
    )

    elig = target[
        target["lagged_ipcw_structurally_eligible"]
        .astype(str).str.casefold().eq("true")
    ]
    assert (pd.to_numeric(elig["prior_release_year"], errors="raise") <= 2018).all()
    assert pd.to_numeric(
        elig["years_since_previous_DMC_year"], errors="raise"
    ).between(1, 5).all()
    assert elig["prior_continue_within_5y"].astype(str).str.casefold().eq("true").all()

    # Selection risk events are one row per creator-role-year.
    assert not selection.duplicated(
        ["person_id", "role", "prior_release_year"]
    ).any()

    # Target rows must preserve unique person-film-role identity.
    assert not target.duplicated(["person_id", "role", "film_key"]).any()

    assert set(support["role"]) == {"actor", "director", "writer"}

    assert comp["v09_hash_manifest_verified"] is True
    assert comp["v10_hash_manifest_verified"] is True
    assert comp["v10_ipcw_gate_respected"] is True
    assert comp["v10_primary_fdr_signal_required_and_present"] is True
    assert comp["reception_columns_loaded"] is False
    assert comp["selection_weight_models_fit"] == 0
    assert comp["weighted_reception_models_fit"] == 0
    assert comp["same_year_films_never_ordered"] is True
    assert comp["prior_risk_year_max_2018"] is True
    assert comp["lagged_current_year_within_5y_required"] is True
    assert comp["prior_continuation_equals_one_required"] is True
    assert comp["selection_model_unit_creator_role_year"] is True
    assert comp["target_model_unit_person_film_role"] is True
    assert comp["one_step_weights_not_cumulative"] is True
    assert comp["primary_1_99_truncation_frozen"] is True
    assert comp["sensitivity_5_95_truncation_frozen"] is True
    assert comp["positivity_diagnostics_frozen"] is True
    assert comp["weighted_model_specification_frozen_before_weight_fitting"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["reception_columns_loaded_in_v11"] is False
    assert protocol["selection_weight_models_fit_in_v11"] == 0
    assert protocol["weighted_reception_models_fit_in_v11"] == 0
    assert protocol["causal_claim_allowed"] is False

    assert summary["v10_ipcw_gate_open"] is True
    assert summary["v10_primary_fdr_significant_count"] >= 1

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.1 v1.0-gate, lagged-prior-year, same-year-ordering, "
        "5y-right-censoring, creator-role-year selection-unit, matched-target-support, "
        "reception-blind, one-step-IPCW, future-weight-spec, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
