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

from dmc_thesis.phase5m_v15 import assert_reception_blind_columns, sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_complete_window_freeze_v15.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.5 output {key}: {p}")

    bridge = pd.read_csv(paths["cohort_bridge"], low_memory=False)
    creators = pd.read_csv(paths["creator_support"])
    roles = pd.read_csv(paths["role_support"])
    cohorts = pd.read_csv(paths["cohort_support"])
    invariant = pd.read_csv(paths["debut_invariant_audit"])
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_reception_blind_columns(
        bridge.columns,
        CFG["outcome_blind_v15"]["forbidden_column_fragments"],
    )

    assert invariant["debut_year_invariant_ok"].astype(str).str.casefold().eq("true").all()
    assert (
        pd.to_numeric(invariant["debut_year_min"], errors="raise")
        == pd.to_numeric(invariant["debut_year_max"], errors="raise")
    ).all()

    mature = creators[
        creators["mature_window_primary_eligible"].astype(str).str.casefold().eq("true")
    ]
    assert pd.to_numeric(
        mature["derived_true_debut_year"], errors="raise"
    ).between(1970, 2008).all()
    assert (pd.to_numeric(mature["unique_films"], errors="raise") >= 8).all()
    assert (pd.to_numeric(mature["novice"], errors="raise") >= 2).all()
    assert (pd.to_numeric(mature["established"], errors="raise") >= 2).all()

    left = creators[
        creators["left_truncation_clean_eligible"].astype(str).str.casefold().eq("true")
    ]
    assert (pd.to_numeric(left["derived_true_debut_year"], errors="raise") >= 1970).all()

    assert set(roles["role"]) == {"actor", "director", "writer"}
    assert set(cohorts["debut_cohort"]) == {
        "1970-1979", "1980-1989", "1990-1999", "2000-2008"
    }

    assert comp["v03_hash_manifest_verified"] is True
    assert comp["v14_hash_manifest_verified"] is True
    assert comp["reception_columns_loaded"] is False
    assert comp["reception_models_fit"] == 0
    assert comp["derived_debut_formula_frozen_before_outcome_join"] is True
    assert comp["derived_debut_constant_within_person_role_verified"] is True
    assert comp["left_truncation_clean_definition_frozen"] is True
    assert comp["mature_window_1970_2008_definition_frozen"] is True
    assert comp["future_primary_model_frozen_before_outcome_join"] is True
    assert comp["future_primary_bh_six_test_family_frozen_before_outcome_join"] is True
    assert comp["future_year_z_sensitivity_frozen_before_outcome_join"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["outcomes_loaded_in_v15"] is False
    assert protocol["reception_models_fit_in_v15"] == 0
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.5 reconstructed-debut, within-person-role invariant, "
        "post-1970 left-truncation-clean, mature-window support, cohort-strata, "
        "outcome-blind, future-model-freeze, multiplicity, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
