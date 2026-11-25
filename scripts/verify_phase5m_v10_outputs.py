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

from dmc_thesis.phase5m_v10 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_continuation_inference_v10.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.0 output {key}: {p}")

    pc = pd.read_csv(paths["primary_coefficients"])
    tc = pd.read_csv(paths["three_year_coefficients"])
    ac = pd.read_csv(paths["age_adjusted_coefficients"])
    cc = pd.read_csv(paths["career_adjusted_coefficients"])
    ic = pd.read_csv(paths["interaction_coefficients"])
    slopes = pd.read_csv(paths["stage_specific_slopes"])
    support = pd.read_csv(paths["support_audit"])
    diag = pd.read_csv(paths["model_diagnostics"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    for df in [pc, tc, ac, cc]:
        focal = df[df["term"] == "reception_z"]
        assert len(focal) == 6
        assert pd.to_numeric(focal["p_adjust_bh_focal_6"], errors="raise").between(0,1).all()

    ints = ic[ic["term"].isin(["reception_x_novice", "reception_x_veteran"])]
    assert len(ints) == 12
    assert pd.to_numeric(
        ints["p_adjust_bh_interactions_12"], errors="raise"
    ).between(0,1).all()

    assert len(slopes) == 18
    assert set(slopes["experience_stage"]) == {"novice","established","veteran"}

    assert set(support["role"]) == {"actor","director","writer"}
    assert (support["creator_clusters"] >= CFG["inference"]["minimum_creator_clusters"]).all()
    assert (support["film_clusters"] >= CFG["inference"]["minimum_film_clusters"]).all()

    assert (pd.to_numeric(diag["design_rank"]) == pd.to_numeric(diag["design_columns_retained"])).all()
    assert (pd.to_numeric(diag["demean_last_max_change"]) < CFG["inference"]["demean_tolerance"]).all()

    assert comp["v09_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v09_authorized_roles_respected"] is True
    assert comp["five_year_horizon_modified_after_reception_join"] is False
    assert comp["three_year_horizon_modified_after_reception_join"] is False
    assert comp["primary_lpm_spec_modified_after_reception_join"] is False
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["two_way_cluster_creator_film"] is True
    assert comp["primary_bh_six_test_family_used"] is True
    assert comp["age_adjusted_sensitivity_used"] is True
    assert comp["true_career_adjusted_sensitivity_used"] is True
    assert comp["three_year_sensitivity_used"] is True
    assert comp["stage_interaction_used"] is True
    assert comp["stage_interaction_bh_12_family_used"] is True
    assert comp["ipcw_gate_applied_exactly"] is True
    assert comp["ipcw_execution_requires_separate_freeze"] is True
    assert comp["causal_claims_allowed"] is False

    primary_sig = int(
        pc.loc[pc["term"] == "reception_z", "significant_focal_bh05"]
        .astype(str).str.casefold().eq("true").sum()
    )
    assert summary["primary_significant_fdr_count"] == primary_sig
    assert summary["ipcw_followup_authorized"] == (primary_sig > 0)

    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.0 continuation-outcome, reception-join, FE-LPM, "
        "two-way clustering, 3y/age/career sensitivities, experience interactions, "
        "multiplicity, IPCW-gate, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
