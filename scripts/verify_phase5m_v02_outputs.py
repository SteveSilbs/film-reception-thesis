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

from dmc_thesis.phase5m_v02 import sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5m_late_starter_v02.yaml").read_text(encoding="utf-8"))


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k not in {"report_dir", "figure_dir"}}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing v0.2 output {key}: {p}")

    pc = pd.read_csv(paths["primary_coefficients"])
    sc = pd.read_csv(paths["strict_coefficients"])
    vc = pd.read_csv(paths["very_late_coefficients"])
    ic = pd.read_csv(paths["interaction_coefficients"])
    po = pd.read_csv(paths["primary_omnibus"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(pc["role"]) == {"actor", "director", "writer"}
    assert set(pc["outcome"]) == {"critic_score", "audience_score"}
    assert set(pc["term"]) <= {"early", "late"}
    assert set(sc["role"]) == {"actor", "director", "writer"}
    assert "early_x_late_starter" in set(ic["term"])
    assert len(po) == 6

    focal = pc[pc["term"] == "early"]
    assert len(focal) == 6
    assert pd.to_numeric(focal["p_adjust_bh_primary_early_6"], errors="raise").between(0,1).all()

    strict_focal = sc[sc["term"] == "early"]
    assert len(strict_focal) == 6
    assert pd.to_numeric(strict_focal["p_adjust_bh_primary_early_6"], errors="raise").between(0,1).all()

    inter_focal = ic[ic["term"] == CFG["interaction"]["focal_term"]]
    assert len(inter_focal) == 6
    assert pd.to_numeric(inter_focal["p_adjust_bh_focal_6"], errors="raise").between(0,1).all()

    if len(vc):
        assert set(vc["role"]) <= {"actor","director","writer"}
        assert set(vc["outcome"]) == {"critic_score","audience_score"}

    assert comp["v011_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v011_ready_roles_respected"] is True
    assert comp["late_starter_cutpoint_modified_after_outcomes"] is False
    assert comp["career_stage_cutpoints_modified_after_outcomes"] is False
    assert comp["strict_2plus_stage_sensitivity_predeclared"] is True
    assert comp["very_late_analysis_conditioned_only_on_v011_support_flag"] is True
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["two_way_cluster_creator_film"] is True
    assert comp["primary_multiple_testing_adjusted"] is True
    assert comp["causal_claims_allowed"] is False
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.2 late-starter-sample, true-career-stage, strict-support, "
        "conditional-very-late, interaction, fixed-effect, clustering, multiplicity, "
        "interpretation-boundary, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
