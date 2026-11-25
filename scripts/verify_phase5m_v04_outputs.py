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

from dmc_thesis.phase5m_v04 import sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5m_experience_cross_clock_v04.yaml").read_text(encoding="utf-8"))


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k not in {"report_dir", "figure_dir"}}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.4.1 output {key}: {p}")

    pc = pd.read_csv(paths["primary_coefficients"])
    jc = pd.read_csv(paths["joint_coefficients"])
    lc = pd.read_csv(paths["late_starter_coefficients"])
    locc = pd.read_csv(paths["local_coefficients"])
    diag = pd.read_csv(paths["model_diagnostics"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(pc["role"]) == {"actor", "director", "writer"}
    assert set(pc["outcome"]) == {"critic_score", "audience_score"}
    assert len(pc[pc["term"] == "novice"]) == 6
    assert len(jc[jc["term"] == "novice"]) == 6
    assert len(jc[jc["term"] == "career__early"]) == 6

    assert set(lc["role"]) <= {"actor", "director", "writer"}
    assert set(locc["role"]) <= {"actor", "director", "writer"}

    for df, pcol in [
        (pc, "p_adjust_bh_primary_novice_6"),
        (jc, "p_adjust_bh_joint_novice_6"),
        (lc, "p_adjust_bh_late_novice"),
        (locc, "p_adjust_bh_local_novice"),
    ]:
        if len(df):
            vals = pd.to_numeric(df.loc[df["term"] == "novice", pcol], errors="raise")
            assert vals.between(0, 1).all()

    career_p = pd.to_numeric(
        jc.loc[jc["term"] == "career__early", "p_adjust_bh_joint_career_early_6"],
        errors="raise",
    )
    assert career_p.between(0, 1).all()

    assert (pd.to_numeric(diag["design_rank"]) == pd.to_numeric(diag["design_columns_retained"])).all()

    assert comp["v03_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v03_primary_authorization_respected"] is True
    assert comp["v03_late_starter_authorization_respected"] is True
    assert comp["v03_local_same_age_band_authorization_respected"] is True
    assert comp["experience_cutpoints_modified_after_outcomes"] is False
    assert comp["chronological_age_band_adjustment_modified_after_outcomes"] is False
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["two_way_cluster_creator_film"] is True
    assert comp["local_creator_age_band_absorption_used"] is True
    assert comp["focal_multiple_testing_adjusted"] is True
    assert comp["direct_clock_superiority_claim_allowed"] is False
    assert comp["causal_claims_allowed"] is False

    assert protocol["direct_clock_superiority_claim_authorized"] is False
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.4.1 experience-stage, chronological-age adjustment, "
        "joint-cross-clock, late-starter, same-age-band local, rank, clustering, "
        "multiplicity, interpretation-boundary, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
