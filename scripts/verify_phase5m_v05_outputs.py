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

from dmc_thesis.phase5m_v05 import sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5m_peak_volatility_v05.yaml").read_text(encoding="utf-8"))


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k not in {"report_dir", "figure_dir"}}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.5 output {key}: {p}")

    creator = pd.read_csv(paths["tail_creator_stats"], low_memory=False)
    tails = pd.read_csv(paths["tail_tests"])
    asym = pd.read_csv(paths["asymmetry_tests"])
    disp = pd.read_csv(paths["dispersion_tests"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(creator["role"]) == {"actor", "director", "writer"}
    assert set(creator["score_scale"]) == {"raw", "year_z"}
    assert set(creator["tail_definition"]) == {"best1", "top2", "quartile"}
    assert set(tails["tail_side"]) == {"upper", "lower"}

    primary = asym[
        (asym["score_scale"] == "raw")
        & (asym["tail_definition"] == "quartile")
    ]
    assert len(primary) == 6
    assert pd.to_numeric(
        primary["p_adjust_bh_primary_raw_quartile_6"], errors="raise"
    ).between(0,1).all()

    zq = asym[
        (asym["score_scale"] == "year_z")
        & (asym["tail_definition"] == "quartile")
    ]
    assert len(zq) == 6
    assert pd.to_numeric(
        zq["p_adjust_bh_year_z_quartile_6"], errors="raise"
    ).between(0,1).all()

    assert len(disp) == 6
    assert pd.to_numeric(disp["p_adjust_bh_6"], errors="raise").between(0,1).all()

    assert comp["v03_hash_manifest_verified"] is True
    assert comp["v041_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["tail_definitions_frozen_before_v05_execution"] is True
    assert comp["primary_raw_quartile_asymmetry_frozen_before_v05_execution"] is True
    assert comp["year_z_quartile_sensitivity_frozen_before_v05_execution"] is True
    assert comp["fractional_tie_rule_used"] is True
    assert comp["creator_equal_weighting_used"] is True
    assert comp["upper_lower_symmetry_test_explicit"] is True
    assert comp["dispersion_gmd_sensitivity_used"] is True
    assert comp["focal_multiplicity_adjusted"] is True
    assert comp["overlapping_film_dependence_limitation_explicit"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["causal_claim_allowed"] is False
    assert protocol["actor_performance_quality_claim_allowed"] is False

    # Creator-level invariants.
    assert creator["novice_film_share"].between(0,1).all()
    assert creator["upper_novice_share"].between(0,1).all()
    assert creator["lower_novice_share"].between(0,1).all()
    assert (creator["tail_k"] >= 1).all()
    assert (creator["tail_k"] <= creator["n_films"]).all()

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.5 tail-selection, fractional-tie, opportunity-null, "
        "upper/lower asymmetry, year-standardization, dispersion, multiplicity, "
        "non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
