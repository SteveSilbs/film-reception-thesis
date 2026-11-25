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

from dmc_thesis.phase5l_v04 import sha256_file

CFG = yaml.safe_load((ROOT / "config" / "phase5l_creator_age_v04.yaml").read_text(encoding="utf-8"))


def main() -> None:
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing Phase 5L v0.4 output {key}: {path}")

    reg = pd.read_csv(paths["creator_best_registry"], low_memory=False)
    stage = pd.read_csv(paths["stage_tests"])
    mean_age = pd.read_csv(paths["mean_age_tests"])
    support = pd.read_csv(paths["support_audit"])
    compliance = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(reg["role"]) == {"actor", "director", "writer"}
    assert set(reg["outcome"]) == {"critic_score", "audience_score"}
    assert len(stage) == 12
    assert len(mean_age) == 6
    assert set(stage["stage"]) == {"young", "older"}
    assert (pd.to_numeric(reg["n_films"]) >= CFG["primary"]["minimum_valid_films"]).all()
    assert (pd.to_numeric(reg["n_age_bands"]) >= CFG["primary"]["minimum_distinct_age_bands"]).all()

    for st in ("young", "midlife", "older"):
        obs = pd.to_numeric(reg[f"{st}_best_share"])
        exp = pd.to_numeric(reg[f"{st}_film_share"])
        assert obs.between(0, 1).all()
        assert exp.between(0, 1).all()

    best_sum = reg[["young_best_share","midlife_best_share","older_best_share"]].sum(axis=1)
    film_sum = reg[["young_film_share","midlife_film_share","older_film_share"]].sum(axis=1)
    assert ((best_sum - 1).abs() < 1e-10).all()
    assert ((film_sum - 1).abs() < 1e-10).all()

    assert pd.to_numeric(stage["p_adjust_bh_12_tests"], errors="coerce").dropna().between(0,1).all()
    assert pd.to_numeric(mean_age["p_adjust_holm_6_tests"], errors="coerce").dropna().between(0,1).all()

    assert compliance["ties_resolved_by_earliest_age"] is False
    assert compliance["ties_fractionally_weighted"] is True
    assert compliance["within_creator_opportunity_adjustment"] is True
    assert compliance["creator_equal_weighting"] is True
    assert compliance["multiple_testing_adjusted"] is True
    assert compliance["causal_claims_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        if sha256_file(p) != meta["sha256"]:
            raise AssertionError(f"Hash mismatch: {rel}")
        if p.stat().st_size != int(meta["bytes"]):
            raise AssertionError(f"Byte-size mismatch: {rel}")

    print("PASS — all Phase 5L v0.4 personal-best tie, opportunity-null, support, multiplicity, non-causal, and hash guardrails verified.")


if __name__ == "__main__":
    main()
