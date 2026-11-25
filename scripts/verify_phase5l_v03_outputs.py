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

from dmc_thesis.phase5l_v03 import sha256_file

CFG = yaml.safe_load((ROOT / "config" / "phase5l_creator_age_v03.yaml").read_text(encoding="utf-8"))


def main() -> None:
    out = CFG["outputs"]
    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing Phase 5L v0.3 output {key}: {path}")

    band = pd.read_csv(paths["band_coefficients"])
    stage = pd.read_csv(paths["stage_coefficients"])
    omnibus = pd.read_csv(paths["omnibus_tests"])
    diag = pd.read_csv(paths["model_diagnostics"])
    compliance = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(band["role"]) == {"actor", "director", "writer"}
    assert set(stage["role"]) == {"actor", "director", "writer"}
    assert set(band["outcome"]) == {"critic_score", "audience_score"}
    assert set(stage["outcome"]) == {"critic_score", "audience_score"}
    assert set(stage["term"]) <= {"young", "older"}
    assert set(band["reference"]) == {"40-44"}
    assert set(stage["reference"]) == {"midlife"}
    assert len(omnibus) == 6
    assert (diag["n_creator_clusters"] >= CFG["inference"]["minimum_creator_clusters"]).all()
    assert (diag["n_film_clusters"] >= CFG["inference"]["minimum_film_clusters"]).all()

    for col in ["p_value", "p_adjust_bh_primary_family"]:
        assert pd.to_numeric(band[col], errors="coerce").dropna().between(0, 1).all()
        assert pd.to_numeric(stage[col], errors="coerce").dropna().between(0, 1).all()
    assert pd.to_numeric(omnibus["p_adjust_holm_six_models"], errors="coerce").dropna().between(0, 1).all()

    assert compliance["creator_fixed_effects"] is True
    assert compliance["release_year_fixed_effects"] is True
    assert compliance["two_way_cluster_creator_film"] is True
    assert compliance["naive_linear_age_coefficient_estimated"] is False
    assert compliance["multiple_testing_adjusted"] is True
    assert compliance["causal_claims_allowed"] is False
    assert protocol["causal_age_effect_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        if sha256_file(p) != meta["sha256"]:
            raise AssertionError(f"Hash mismatch: {rel}")
        if p.stat().st_size != int(meta["bytes"]):
            raise AssertionError(f"Byte-size mismatch: {rel}")

    print("PASS — all Phase 5L v0.3 fixed-effect, clustering, reference-category, multiplicity, no-linear-age, non-causal, and hash guardrails verified.")


if __name__ == "__main__":
    main()
