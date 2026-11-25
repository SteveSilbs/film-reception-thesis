from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from dmc_thesis.phase5l_v05 import sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5l_creator_age_v05.yaml").read_text(encoding="utf-8"))

def main():
    paths = {k: ROOT/v for k,v in CFG["outputs"].items() if k!="report_dir"}
    for k,p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing {k}: {p}")

    sc = pd.read_csv(paths["stayer_stage_coefficients"])
    cc = pd.read_csv(paths["career_stage_coefficients"])
    so = pd.read_csv(paths["stayer_omnibus_tests"])
    co = pd.read_csv(paths["career_omnibus_tests"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(sc["term"]) <= {"young","older"}
    assert set(cc["term"]) <= {"early","late"}
    assert len(so)==6 and len(co)==6
    assert set(sc["role"]) == {"actor","director","writer"}
    assert set(cc["role"]) == {"actor","director","writer"}
    assert set(sc["outcome"]) == {"critic_score","audience_score"}
    assert set(cc["outcome"]) == {"critic_score","audience_score"}

    for col in ["p_value","p_adjust_bh_12_tests"]:
        assert pd.to_numeric(sc[col],errors="coerce").dropna().between(0,1).all()
        assert pd.to_numeric(cc[col],errors="coerce").dropna().between(0,1).all()
    assert pd.to_numeric(so["p_adjust_holm_6_models"],errors="coerce").dropna().between(0,1).all()
    assert pd.to_numeric(co["p_adjust_holm_6_models"],errors="coerce").dropna().between(0,1).all()

    assert comp["v01_v02_v03_v04_hashes_verified"] is True
    assert comp["stayer_sample_uses_predeclared_v01_flag"] is True
    assert comp["career_age_uses_v02_frozen_career_age_years"] is True
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["two_way_cluster_creator_film"] is True
    assert comp["multiple_testing_adjusted"] is True
    assert comp["causal_claims_allowed"] is False

    for rel,meta in hashes["files"].items():
        p=ROOT/rel
        assert sha256_file(p)==meta["sha256"]
        assert p.stat().st_size==int(meta["bytes"])

    print("PASS — all Phase 5L v0.5 survivorship, career-age, clustering, multiplicity, non-causal, and hash guardrails verified.")

if __name__=="__main__":
    main()
