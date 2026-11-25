from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd, yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from dmc_thesis.phase5m_v19 import sha256_file
CFG=yaml.safe_load((ROOT/"config/phase5m_closeout_v19.yaml").read_text(encoding="utf-8"))

def main():
    out={k:ROOT/v for k,v in CFG["outputs"].items()}
    for p in out.values():
        if not p.exists(): raise FileNotFoundError(p)
    reg=pd.read_csv(out["registry"]); claims=pd.read_csv(out["claims"]); lim=pd.read_csv(out["limitations"])
    comp=json.loads(out["compliance"].read_text(encoding="utf-8"))
    hashes=json.loads(out["hashes"].read_text(encoding="utf-8"))
    assert len(reg)==12
    assert {"core_project_mix","extended_project_mix"}==set(reg["analysis"])
    assert (reg["adjusted_estimate"]>reg["base_estimate"]).all()
    assert (reg["adjusted_bh_p"]<0.05).all()
    assert len(claims)>=5 and len(lim)>=5
    assert comp["required_upstream_hashes_verified"] is True
    assert comp["new_models_fit"]==0 and comp["new_significance_tests"]==0
    assert comp["causal_claims_allowed"] is False
    for rel,meta in hashes["files"].items():
        p=ROOT/rel
        assert sha256_file(p)==meta["sha256"]
        assert p.stat().st_size==int(meta["bytes"])
    print("PASS — all Phase 5M v1.9 upstream-hash, v1.8-synthesis, no-new-model, no-new-test, non-causal, and closeout hash guardrails verified.")

if __name__=="__main__":
    main()
