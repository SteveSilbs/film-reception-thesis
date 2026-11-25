from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"src"
if str(SRC) not in sys.path: sys.path.insert(0,str(SRC))
from dmc_thesis.phase5l_v06 import sha256_file

CFG=yaml.safe_load((ROOT/"config/phase5l_creator_age_v06.yaml").read_text(encoding="utf-8"))

def main():
    paths={k:ROOT/v for k,v in CFG["outputs"].items() if k not in {"report_dir","figure_dir"}}
    for k,p in paths.items():
        if not p.exists(): raise FileNotFoundError(f"Missing {k}: {p}")
    ev=pd.read_csv(paths["evidence_matrix"])
    rc=pd.read_csv(paths["role_conclusions"])
    reg=pd.read_csv(paths["thesis_results_registry"])
    comp=json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes=json.loads(paths["hashes"].read_text(encoding="utf-8"))
    assert len(ev)==6
    assert set(ev["role"])=={"actor","director","writer"}
    assert set(ev["outcome"])=={"critic_score","audience_score"}
    assert len(rc)==3
    assert len(reg)==18
    assert comp["new_models_fit"]==0
    assert comp["new_hypothesis_tests_run"]==0
    assert comp["upstream_coefficients_reestimated"] is False
    assert comp["chronological_age_and_career_age_kept_distinct"] is True
    assert comp["causal_claims_allowed"] is False
    for rel,meta in hashes["files"].items():
        p=ROOT/rel
        assert p.exists()
        assert sha256_file(p)==meta["sha256"]
        assert p.stat().st_size==int(meta["bytes"])
    print("PASS — all Phase 5L v0.6 synthesis, no-new-inference, age/career-age distinction, non-causal, and hash guardrails verified.")

if __name__=="__main__": main()
