from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd, yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from dmc_thesis.phase5m_v19 import sha256_file, verify_manifest

CFG=yaml.safe_load((ROOT/"config/phase5m_closeout_v19.yaml").read_text(encoding="utf-8"))

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n",encoding="utf-8")

def main():
    inp=CFG["inputs"]; out=CFG["outputs"]
    verified=[]
    for k in ["v18_hashes","v16_hashes","v14_hashes","v10_hashes"]:
        for rel,sha,nbytes in verify_manifest(ROOT, ROOT/inp[k]):
            verified.append({"manifest":inp[k],"file":rel,"sha256":sha,"bytes":nbytes})
    v18=pd.read_csv(ROOT/inp["v18_focal"])

    rows=[]
    for _,r in v18.iterrows():
        if r["comparison"]=="base_core_vs_core":
            rows.append({
                "phase":"5M v1.8","analysis":"core_project_mix","role":r["role"],"outcome":r["outcome"],
                "base_estimate":float(r["base__estimate"]),"adjusted_estimate":float(r["core__estimate"]),
                "adjusted_ci95_low":float(r["core__ci95_low"]),"adjusted_ci95_high":float(r["core__ci95_high"]),
                "adjusted_bh_p":float(r["core__p_adjust_bh_novice"]),
                "descriptive_attenuation_percent":float(r["attenuation_percent_vs_base"])
            })
        elif r["comparison"]=="base_extended_vs_extended":
            rows.append({
                "phase":"5M v1.8","analysis":"extended_project_mix","role":r["role"],"outcome":r["outcome"],
                "base_estimate":float(r["base__estimate"]),"adjusted_estimate":float(r["extended__estimate"]),
                "adjusted_ci95_low":float(r["extended__ci95_low"]),"adjusted_ci95_high":float(r["extended__ci95_high"]),
                "adjusted_bh_p":float(r["extended__p_adjust_bh_novice"]),
                "descriptive_attenuation_percent":float(r["attenuation_percent_vs_base"])
            })
    registry=pd.DataFrame(rows)

    claims=pd.DataFrame([
        ["M1","Reception-dependent selective continuation exists.","SUPPORTED",
         "Phase 5M v1.0: all six primary role/outcome associations survived FDR.","Association, not causal effect."],
        ["M2","Measured one-step selective continuation materially explains the novice-stage reception pattern.","NOT_SUPPORTED",
         "Phase 5M v1.4 bounded-logistic IPCW had stable weights and minimal coefficient movement.","Does not rule out unmeasured/cumulative survivorship."],
        ["M3","Administrative career-window truncation fully explains the pattern.","NOT_SUPPORTED",
         "Phase 5M v1.6 retained positive mature-window estimates and stronger broader post-1970 evidence.","Strict mature-window confirmatory strength was role-sensitive."],
        ["M4","Observed project mix explains away the novice-stage reception association.","CONTRADICTED_BY_SENSITIVITY",
         "Phase 5M v1.8: all 6/6 core and 6/6 extended adjusted novice coefficients survived BH and every adjusted estimate exceeded its same-sample base.","Not causal mediation; controls may be endogenous."],
        ["M5","A universal biological-youth law explains creator reception trajectories.","NOT_SUPPORTED",
         "Chronological-age effects were modest/role-dependent and professional clocks carried important signal.","No causal age/experience effect identified."],
    ],columns=["claim_id","claim","status","basis","boundary"])

    limitations=pd.DataFrame([
        ["L1","Observational design","No causal effect of age or experience identified."],
        ["L2","Actor source uses IMDb title.principals","Not exhaustive acting employment."],
        ["L3","RT film scores are film reception","Do not interpret actor results as acting quality."],
        ["L4","Budget unavailable","Budget-related project selection remains unmeasured."],
        ["L5","Validated franchise/sequel status unavailable","Franchise composition remains unmeasured."],
        ["L6","Collaborator quality, marketing, release scale incompletely measured","Residual project composition may remain."],
        ["L7","IPCW is one-step lagged, not cumulative MSM","Longitudinal selection may remain."],
        ["L8","Mature-window restriction costs precision","Nonsignificance is not evidence of no association."],
    ],columns=["limitation_id","limitation","consequence"])

    outp={k:ROOT/v for k,v in out.items()}
    registry.to_csv(outp["registry"],index=False)
    claims.to_csv(outp["claims"],index=False)
    limitations.to_csv(outp["limitations"],index=False)

    compliance={
        "version":CFG["version"],"required_upstream_hashes_verified":True,
        "new_models_fit":0,"new_significance_tests":0,
        "v18_project_mix_same_sample_result_preserved":True,
        "causal_claims_allowed":False,"mediation_claims_allowed":False
    }
    summary={
        "version":CFG["version"],
        "upstream_files_verified":len(verified),
        "registry_rows":len(registry),
        "claims_rows":len(claims),
        "limitations_rows":len(limitations),
        "new_models_fit":0,"new_significance_tests":0,
        "headline":"Earlier professional-stage film reception remains a robust but role-sensitive observational pattern; measured project mix does not explain it away and instead produces a consistent statistical amplification pattern."
    }
    write_json(outp["compliance"],compliance); write_json(outp["summary"],summary)
    outp["reports_complete"].write_text(
        "PASS — Phase 5M v1.9 synthesis/closeout complete.\n"
        f"Upstream hashed files verified: {len(verified)}\n"
        f"Results registry rows: {len(registry)}\n"
        "New models fit: 0\nNew significance tests created: 0\nCausal claims made: 0\n",
        encoding="utf-8"
    )
    hash_targets=[outp["registry"],outp["claims"],outp["limitations"],outp["compliance"],outp["summary"],outp["reports_complete"]]
    write_json(outp["hashes"],{"version":CFG["version"],"files":{
        str(p.relative_to(ROOT)):{"sha256":sha256_file(p),"bytes":p.stat().st_size} for p in hash_targets
    }})
    print("PASS — Phase 5M v1.9 synthesis/closeout complete.")
    print(f"Upstream hashed files verified: {len(verified)}")
    print(f"Results registry rows: {len(registry)}")
    print("New models fit: 0")
    print("New significance tests created: 0")
    print("Causal claims made: 0")
    print("Recommendation: close Phase 5M internally; any further empirical work should be a separate new-data/external-replication phase.")

if __name__=="__main__":
    main()
