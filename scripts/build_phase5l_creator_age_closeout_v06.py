from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"src"
if str(SRC) not in sys.path:
    sys.path.insert(0,str(SRC))

from dmc_thesis.phase5l_v06 import (
    coef_row, effect_magnitude, first_row, sha256_file, sig_bool, verify_hash_manifest
)

CFG=yaml.safe_load((ROOT/"config/phase5l_creator_age_v06.yaml").read_text(encoding="utf-8"))

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n",encoding="utf-8")

def write_csv(path,df):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,lineterminator="\n")

def main():
    inp=CFG["inputs"]; out=CFG["outputs"]
    for k in ["v03_hashes","v04_hashes","v05_hashes"]:
        verify_hash_manifest(ROOT, ROOT/inp[k])

    v03=pd.read_csv(ROOT/inp["v03_stage_coefficients"])
    v03o=pd.read_csv(ROOT/inp["v03_omnibus_tests"])
    v04s=pd.read_csv(ROOT/inp["v04_stage_tests"])
    v04m=pd.read_csv(ROOT/inp["v04_mean_age_tests"])
    v05s=pd.read_csv(ROOT/inp["v05_stayer_coefficients"])
    v05so=pd.read_csv(ROOT/inp["v05_stayer_omnibus"])
    v05c=pd.read_csv(ROOT/inp["v05_career_coefficients"])
    v05co=pd.read_csv(ROOT/inp["v05_career_omnibus"])

    rows=[]
    reg=[]
    alpha=float(CFG["classification"]["alpha"])
    threshold=float(CFG["classification"]["small_effect_sd_threshold"])

    for role in ["actor","director","writer"]:
        for outcome in ["critic_score","audience_score"]:
            y=coef_row(v03,role,outcome,"young")
            o=coef_row(v03,role,outcome,"older")
            yo=first_row(v03o,role=role,outcome=outcome)

            sy=coef_row(v05s,role,outcome,"young")
            so=coef_row(v05s,role,outcome,"older")
            soo=first_row(v05so,role=role,outcome=outcome)

            ce=coef_row(v05c,role,outcome,"early")
            cl=coef_row(v05c,role,outcome,"late")
            co=first_row(v05co,role=role,outcome=outcome)

            py=first_row(v04s,role=role,outcome=outcome,stage="young")
            po=first_row(v04s,role=role,outcome=outcome,stage="older")
            pm=first_row(v04m,role=role,outcome=outcome)

            chrono_y_sig=float(y["p_adjust_bh_primary_family"])<alpha
            chrono_o_sig=float(o["p_adjust_bh_primary_family"])<alpha
            stayer_y_sig=float(sy["p_adjust_bh_12_tests"])<alpha
            stayer_o_sig=float(so["p_adjust_bh_12_tests"])<alpha
            early_sig=float(ce["p_adjust_bh_12_tests"])<alpha
            late_sig=float(cl["p_adjust_bh_12_tests"])<alpha
            personal_y_sig=float(py["p_adjust_bh_12_tests"])<alpha
            personal_o_sig=float(po["p_adjust_bh_12_tests"])<alpha
            mean_age_sig=float(pm["p_adjust_holm_6_tests"])<alpha

            labels=[]
            if chrono_y_sig and float(y["estimate"])>0 and stayer_y_sig and float(sy["estimate"])>0:
                labels.append("clear_chronological_youth_advantage")
            elif not chrono_y_sig and not chrono_o_sig:
                labels.append("no_clear_chronological_stage_signal")

            if early_sig and float(ce["estimate"])>0:
                labels.append("clear_early_career_advantage")
            if personal_y_sig and float(py["observed_mean_excess"])>0 and personal_o_sig and float(po["observed_mean_excess"])<0 and mean_age_sig and float(pm["observed_mean_excess"])<0:
                labels.append("personal_best_earlier_than_opportunity")
            if (not chrono_o_sig) and float(o["estimate"])<0 and abs(float(o["effect_sd_units"]))>=threshold:
                labels.append("suggestive_late_decline_not_multiplicity_robust")
            if bool(float(yo["p_adjust_holm_six_models"])<alpha) and (not chrono_y_sig and not chrono_o_sig):
                labels.append("mixed_or_nonlinear_age_pattern")

            rows.append({
                "role":role,
                "outcome":outcome,
                "v03_young_vs_midlife_points":float(y["estimate"]),
                "v03_young_vs_midlife_sd":float(y["effect_sd_units"]),
                "v03_young_bh_p":float(y["p_adjust_bh_primary_family"]),
                "v03_older_vs_midlife_points":float(o["estimate"]),
                "v03_older_vs_midlife_sd":float(o["effect_sd_units"]),
                "v03_older_bh_p":float(o["p_adjust_bh_primary_family"]),
                "v03_omnibus_holm_p":float(yo["p_adjust_holm_six_models"]),
                "v05_stayer_young_vs_midlife_points":float(sy["estimate"]),
                "v05_stayer_young_bh_p":float(sy["p_adjust_bh_12_tests"]),
                "v05_stayer_older_vs_midlife_points":float(so["estimate"]),
                "v05_stayer_older_bh_p":float(so["p_adjust_bh_12_tests"]),
                "v05_early_vs_middle_points":float(ce["estimate"]),
                "v05_early_vs_middle_sd":float(ce["effect_sd_units"]),
                "v05_early_bh_p":float(ce["p_adjust_bh_12_tests"]),
                "v05_late_vs_middle_points":float(cl["estimate"]),
                "v05_late_bh_p":float(cl["p_adjust_bh_12_tests"]),
                "v04_best_age_shift_years":float(pm["observed_mean_excess"]),
                "v04_best_age_holm_p":float(pm["p_adjust_holm_6_tests"]),
                "v04_young_best_share_excess_pp":100*float(py["observed_mean_excess"]),
                "v04_young_best_bh_p":float(py["p_adjust_bh_12_tests"]),
                "v04_older_best_share_excess_pp":100*float(po["observed_mean_excess"]),
                "v04_older_best_bh_p":float(po["p_adjust_bh_12_tests"]),
                "evidence_labels":"|".join(labels),
            })

            reg.extend([
                {
                    "role":role,"outcome":outcome,"question":"chronological_age_young_vs_midlife",
                    "estimate":float(y["estimate"]),"unit":"score_points","adjusted_p":float(y["p_adjust_bh_primary_family"]),
                    "significant_adjusted":chrono_y_sig,"source_phase":"v0.3",
                },
                {
                    "role":role,"outcome":outcome,"question":"career_age_early_vs_middle",
                    "estimate":float(ce["estimate"]),"unit":"score_points","adjusted_p":float(ce["p_adjust_bh_12_tests"]),
                    "significant_adjusted":early_sig,"source_phase":"v0.5",
                },
                {
                    "role":role,"outcome":outcome,"question":"personal_best_mean_age_shift",
                    "estimate":float(pm["observed_mean_excess"]),"unit":"years","adjusted_p":float(pm["p_adjust_holm_6_tests"]),
                    "significant_adjusted":mean_age_sig,"source_phase":"v0.4",
                },
            ])

    evidence=pd.DataFrame(rows)
    registry=pd.DataFrame(reg)

    role_rows=[]
    for role in ["actor","director","writer"]:
        g=evidence[evidence["role"]==role]
        labels="|".join(g["evidence_labels"].tolist())
        if role=="actor":
            conclusion=(
                "Films associated with actors show a small but multiplicity-robust under-35 advantage versus ages 35-54 "
                "for both critic and audience reception; the signal persists among long-career actors. Early-career "
                "work (0-9 years) is also advantaged versus years 10-19. Personal-best films occur earlier than each "
                "actor's own opportunity distribution predicts. These effects are small and do not establish that "
                "biological youth improves acting ability."
            )
        elif role=="director":
            conclusion=(
                "Directors do not show a robust simple under-35 chronological-age advantage in the fixed-effect stage "
                "models. However, early-career directing shows a critic-score advantage, and personal-best films are "
                "strongly concentrated earlier than opportunity predicts. The evidence therefore favors an early-career/"
                "trajectory interpretation over a simple biological-youth interpretation."
            )
        else:
            conclusion=(
                "Writers do not show a multiplicity-robust simple under-35 chronological-age advantage, while older-age "
                "coefficients suggest decline but do not survive correction. Early-career work shows a critic-score "
                "advantage, and personal-best films are strongly concentrated earlier than opportunity predicts. The "
                "strongest supported interpretation is an early-career/earlier-trajectory concentration of peak reception."
            )
        role_rows.append({"role":role,"conclusion":conclusion,"evidence_labels_combined":labels})
    role_conc=pd.DataFrame(role_rows)

    protocol={
        "version":CFG["version"],
        "phase":"Phase 5L v0.6",
        "status":"FINAL_EVIDENCE_SYNTHESIS",
        "new_hypothesis_tests_run":0,
        "new_models_fit":0,
        "upstream_results_modified":False,
        "primary_synthesis_rule":"Prefer multiplicity-adjusted inferential results and convergence across v0.3, v0.4, and v0.5.",
        "interpretation_guardrail":"Distinguish chronological age from career age; do not infer biological aging when career-stage evidence provides an alternative explanation.",
        "actor_guardrail":"Film reception is not direct acting-performance quality.",
        "causal_claims_allowed":False,
    }
    compliance={
        "version":CFG["version"],
        "v03_v04_v05_hashes_verified":True,
        "new_models_fit":0,
        "new_hypothesis_tests_run":0,
        "upstream_coefficients_reestimated":False,
        "multiplicity_adjusted_results_used":True,
        "chronological_age_and_career_age_kept_distinct":True,
        "causal_claims_allowed":False,
    }

    summary={
        "version":CFG["version"],
        "headline":(
            "Peak reception is disproportionately earlier than creators' own work-opportunity distributions across actors, "
            "directors, and writers. Average chronological-age effects are modest and role-dependent; career-age results "
            "indicate that earlier professional trajectory is a more defensible general explanation than biological youth."
        ),
        "role_conclusions":{r["role"]:r["conclusion"] for _,r in role_conc.iterrows()},
        "new_models_fit":0,
        "new_hypothesis_tests_run":0,
    }

    paths={k:ROOT/v for k,v in out.items() if k not in {"report_dir","figure_dir"}}
    figdir=ROOT/out["figure_dir"]; figdir.mkdir(parents=True,exist_ok=True)
    write_csv(paths["evidence_matrix"],evidence)
    write_csv(paths["role_conclusions"],role_conc)
    write_csv(paths["thesis_results_registry"],registry)
    write_json(paths["protocol"],protocol)
    write_json(paths["compliance"],compliance)
    write_json(paths["summary"],summary)

    # Figure 1: personal-best age shift
    fig1=figdir/"phase5l_v06_personal_best_age_shift.png"
    plot=evidence[["role","outcome","v04_best_age_shift_years"]].copy()
    plot["label"]=plot["role"].str.title()+" / "+plot["outcome"].map({"critic_score":"Critic","audience_score":"Audience"})
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(plot["label"],plot["v04_best_age_shift_years"])
    ax.axvline(0,linewidth=1)
    ax.set_xlabel("Years earlier/later than creator's opportunity-weighted mean age")
    ax.set_title("Personal-best films occur earlier than opportunity predicts")
    fig.tight_layout(); fig.savefig(fig1,dpi=180,bbox_inches="tight"); plt.close(fig)

    # Figure 2: chronological vs career-stage estimates
    fig2=figdir/"phase5l_v06_chronological_vs_career_stage.png"
    comp=evidence.copy()
    labels=comp["role"].str.title()+" / "+comp["outcome"].map({"critic_score":"Critic","audience_score":"Audience"})
    y=range(len(comp))
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.scatter(comp["v03_young_vs_midlife_points"],y,label="Chronological: <35 vs 35-54")
    ax.scatter(comp["v05_early_vs_middle_points"],y,label="Career age: 0-9 vs 10-19 years")
    ax.axvline(0,linewidth=1)
    ax.set_yticks(list(y),labels)
    ax.set_xlabel("Reception difference (score points)")
    ax.set_title("Chronological youth versus early-career reception")
    ax.legend()
    fig.tight_layout(); fig.savefig(fig2,dpi=180,bbox_inches="tight"); plt.close(fig)

    complete=(
        "PASS — Phase 5L v0.6 final creator-age evidence synthesis complete.\n"
        "New models fit: 0\n"
        "New hypothesis tests run: 0\n"
        "Upstream results modified: NO\n"
        "Chronological age and career age kept distinct: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].write_text(complete,encoding="utf-8")

    targets=[
        paths["evidence_matrix"],paths["role_conclusions"],paths["thesis_results_registry"],
        paths["protocol"],paths["compliance"],paths["summary"],paths["reports_complete"],fig1,fig2
    ]
    write_json(paths["hashes"],{
        "version":CFG["version"],
        "files":{str(p.relative_to(ROOT)):{"sha256":sha256_file(p),"bytes":p.stat().st_size} for p in targets}
    })

    print("PASS — Phase 5L v0.6 final creator-age evidence synthesis complete.")
    print("")
    print("HEADLINE:")
    print(summary["headline"])
    print("")
    for _,r in role_conc.iterrows():
        print(f"{r['role'].title()}: {r['conclusion']}")
    print("")
    print("New models fit: 0")
    print("New hypothesis tests run: 0")
    print("Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")

if __name__=="__main__":
    main()
