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

from dmc_thesis.phase5l_v05 import (
    bh_adjust,
    career_stage,
    chronological_stage,
    fit_two_way_fe_stage,
    holm_adjust,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load((ROOT / "config/phase5l_creator_age_v05.yaml").read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def as_bool(s):
    return s.astype(str).str.casefold().map({"true":True,"false":False}).fillna(False)


def run_family(analysis, roles, outcomes, *, stage_col, categories, reference, family, inf):
    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []
    for role in roles:
        rg = analysis[analysis["role"] == role]
        for outcome in outcomes:
            g = rg[
                rg[outcome].notna()
                & rg[stage_col].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
            ].copy()
            support_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "n_rows": int(len(g)),
                "n_creators": int(g["person_id"].nunique()),
                "n_films": int(g["film_key"].nunique()),
                "stage_counts": json.dumps(g[stage_col].value_counts().to_dict(), sort_keys=True),
            })
            if g["person_id"].nunique() < int(inf["minimum_creator_clusters"]):
                raise RuntimeError(f"Too few creators for {family} {role}/{outcome}")
            if g["film_key"].nunique() < int(inf["minimum_film_clusters"]):
                raise RuntimeError(f"Too few films for {family} {role}/{outcome}")

            c, d = fit_two_way_fe_stage(
                g,
                outcome=outcome,
                stage_col=stage_col,
                categories=categories,
                reference=reference,
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            c.insert(0, "outcome", outcome)
            c.insert(0, "role", role)
            c.insert(0, "family", family)
            coef_rows.append(c)

            omni_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "reference": reference,
                "n_rows": d["n_rows"],
                "n_parameters_tested": d["n_parameters"],
                "wald_statistic": d["omnibus_statistic"],
                "p_value": d["omnibus_p_value"],
            })
            diag_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                **d,
            })

    coef = pd.concat(coef_rows, ignore_index=True)
    omni = pd.DataFrame(omni_rows)
    diag = pd.DataFrame(diag_rows)
    support = pd.DataFrame(support_rows)
    return coef, omni, diag, support


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    inf = CFG["inference"]

    for key in ["v01_hashes","v02_hashes","v03_hashes","v04_hashes"]:
        verify_hash_manifest(ROOT, ROOT / inp[key])

    bridge = pd.read_csv(ROOT / inp["v02_bridge"], low_memory=False)
    support = pd.read_csv(ROOT / inp["v01_creator_support"], low_memory=False)

    bridge["chronological_stage"] = bridge["age_band"].map(chronological_stage)
    bridge["career_stage"] = bridge["career_age_years"].map(career_stage)

    primary_ids = support[as_bool(support["primary_support_eligible"])][["person_id","role"]].drop_duplicates()
    stayer_ids = support[as_bool(support["stayer_support_eligible"])][["person_id","role"]].drop_duplicates()

    p = bridge.merge(primary_ids.assign(_keep=True), on=["person_id","role"], how="left")
    p = p[p["_keep"] == True].copy()
    s = bridge.merge(stayer_ids.assign(_keep=True), on=["person_id","role"], how="left")
    s = s[s["_keep"] == True].copy()

    surv = CFG["survivorship_sensitivity"]
    car = CFG["career_age_sensitivity"]

    stayer_coef, stayer_omni, stayer_diag, stayer_support = run_family(
        s, surv["roles"], surv["outcomes"],
        stage_col="chronological_stage",
        categories=["young","midlife","older"],
        reference=surv["stage_reference"],
        family="stayer_chronological_age",
        inf=inf,
    )
    career_coef, career_omni, career_diag, career_support = run_family(
        p, car["roles"], car["outcomes"],
        stage_col="career_stage",
        categories=["early","middle","late"],
        reference=car["stage_reference"],
        family="career_age",
        inf=inf,
    )

    stayer_coef["p_adjust_bh_12_tests"] = bh_adjust(stayer_coef["p_value"])
    career_coef["p_adjust_bh_12_tests"] = bh_adjust(career_coef["p_value"])
    stayer_omni["p_adjust_holm_6_models"] = holm_adjust(stayer_omni["p_value"])
    career_omni["p_adjust_holm_6_models"] = holm_adjust(career_omni["p_value"])

    alpha = float(inf["alpha"])
    stayer_coef["significant_fdr05"] = stayer_coef["p_adjust_bh_12_tests"] < alpha
    career_coef["significant_fdr05"] = career_coef["p_adjust_bh_12_tests"] < alpha
    stayer_omni["significant_holm05"] = stayer_omni["p_adjust_holm_6_models"] < alpha
    career_omni["significant_holm05"] = career_omni["p_adjust_holm_6_models"] < alpha

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5L v0.5",
        "status": "SURVIVORSHIP_AND_CAREER_AGE_SENSITIVITY",
        "survivorship_sample": "v0.1 stayer-supported creators only",
        "survivorship_stage_definition": {"young":"<35","midlife":"35-54","older":"55+"},
        "career_age_stage_definition": {"early":"0-9 years","middle":"10-19 years","late":"20+ years"},
        "fixed_effects": ["creator","release_year"],
        "covariance": "two-way cluster creator and film",
        "causal_claims_allowed": False,
        "next_stage": "integrate_v03_v04_v05_into_final_creator_age_conclusion",
    }
    compliance = {
        "version": CFG["version"],
        "v01_v02_v03_v04_hashes_verified": True,
        "v01_support_rules_modified": False,
        "stayer_sample_uses_predeclared_v01_flag": True,
        "career_age_uses_v02_frozen_career_age_years": True,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "two_way_cluster_creator_film": True,
        "multiple_testing_adjusted": True,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "stayer_models": 6,
        "career_age_models": 6,
        "stayer_significant_coefficients_fdr05": int(stayer_coef["significant_fdr05"].sum()),
        "career_age_significant_coefficients_fdr05": int(career_coef["significant_fdr05"].sum()),
        "stayer_significant_omnibus_holm05": int(stayer_omni["significant_holm05"].sum()),
        "career_age_significant_omnibus_holm05": int(career_omni["significant_holm05"].sum()),
        "causal_claims_made": 0,
    }

    paths = {k: ROOT / v for k,v in out.items() if k != "report_dir"}
    write_csv(paths["stayer_stage_coefficients"], stayer_coef)
    write_csv(paths["stayer_omnibus_tests"], stayer_omni)
    write_csv(paths["career_stage_coefficients"], career_coef)
    write_csv(paths["career_omnibus_tests"], career_omni)
    write_csv(paths["model_diagnostics"], pd.concat([stayer_diag, career_diag], ignore_index=True))
    write_csv(paths["support_audit"], pd.concat([stayer_support, career_support], ignore_index=True))
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5L v0.5 survivorship and career-age sensitivity complete.\n"
        "Stayer chronological-age models: 6\n"
        "Career-age models: 6\n"
        "Creator fixed effects: YES\n"
        "Release-year fixed effects: YES\n"
        "Two-way clustered SEs: YES\n"
        "Multiple-testing adjustment: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["stayer_stage_coefficients"], paths["stayer_omnibus_tests"],
        paths["career_stage_coefficients"], paths["career_omnibus_tests"],
        paths["model_diagnostics"], paths["support_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"]
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in targets
        }
    })

    print("PASS — Phase 5L v0.5 survivorship and career-age sensitivity complete.")
    print("")
    print("SURVIVORSHIP SENSITIVITY — long-career creators only")
    for role in surv["roles"]:
        for outcome in surv["outcomes"]:
            o = stayer_omni[(stayer_omni["role"]==role)&(stayer_omni["outcome"]==outcome)].iloc[0]
            print(f"{role.title()} / {outcome}: omnibus Holm p={o['p_adjust_holm_6_models']:.6g}")
            c = stayer_coef[(stayer_coef["role"]==role)&(stayer_coef["outcome"]==outcome)]
            for _,r in c.iterrows():
                print(
                    f"  {r['term']} vs midlife: {r['estimate']:+.3f} points "
                    f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                    f"BH p={r['p_adjust_bh_12_tests']:.6g}; SD={r['effect_sd_units']:+.3f}"
                )
    print("")
    print("CAREER-AGE SENSITIVITY — years since first observed role-specific film")
    for role in car["roles"]:
        for outcome in car["outcomes"]:
            o = career_omni[(career_omni["role"]==role)&(career_omni["outcome"]==outcome)].iloc[0]
            print(f"{role.title()} / {outcome}: omnibus Holm p={o['p_adjust_holm_6_models']:.6g}")
            c = career_coef[(career_coef["role"]==role)&(career_coef["outcome"]==outcome)]
            for _,r in c.iterrows():
                print(
                    f"  {r['term']} vs middle: {r['estimate']:+.3f} points "
                    f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                    f"BH p={r['p_adjust_bh_12_tests']:.6g}; SD={r['effect_sd_units']:+.3f}"
                )
    print("")
    print("Causal claims made: 0")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
