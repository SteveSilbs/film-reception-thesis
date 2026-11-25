from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v02 import (
    as_bool,
    bh_adjust,
    fit_fe_design,
    holm_adjust,
    interaction_design,
    sha256_file,
    stage_design,
    verify_hash_manifest,
)

CFG = yaml.safe_load((ROOT / "config/phase5m_late_starter_v02.yaml").read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def creator_stage_counts(df):
    c = (
        df.groupby(["person_id", "role", "true_career_stage"])
        .agg(n_films=("film_key", "nunique"))
        .reset_index()
        .pivot_table(
            index=["person_id", "role"],
            columns="true_career_stage",
            values="n_films",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ["early", "middle", "late"]:
        if col not in c.columns:
            c[col] = 0
    return c


def run_stage_family(base, *, family, roles, outcomes, min_early, min_middle, inf):
    counts = creator_stage_counts(base)
    eligible = counts[(counts["early"] >= min_early) & (counts["middle"] >= min_middle)][
        ["person_id", "role"]
    ].drop_duplicates()

    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []
    for role in roles:
        role_ids = eligible[eligible["role"] == role][["person_id", "role"]]
        rg = base[base["role"] == role].merge(
            role_ids.assign(_eligible=True), on=["person_id", "role"], how="inner"
        )
        for outcome in outcomes:
            g = rg[
                rg[outcome].notna()
                & rg["true_career_stage"].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
            ].copy()

            ncreators = int(g["person_id"].nunique())
            nfilms = int(g["film_key"].nunique())
            if ncreators < int(inf["minimum_creator_clusters"]):
                raise RuntimeError(
                    f"{family} {role}/{outcome} has only {ncreators} creator clusters."
                )
            if nfilms < int(inf["minimum_film_clusters"]):
                raise RuntimeError(
                    f"{family} {role}/{outcome} has only {nfilms} film clusters."
                )

            design = stage_design(g["true_career_stage"])
            coef, diag, _ = fit_fe_design(
                g,
                outcome=outcome,
                design=design,
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            coef.insert(0, "outcome", outcome)
            coef.insert(0, "role", role)
            coef.insert(0, "family", family)
            coef_rows.append(coef)

            omni_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "reference": "middle",
                "n_rows": diag["n_rows"],
                "n_parameters_tested": diag["n_parameters"],
                "wald_statistic": diag["omnibus_statistic"],
                "p_value": diag["omnibus_p_value"],
            })
            diag_rows.append({
                "family": family, "role": role, "outcome": outcome, **diag
            })
            support_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "eligible_creators": ncreators,
                "unique_films": nfilms,
                "person_film_rows": int(len(g)),
                "early_rows": int((g["true_career_stage"] == "early").sum()),
                "middle_rows": int((g["true_career_stage"] == "middle").sum()),
                "late_rows": int((g["true_career_stage"] == "late").sum()),
            })

    return (
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(omni_rows),
        pd.DataFrame(diag_rows),
        pd.DataFrame(support_rows),
    )


def adjust_stage_family(coef, omni, *, alpha):
    coef = coef.copy()
    omni = omni.copy()
    coef["p_adjust_bh_all_stage_terms"] = bh_adjust(coef["p_value"])

    focal_mask = coef["term"].eq("early")
    coef["p_adjust_bh_primary_early_6"] = float("nan")
    coef.loc[focal_mask, "p_adjust_bh_primary_early_6"] = bh_adjust(
        coef.loc[focal_mask, "p_value"]
    )
    coef["significant_primary_fdr05"] = (
        coef["p_adjust_bh_primary_early_6"] < alpha
    )
    omni["p_adjust_holm_6_models"] = holm_adjust(omni["p_value"])
    omni["significant_holm05"] = omni["p_adjust_holm_6_models"] < alpha
    return coef, omni


def run_interactions(base, roles, outcomes, inf):
    counts = creator_stage_counts(base)
    eligible = counts[(counts["early"] >= 1) & (counts["middle"] >= 1)][
        ["person_id", "role"]
    ].drop_duplicates()

    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []
    for role in roles:
        ids = eligible[eligible["role"] == role][["person_id", "role"]]
        rg = base[base["role"] == role].merge(ids, on=["person_id", "role"], how="inner")
        for outcome in outcomes:
            g = rg[
                rg[outcome].notna()
                & rg["true_career_stage"].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
                & rg["late_starter"].notna()
            ].copy()
            ncreators = int(g["person_id"].nunique())
            if ncreators < int(inf["minimum_creator_clusters"]):
                raise RuntimeError(f"interaction {role}/{outcome}: too few creators.")

            design = interaction_design(g["true_career_stage"], g["late_starter"])
            coef, diag, _ = fit_fe_design(
                g,
                outcome=outcome,
                design=design,
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            coef.insert(0, "outcome", outcome)
            coef.insert(0, "role", role)
            coef.insert(0, "family", "late_starter_interaction")
            coef_rows.append(coef)
            omni_rows.append({
                "family": "late_starter_interaction",
                "role": role,
                "outcome": outcome,
                "n_rows": diag["n_rows"],
                "n_parameters_tested": diag["n_parameters"],
                "wald_statistic": diag["omnibus_statistic"],
                "p_value": diag["omnibus_p_value"],
            })
            diag_rows.append({
                "family": "late_starter_interaction",
                "role": role,
                "outcome": outcome,
                **diag,
            })
            support_rows.append({
                "family": "late_starter_interaction",
                "role": role,
                "outcome": outcome,
                "eligible_creators": ncreators,
                "late_starter_creators": int(
                    g.loc[g["late_starter"], "person_id"].nunique()
                ),
                "nonlate_creators": int(
                    g.loc[~g["late_starter"], "person_id"].nunique()
                ),
                "unique_films": int(g["film_key"].nunique()),
                "person_film_rows": int(len(g)),
            })
    return (
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(omni_rows),
        pd.DataFrame(diag_rows),
        pd.DataFrame(support_rows),
    )


def plot_primary(primary_coef, figdir):
    figdir.mkdir(parents=True, exist_ok=True)
    p = primary_coef[primary_coef["term"] == "early"].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    p = p.reset_index(drop=True)
    y = list(range(len(p)))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = p["estimate"].astype(float)
    lo = p["ci95_low"].astype(float)
    hi = p["ci95_high"].astype(float)
    ax.errorbar(x, y, xerr=[x-lo, hi-x], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Early (0–9) minus middle (10–19) career reception points")
    ax.set_title("Late starters (debut age ≥35): true-career-stage contrast")
    fig.tight_layout()
    path = figdir / "phase5m_v02_late_starter_early_vs_middle_forest.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_interactions(inter_coef, figdir):
    p = inter_coef[inter_coef["term"] == "early_x_late_starter"].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    p = p.reset_index(drop=True)
    y = list(range(len(p)))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = p["estimate"].astype(float)
    lo = p["ci95_low"].astype(float)
    hi = p["ci95_high"].astype(float)
    ax.errorbar(x, y, xerr=[x-lo, hi-x], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Late-starter differential in early-vs-middle contrast (points)")
    ax.set_title("Does the early-career contrast differ for late starters?")
    fig.tight_layout()
    path = figdir / "phase5m_v02_late_starter_interaction_forest.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    pri = CFG["primary"]
    inf = CFG["inference"]
    alpha = float(inf["alpha"])

    verify_hash_manifest(ROOT, ROOT / inp["v011_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    true_bridge = pd.read_csv(ROOT / inp["v011_true_career_bridge"], low_memory=False)
    support011 = pd.read_csv(ROOT / inp["v011_late_starter_support"])
    reception = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    required_true = {
        "person_id", "role", "film_key", "release_year", "true_career_stage",
        "debut_age_approx", "debut_age_group", "very_late_starter",
        "primary_support_eligible",
    }
    missing = required_true - set(true_bridge.columns)
    if missing:
        raise KeyError(f"v0.1.1 bridge missing: {sorted(missing)}")

    rec_cols = ["person_id", "role", "film_key", "release_year", "critic_score", "audience_score"]
    missing_rec = set(rec_cols) - set(reception.columns)
    if missing_rec:
        raise KeyError(f"Phase 5L v0.2 bridge missing: {sorted(missing_rec)}")

    rec = reception[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role rows in Phase 5L v0.2 reception bridge.")

    x = true_bridge.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    year_mismatch = (
        pd.to_numeric(x["release_year"], errors="coerce").notna()
        & pd.to_numeric(x["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(x["release_year"], errors="coerce")
            != pd.to_numeric(x["release_year_reception"], errors="coerce")
        )
    )
    if year_mismatch.any():
        raise RuntimeError(f"Release-year mismatch on {int(year_mismatch.sum())} joined rows.")
    x = x.drop(columns=["release_year_reception"])

    for score in ["critic_score", "audience_score"]:
        s = pd.to_numeric(x[score], errors="coerce")
        if not s.dropna().between(0, 100).all():
            raise ValueError(f"{score} outside [0,100].")
        x[score] = s

    x["primary_support_eligible"] = as_bool(x["primary_support_eligible"])
    x["late_starter"] = pd.to_numeric(x["debut_age_approx"], errors="coerce") >= 35
    x["very_late_starter"] = as_bool(x["very_late_starter"])

    ready_roles = support011.loc[
        as_bool(support011["role_specific_primary_falsification_ready"]), "role"
    ].tolist()
    if sorted(ready_roles) != sorted(pri["roles"]):
        raise RuntimeError(
            f"Configured roles {pri['roles']} do not equal v0.1.1 authorized roles {ready_roles}."
        )

    base_supported = x[
        x["primary_support_eligible"]
        & x["true_career_stage"].notna()
        & x["debut_age_group"].notna()
    ].copy()

    primary_base = base_supported[base_supported["late_starter"]].copy()
    pc, po, pdg, ps = run_stage_family(
        primary_base,
        family="late_starter_ge35",
        roles=pri["roles"],
        outcomes=pri["outcomes"],
        min_early=int(pri["minimum_early_stage_films_per_creator"]),
        min_middle=int(pri["minimum_middle_stage_films_per_creator"]),
        inf=inf,
    )
    pc, po = adjust_stage_family(pc, po, alpha=alpha)

    strict = CFG["strict_sensitivity"]
    sc, so, sdg, ss = run_stage_family(
        primary_base,
        family="late_starter_ge35_strict_2plus_each_stage",
        roles=pri["roles"],
        outcomes=pri["outcomes"],
        min_early=int(strict["minimum_early_stage_films_per_creator"]),
        min_middle=int(strict["minimum_middle_stage_films_per_creator"]),
        inf=inf,
    )
    sc, so = adjust_stage_family(sc, so, alpha=alpha)

    # Very-late analysis is conditional on the outcome-blind v0.1.1 readiness flag.
    very_ready_roles = support011.loc[
        as_bool(support011["very_late_sensitivity_ready"]), "role"
    ].tolist()
    if very_ready_roles:
        vb = base_supported[base_supported["very_late_starter"]].copy()
        vc, vo, vdg, vs = run_stage_family(
            vb,
            family="very_late_starter_ge40",
            roles=very_ready_roles,
            outcomes=pri["outcomes"],
            min_early=1,
            min_middle=1,
            inf=inf,
        )
        vc, vo = adjust_stage_family(vc, vo, alpha=alpha)
    else:
        vc = pd.DataFrame(columns=pc.columns)
        vo = pd.DataFrame(columns=po.columns)
        vdg = pd.DataFrame()
        vs = pd.DataFrame()

    ic, io, idg, iss = run_interactions(
        base_supported, pri["roles"], pri["outcomes"], inf
    )
    ic["p_adjust_bh_all_interaction_terms"] = bh_adjust(ic["p_value"])
    focal = ic["term"].eq(CFG["interaction"]["focal_term"])
    ic["p_adjust_bh_focal_6"] = float("nan")
    ic.loc[focal, "p_adjust_bh_focal_6"] = bh_adjust(ic.loc[focal, "p_value"])
    ic["significant_focal_fdr05"] = ic["p_adjust_bh_focal_6"] < alpha
    io["p_adjust_holm_6_models"] = holm_adjust(io["p_value"])
    io["significant_holm05"] = io["p_adjust_holm_6_models"] < alpha

    support_audit = pd.concat(
        [ps, ss, vs, iss], ignore_index=True, sort=False
    )
    diagnostics = pd.concat(
        [pdg, sdg, vdg, idg], ignore_index=True, sort=False
    )

    join_audit = {
        "version": CFG["version"],
        "true_career_bridge_rows": int(len(true_bridge)),
        "joined_rows": int(len(x)),
        "rows_with_critic_score": int(x["critic_score"].notna().sum()),
        "rows_with_audience_score": int(x["audience_score"].notna().sum()),
        "critic_coverage_rate": float(x["critic_score"].notna().mean()),
        "audience_coverage_rate": float(x["audience_score"].notna().mean()),
        "release_year_mismatches": int(year_mismatch.sum()),
        "authorized_primary_roles_from_v011": ready_roles,
        "authorized_very_late_roles_from_v011": very_ready_roles,
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.2",
        "status": "LATE_STARTER_FALSIFICATION_AFTER_OUTCOME_BLIND_FREEZE",
        "primary_question": (
            "Among creators whose reconstructed qualifying movie-role debut occurs at age >=35, "
            "is reception in true-career years 0-9 different from years 10-19?"
        ),
        "primary_estimand": "early_true_career_0_9_minus_middle_true_career_10_19",
        "primary_sample": "v0.1 primary-supported late starters age>=35 with >=1 film in early and middle stage",
        "strict_sensitivity": "same but >=2 films in each early and middle stage",
        "very_late_sensitivity": (
            "age>=40 only for roles whose v0.1.1 outcome-blind support audit pre-authorized it"
        ),
        "secondary_interaction": (
            "early_x_late_starter tests whether the early-vs-middle contrast differs between "
            "debut age>=35 creators and debut age<=34 creators"
        ),
        "fixed_effects": ["creator", "release_year"],
        "covariance": "two-way cluster creator and film",
        "multiplicity": {
            "primary_focal": inf["primary_focal_multiple_testing"],
            "all_stage_terms": inf["all_stage_multiple_testing"],
            "omnibus": inf["omnibus_multiple_testing"],
            "interaction_focal": inf["interaction_focal_multiple_testing"],
        },
        "interpretive_boundary": (
            "A positive early-vs-middle effect among debut-age>=35 creators contradicts a simple "
            "under-35-only youth advantage. It does NOT by itself distinguish continuous biological "
            "aging from career progression because early career also occurs earlier in chronological time within person."
        ),
        "causal_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v011_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v011_ready_roles_respected": True,
        "late_starter_cutpoint_modified_after_outcomes": False,
        "career_stage_cutpoints_modified_after_outcomes": False,
        "strict_2plus_stage_sensitivity_predeclared": True,
        "very_late_analysis_conditioned_only_on_v011_support_flag": True,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "two_way_cluster_creator_film": True,
        "primary_multiple_testing_adjusted": True,
        "simple_under35_falsification_interpretation_only": True,
        "causal_claims_allowed": False,
    }

    models = []
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            pr = pc[(pc["role"] == role) & (pc["outcome"] == outcome) & (pc["term"] == "early")].iloc[0]
            sr = sc[(sc["role"] == role) & (sc["outcome"] == outcome) & (sc["term"] == "early")].iloc[0]
            ir = ic[(ic["role"] == role) & (ic["outcome"] == outcome) & (ic["term"] == "early_x_late_starter")].iloc[0]
            entry = {
                "role": role,
                "outcome": outcome,
                "late_starter_primary": {
                    "estimate_points": float(pr["estimate"]),
                    "ci95": [float(pr["ci95_low"]), float(pr["ci95_high"])],
                    "effect_sd_units": float(pr["effect_sd_units"]),
                    "p_bh_primary_6": float(pr["p_adjust_bh_primary_early_6"]),
                    "significant_fdr05": bool(pr["significant_primary_fdr05"]),
                },
                "strict_2plus_each_stage": {
                    "estimate_points": float(sr["estimate"]),
                    "ci95": [float(sr["ci95_low"]), float(sr["ci95_high"])],
                    "p_bh_primary_6": float(sr["p_adjust_bh_primary_early_6"]),
                    "significant_fdr05": bool(sr["significant_primary_fdr05"]),
                },
                "late_starter_interaction": {
                    "estimate_points": float(ir["estimate"]),
                    "ci95": [float(ir["ci95_low"]), float(ir["ci95_high"])],
                    "p_bh_focal_6": float(ir["p_adjust_bh_focal_6"]),
                    "significant_fdr05": bool(ir["significant_focal_fdr05"]),
                },
            }
            vr = vc[
                (vc["role"] == role)
                & (vc["outcome"] == outcome)
                & (vc["term"] == "early")
            ]
            if len(vr):
                rr = vr.iloc[0]
                entry["very_late_ge40"] = {
                    "estimate_points": float(rr["estimate"]),
                    "ci95": [float(rr["ci95_low"]), float(rr["ci95_high"])],
                    "p_bh_primary": float(rr["p_adjust_bh_primary_early_6"]),
                    "significant_fdr05": bool(rr["significant_primary_fdr05"]),
                }
            else:
                entry["very_late_ge40"] = {"authorized": False}
            models.append(entry)

    summary = {
        "version": CFG["version"],
        "primary_model_count": 6,
        "strict_model_count": 6,
        "very_late_model_count": int(len(vo)),
        "interaction_model_count": 6,
        "models": models,
        "causal_claims_made": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figure_dir"}}
    figdir = ROOT / out["figure_dir"]
    write_csv(paths["primary_coefficients"], pc)
    write_csv(paths["primary_omnibus"], po)
    write_csv(paths["strict_coefficients"], sc)
    write_csv(paths["strict_omnibus"], so)
    write_csv(paths["very_late_coefficients"], vc)
    write_csv(paths["very_late_omnibus"], vo)
    write_csv(paths["interaction_coefficients"], ic)
    write_csv(paths["interaction_omnibus"], io)
    write_csv(paths["support_audit"], support_audit)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    fig1 = plot_primary(pc, figdir)
    fig2 = plot_interactions(ic, figdir)

    complete = (
        "PASS — Phase 5M v0.2 late-starter true-career falsification complete.\n"
        "Primary role/outcome models: 6\n"
        "Strict >=2 films/stage models: 6\n"
        f"Very-late conditional models: {len(vo)}\n"
        "Late-starter interaction models: 6\n"
        "Creator fixed effects: YES\n"
        "Release-year fixed effects: YES\n"
        "Two-way clustered SEs: YES\n"
        "Primary multiplicity adjustment: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["primary_coefficients"], paths["primary_omnibus"],
        paths["strict_coefficients"], paths["strict_omnibus"],
        paths["very_late_coefficients"], paths["very_late_omnibus"],
        paths["interaction_coefficients"], paths["interaction_omnibus"],
        paths["support_audit"], paths["model_diagnostics"], paths["join_audit"],
        paths["protocol"], paths["compliance"], paths["summary"],
        paths["reports_complete"], fig1, fig2,
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in hash_targets
        },
    })

    print("PASS — Phase 5M v0.2 late-starter true-career falsification complete.")
    print("")
    print("PRIMARY: debut age >=35, true-career early (0-9) vs middle (10-19)")
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            r = pc[
                (pc["role"] == role)
                & (pc["outcome"] == outcome)
                & (pc["term"] == "early")
            ].iloc[0]
            print(
                f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_primary_early_6']:.6g}; "
                f"SD={r['effect_sd_units']:+.3f}"
            )
    print("")
    print("STRICT SENSITIVITY: >=2 films in early and >=2 films in middle")
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            r = sc[
                (sc["role"] == role)
                & (sc["outcome"] == outcome)
                & (sc["term"] == "early")
            ].iloc[0]
            print(
                f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_primary_early_6']:.6g}"
            )

    if len(vc):
        print("")
        print("VERY-LATE SENSITIVITY: debut age >=40 (only pre-authorized roles)")
        for role in very_ready_roles:
            for outcome in pri["outcomes"]:
                r = vc[
                    (vc["role"] == role)
                    & (vc["outcome"] == outcome)
                    & (vc["term"] == "early")
                ].iloc[0]
                print(
                    f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                    f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                    f"BH p={r['p_adjust_bh_primary_early_6']:.6g}"
                )

    print("")
    print("INTERACTION: differential early-vs-middle contrast for late vs nonlate starters")
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            r = ic[
                (ic["role"] == role)
                & (ic["outcome"] == outcome)
                & (ic["term"] == "early_x_late_starter")
            ].iloc[0]
            print(
                f"{role.title()} / {outcome}: interaction {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_focal_6']:.6g}"
            )

    print("")
    print("Interpretation boundary: this falsifies only a simple under-35-only youth law;")
    print("it does not by itself separate continuous biological aging from career progression.")
    print("Causal claims made: 0")
    print(f"Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
