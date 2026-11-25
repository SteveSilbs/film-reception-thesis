from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v10 import (
    AGE_BANDS,
    as_bool,
    bh_adjust,
    category_dummies,
    fit_absorbed_lpm,
    holm_adjust,
    linear_combination,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_continuation_inference_v10.yaml").read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def base_experience_design(g, reception_col):
    exp = category_dummies(
        g["experience_stage"],
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    rec = pd.DataFrame(
        {"reception_z": pd.to_numeric(g[reception_col], errors="raise").astype(float)},
        index=g.index,
    )
    return pd.concat([rec, exp], axis=1)


def age_adjusted_design(g, reception_col):
    base = base_experience_design(g, reception_col)
    age = category_dummies(
        g["age_band"],
        categories=AGE_BANDS,
        reference="40-44",
        prefix="ageband__",
    )
    return pd.concat([base, age], axis=1)


def career_adjusted_design(g, reception_col):
    base = base_experience_design(g, reception_col)
    car = category_dummies(
        g["true_career_stage"],
        categories=["early", "middle", "late"],
        reference="middle",
        prefix="career__",
    )
    return pd.concat([base, car], axis=1)


def interaction_design(g, reception_col):
    rec = pd.to_numeric(g[reception_col], errors="raise").astype(float)
    novice = g["experience_stage"].eq("novice").astype(float)
    veteran = g["experience_stage"].eq("veteran").astype(float)
    return pd.DataFrame({
        "reception_z": rec,
        "novice": novice,
        "veteran": veteran,
        "reception_x_novice": rec * novice,
        "reception_x_veteran": rec * veteran,
    }, index=g.index)


def run_family(
    base,
    *,
    family,
    continuation_outcome,
    roles,
    reception_cols,
    design_builder,
    target_terms,
    inf,
):
    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []
    model_extras = {}

    for role in roles:
        for reception_col in reception_cols:
            g = base[
                (base["role"] == role)
                & base[continuation_outcome].notna()
                & base[reception_col].notna()
                & base["experience_stage"].notna()
                & base["release_year"].notna()
                & base["film_key"].notna()
            ].copy()

            design = design_builder(g, reception_col)
            coef, diag, cov, kept = fit_absorbed_lpm(
                g,
                outcome=continuation_outcome,
                design=design,
                target_terms=target_terms,
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )

            if diag["n_creator_clusters"] < int(inf["minimum_creator_clusters"]):
                raise RuntimeError(f"{family} {role}/{reception_col}: too few creator clusters.")
            if diag["n_film_clusters"] < int(inf["minimum_film_clusters"]):
                raise RuntimeError(f"{family} {role}/{reception_col}: too few film clusters.")

            coef.insert(0, "reception_source", reception_col)
            coef.insert(0, "role", role)
            coef.insert(0, "family", family)
            coef_rows.append(coef)

            omni_rows.append({
                "family": family,
                "role": role,
                "reception_source": reception_col,
                "continuation_outcome": continuation_outcome,
                "target_terms": "|".join(target_terms),
                "wald_statistic": diag["target_omnibus_statistic"],
                "p_value": diag["target_omnibus_p_value"],
                "n_rows": diag["n_rows"],
                "n_creator_clusters": diag["n_creator_clusters"],
                "n_film_clusters": diag["n_film_clusters"],
            })
            diag_rows.append({
                "family": family,
                "role": role,
                "reception_source": reception_col,
                "continuation_outcome": continuation_outcome,
                **diag,
            })
            support_rows.append({
                "family": family,
                "role": role,
                "reception_source": reception_col,
                "continuation_outcome": continuation_outcome,
                "n_rows": diag["n_rows"],
                "creator_clusters": diag["n_creator_clusters"],
                "film_clusters": diag["n_film_clusters"],
                "events": diag["events"],
                "nonevents": diag["nonevents"],
                "event_rate": diag["event_rate"],
                "within_creator_switchers": diag["within_creator_switchers"],
            })
            model_extras[(family, role, reception_col)] = {
                "coef": coef,
                "cov": cov,
                "kept": kept,
            }

    return (
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(omni_rows),
        pd.DataFrame(diag_rows),
        pd.DataFrame(support_rows),
        model_extras,
    )


def adjust_focal_family(coef, omni, focal_term="reception_z"):
    coef = coef.copy()
    omni = omni.copy()
    mask = coef["term"].eq(focal_term)
    coef["p_adjust_bh_focal_6"] = np.nan
    coef.loc[mask, "p_adjust_bh_focal_6"] = bh_adjust(coef.loc[mask, "p_value"])
    coef["significant_focal_bh05"] = coef["p_adjust_bh_focal_6"] < 0.05
    omni["p_adjust_holm_6"] = holm_adjust(omni["p_value"])
    omni["significant_holm05"] = omni["p_adjust_holm_6"] < 0.05
    return coef, omni


def plot_focal(coef, title, path):
    p = coef[coef["term"] == "reception_z"].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["reception_source"].map({
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
    )
    p = p.reset_index(drop=True)
    y = np.arange(len(p))
    center = p["estimate_percentage_points"].to_numpy(float)
    lo = p["ci95_low_percentage_points"].to_numpy(float)
    hi = p["ci95_high_percentage_points"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(center, y, xerr=[center-lo, hi-center], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Δ continuation probability per +1 SD reception (percentage points)")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    scope = CFG["scope"]
    inf = CFG["inference"]

    verify_hash_manifest(ROOT, ROOT / inp["v09_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    cont = pd.read_csv(ROOT / inp["v09_continuation_bridge"], low_memory=False)
    support09 = pd.read_csv(ROOT / inp["v09_support_audit"])
    rec = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    authorized = support09.loc[
        (support09["horizon_years"] == 5)
        & as_bool(support09["future_reception_continuation_model_ready"]),
        "role",
    ].tolist()
    if sorted(authorized) != sorted(scope["roles"]):
        raise RuntimeError(
            f"Configured roles {scope['roles']} differ from v0.9-authorized roles {authorized}."
        )

    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        *scope["reception_predictors"].keys(),
    ]
    missing = set(rec_cols) - set(rec.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.2 bridge missing: {sorted(missing)}")

    rec = rec[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role keys in reception bridge.")

    x = cont.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    mismatch = (
        pd.to_numeric(x["release_year"], errors="coerce").notna()
        & pd.to_numeric(x["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(x["release_year"], errors="coerce")
            != pd.to_numeric(x["release_year_reception"], errors="coerce")
        )
    )
    if mismatch.any():
        raise RuntimeError(f"Release-year mismatch on {int(mismatch.sum())} rows.")
    x = x.drop(columns=["release_year_reception"])

    # Robustly recover binary nullable continuation columns after CSV round-trip.
    for col in ["continue_within_5y", "continue_within_3y"]:
        vals = x[col]
        mapped = vals.astype(str).str.strip().str.casefold().map({
            "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
        })
        mapped[vals.isna()] = np.nan
        x[col] = mapped

    for col in scope["reception_predictors"].keys():
        x[col] = pd.to_numeric(x[col], errors="coerce")

    base = x[
        x["role"].isin(scope["roles"])
        & x["experience_stage"].isin(["novice", "established", "veteran"])
    ].copy()

    rec_predictors = list(scope["reception_predictors"].keys())

    pc, po, pdg, ps, pextra = run_family(
        base,
        family="primary_5y",
        continuation_outcome="continue_within_5y",
        roles=scope["roles"],
        reception_cols=rec_predictors,
        design_builder=base_experience_design,
        target_terms=["reception_z"],
        inf=inf,
    )
    pc, po = adjust_focal_family(pc, po)

    tc, to, tdg, ts, textra = run_family(
        base,
        family="sensitivity_3y",
        continuation_outcome="continue_within_3y",
        roles=scope["roles"],
        reception_cols=rec_predictors,
        design_builder=base_experience_design,
        target_terms=["reception_z"],
        inf=inf,
    )
    tc, to = adjust_focal_family(tc, to)

    ac, ao, adg, ass, aextra = run_family(
        base[base["age_band"].notna()],
        family="sensitivity_age_adjusted_5y",
        continuation_outcome="continue_within_5y",
        roles=scope["roles"],
        reception_cols=rec_predictors,
        design_builder=age_adjusted_design,
        target_terms=["reception_z"],
        inf=inf,
    )
    ac, ao = adjust_focal_family(ac, ao)

    cc, co, cdg, cs, cextra = run_family(
        base[base["true_career_stage"].notna()],
        family="sensitivity_true_career_adjusted_5y",
        continuation_outcome="continue_within_5y",
        roles=scope["roles"],
        reception_cols=rec_predictors,
        design_builder=career_adjusted_design,
        target_terms=["reception_z"],
        inf=inf,
    )
    cc, co = adjust_focal_family(cc, co)

    ic, io, idg, iss, iextra = run_family(
        base,
        family="reception_x_experience_stage_5y",
        continuation_outcome="continue_within_5y",
        roles=scope["roles"],
        reception_cols=rec_predictors,
        design_builder=interaction_design,
        target_terms=["reception_x_novice", "reception_x_veteran"],
        inf=inf,
    )

    # Frozen 12 interaction-term BH family.
    int_mask = ic["term"].isin(["reception_x_novice", "reception_x_veteran"])
    ic["p_adjust_bh_interactions_12"] = np.nan
    ic.loc[int_mask, "p_adjust_bh_interactions_12"] = bh_adjust(
        ic.loc[int_mask, "p_value"]
    )
    ic["significant_interaction_bh05"] = (
        ic["p_adjust_bh_interactions_12"] < 0.05
    )
    io["p_adjust_holm_6"] = holm_adjust(io["p_value"])
    io["significant_holm05"] = io["p_adjust_holm_6"] < 0.05

    # Stage-specific reception slopes from interaction models.
    slope_rows = []
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            extra = iextra[("reception_x_experience_stage_5y", role, rec_col)]
            coef = extra["coef"]
            cov = extra["cov"]
            kept = extra["kept"]

            slopes = {
                "established": {"reception_z": 1.0},
                "novice": {"reception_z": 1.0, "reception_x_novice": 1.0},
                "veteran": {"reception_z": 1.0, "reception_x_veteran": 1.0},
            }
            for stage, weights in slopes.items():
                r = linear_combination(coef, cov, kept, weights)
                slope_rows.append({
                    "role": role,
                    "reception_source": rec_col,
                    "experience_stage": stage,
                    **r,
                })
    stage_slopes = pd.DataFrame(slope_rows)

    support_audit = pd.concat([ps, ts, ass, cs, iss], ignore_index=True)
    diagnostics = pd.concat([pdg, tdg, adg, cdg, idg], ignore_index=True)

    join_audit = {
        "version": CFG["version"],
        "continuation_bridge_rows": int(len(cont)),
        "joined_rows": int(len(x)),
        "release_year_mismatches": int(mismatch.sum()),
        "authorized_roles_from_v09": authorized,
        "reception_coverage": {
            c: float(x[c].notna().mean()) for c in rec_predictors
        },
        "five_year_observed_rows": int(x["continue_within_5y"].notna().sum()),
        "three_year_observed_rows": int(x["continue_within_3y"].notna().sum()),
    }

    primary_focal = pc[pc["term"] == "reception_z"].copy()
    ipcw_authorized = bool(primary_focal["significant_focal_bh05"].any())

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.0",
        "status": "RECEPTION_DEPENDENT_CONTINUATION_INFERENCE",
        "primary_question": (
            "Within the same creator, is a better-received current film associated with a "
            "higher probability of another qualifying same-role movie credit within five years?"
        ),
        "primary_model": (
            "ContinueWithin5Y ~ release-year-standardized reception + novice + veteran, "
            "absorbing creator and release-year fixed effects; linear probability model; "
            "two-way creator/film clustered standard errors."
        ),
        "focal_unit": (
            "percentage-point change in continuation probability per +1 SD current-film reception"
        ),
        "primary_multiplicity": "BH across 6 role x reception-source focal coefficients",
        "sensitivities": [
            "same model with 3-year continuation horizon",
            "5-year model plus chronological age-band indicators",
            "5-year model plus reconstructed true-career-stage indicators",
            "5-year reception x novice/veteran interactions",
        ],
        "interaction_multiplicity": "BH across 12 reception x experience-stage interaction terms",
        "ipcw_gate": {
            "authorized_if_any_primary_survives_fdr": True,
            "result": ipcw_authorized,
            "separate_design_freeze_required": True,
        },
        "interpretation_boundary": (
            "A positive coefficient is evidence that better-received current films are associated "
            "with greater subsequent qualifying-movie continuation within creator. It does not "
            "show that reception causally creates future work, and non-continuation does not imply retirement."
        ),
        "actor_boundary": (
            "Actor continuation is another IMDb principal movie acting credit, not exhaustive employment "
            "and not an individual acting-quality measure."
        ),
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v09_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v09_authorized_roles_respected": True,
        "five_year_horizon_modified_after_reception_join": False,
        "three_year_horizon_modified_after_reception_join": False,
        "primary_lpm_spec_modified_after_reception_join": False,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "two_way_cluster_creator_film": True,
        "primary_bh_six_test_family_used": True,
        "age_adjusted_sensitivity_used": True,
        "true_career_adjusted_sensitivity_used": True,
        "three_year_sensitivity_used": True,
        "stage_interaction_used": True,
        "stage_interaction_bh_12_family_used": True,
        "ipcw_gate_applied_exactly": True,
        "ipcw_execution_requires_separate_freeze": True,
        "causal_claims_allowed": False,
    }

    def focal_record(df, role, rec_col):
        r = df[
            (df["role"] == role)
            & (df["reception_source"] == rec_col)
            & (df["term"] == "reception_z")
        ]
        if len(r) != 1:
            raise RuntimeError(f"Expected one focal row: {role}/{rec_col}")
        return r.iloc[0]

    summary_rows = []
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            pr = focal_record(pc, role, rec_col)
            tr = focal_record(tc, role, rec_col)
            ar = focal_record(ac, role, rec_col)
            cr = focal_record(cc, role, rec_col)
            ints = ic[
                (ic["role"] == role)
                & (ic["reception_source"] == rec_col)
                & ic["term"].isin(["reception_x_novice", "reception_x_veteran"])
            ]
            slopes = stage_slopes[
                (stage_slopes["role"] == role)
                & (stage_slopes["reception_source"] == rec_col)
            ]
            summary_rows.append({
                "role": role,
                "reception_source": rec_col,
                "primary_5y": {
                    "estimate_pp_per_sd": float(pr["estimate_percentage_points"]),
                    "ci95_pp": [
                        float(pr["ci95_low_percentage_points"]),
                        float(pr["ci95_high_percentage_points"]),
                    ],
                    "p_bh": float(pr["p_adjust_bh_focal_6"]),
                    "significant_fdr05": bool(pr["significant_focal_bh05"]),
                },
                "sensitivity_3y": {
                    "estimate_pp_per_sd": float(tr["estimate_percentage_points"]),
                    "p_bh": float(tr["p_adjust_bh_focal_6"]),
                },
                "sensitivity_age_adjusted_5y": {
                    "estimate_pp_per_sd": float(ar["estimate_percentage_points"]),
                    "p_bh": float(ar["p_adjust_bh_focal_6"]),
                },
                "sensitivity_true_career_adjusted_5y": {
                    "estimate_pp_per_sd": float(cr["estimate_percentage_points"]),
                    "p_bh": float(cr["p_adjust_bh_focal_6"]),
                },
                "interaction_terms": [
                    {
                        "term": rr["term"],
                        "estimate_pp": float(rr["estimate_percentage_points"]),
                        "p_bh": float(rr["p_adjust_bh_interactions_12"]),
                        "significant_fdr05": bool(rr["significant_interaction_bh05"]),
                    }
                    for _, rr in ints.iterrows()
                ],
                "stage_specific_reception_slopes": [
                    {
                        "experience_stage": rr["experience_stage"],
                        "estimate_pp_per_sd": float(rr["estimate_percentage_points"]),
                        "ci95_pp": [
                            float(rr["ci95_low_percentage_points"]),
                            float(rr["ci95_high_percentage_points"]),
                        ],
                        "p_value_unadjusted": float(rr["p_value"]),
                    }
                    for _, rr in slopes.iterrows()
                ],
            })

    summary = {
        "version": CFG["version"],
        "role_reception_results": summary_rows,
        "primary_significant_fdr_count": int(primary_focal["significant_focal_bh05"].sum()),
        "primary_model_count": 6,
        "ipcw_followup_authorized": ipcw_authorized,
        "ipcw_separate_design_freeze_required": True,
        "causal_claims_made": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figure_dir"}}
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["primary_coefficients"], pc)
    write_csv(paths["primary_omnibus"], po)
    write_csv(paths["three_year_coefficients"], tc)
    write_csv(paths["three_year_omnibus"], to)
    write_csv(paths["age_adjusted_coefficients"], ac)
    write_csv(paths["age_adjusted_omnibus"], ao)
    write_csv(paths["career_adjusted_coefficients"], cc)
    write_csv(paths["career_adjusted_omnibus"], co)
    write_csv(paths["interaction_coefficients"], ic)
    write_csv(paths["interaction_omnibus"], io)
    write_csv(paths["stage_specific_slopes"], stage_slopes)
    write_csv(paths["support_audit"], support_audit)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figures = [
        plot_focal(
            pc,
            "Five-year continuation vs current-film reception",
            figdir / "phase5m_v10_primary_continuation_forest.png",
        ),
        plot_focal(
            tc,
            "Three-year continuation sensitivity",
            figdir / "phase5m_v10_three_year_continuation_forest.png",
        ),
        plot_focal(
            ac,
            "Five-year continuation with chronological-age adjustment",
            figdir / "phase5m_v10_age_adjusted_continuation_forest.png",
        ),
    ]

    # Stage-specific slope plot.
    fig4 = figdir / "phase5m_v10_stage_specific_reception_slopes.png"
    p = stage_slopes.copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["reception_source"].map({
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
    )
    labels = list(dict.fromkeys(p["label"].tolist()))
    ypos = {lab: i for i, lab in enumerate(labels)}
    offsets = {"novice": -0.18, "established": 0.0, "veteran": 0.18}
    fig, ax = plt.subplots(figsize=(10, 6))
    for stage in ["novice", "established", "veteran"]:
        d = p[p["experience_stage"] == stage]
        yy = [ypos[v] + offsets[stage] for v in d["label"]]
        ax.scatter(d["estimate_percentage_points"], yy, label=stage.title())
    ax.axvline(0, linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Δ 5-year continuation per +1 SD reception (percentage points)")
    ax.set_title("Reception-dependent continuation by professional experience stage")
    ax.legend()
    fig.tight_layout()
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(fig4)

    complete = (
        "PASS — Phase 5M v1.0 reception-dependent continuation inference complete.\n"
        "Primary 5-year FE-LPM models: 6\n"
        "Three-year sensitivity models: 6\n"
        "Age-adjusted sensitivity models: 6\n"
        "True-career-adjusted sensitivity models: 6\n"
        "Reception x experience-stage interaction models: 6\n"
        "Creator + release-year fixed effects: YES\n"
        "Two-way creator/film clustered SEs: YES\n"
        "Primary BH multiplicity correction: YES\n"
        f"Primary FDR-significant reception-continuation coefficients: "
        f"{int(primary_focal['significant_focal_bh05'].sum())}/6\n"
        f"IPCW follow-up authorized: {'YES' if ipcw_authorized else 'NO'}\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["primary_coefficients"], paths["primary_omnibus"],
        paths["three_year_coefficients"], paths["three_year_omnibus"],
        paths["age_adjusted_coefficients"], paths["age_adjusted_omnibus"],
        paths["career_adjusted_coefficients"], paths["career_adjusted_omnibus"],
        paths["interaction_coefficients"], paths["interaction_omnibus"],
        paths["stage_specific_slopes"], paths["support_audit"],
        paths["model_diagnostics"], paths["join_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"],
        *figures,
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in hash_targets
        },
    })

    print("PASS — Phase 5M v1.0 reception-dependent continuation inference complete.")
    print("")
    print("PRIMARY — 5-year continuation per +1 SD current-film reception")
    print("creator FE + release-year FE + experience-stage controls")
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            r = focal_record(pc, role, rec_col)
            print(
                f"{role.title()} / {scope['reception_predictors'][rec_col]['label']}: "
                f"{r['estimate_percentage_points']:+.3f} pp "
                f"(95% CI {r['ci95_low_percentage_points']:+.3f}, "
                f"{r['ci95_high_percentage_points']:+.3f}); "
                f"BH p={r['p_adjust_bh_focal_6']:.6g}; "
                f"selective-continuation signal={bool(r['significant_focal_bh05'])}"
            )

    print("")
    print("THREE-YEAR SENSITIVITY")
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            r = focal_record(tc, role, rec_col)
            print(
                f"{role.title()} / {scope['reception_predictors'][rec_col]['label']}: "
                f"{r['estimate_percentage_points']:+.3f} pp; "
                f"BH p={r['p_adjust_bh_focal_6']:.6g}"
            )

    print("")
    print("AGE-ADJUSTED 5-YEAR SENSITIVITY")
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            r = focal_record(ac, role, rec_col)
            print(
                f"{role.title()} / {scope['reception_predictors'][rec_col]['label']}: "
                f"{r['estimate_percentage_points']:+.3f} pp; "
                f"BH p={r['p_adjust_bh_focal_6']:.6g}"
            )

    print("")
    print("TRUE-CAREER-STAGE-ADJUSTED 5-YEAR SENSITIVITY")
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            r = focal_record(cc, role, rec_col)
            print(
                f"{role.title()} / {scope['reception_predictors'][rec_col]['label']}: "
                f"{r['estimate_percentage_points']:+.3f} pp; "
                f"BH p={r['p_adjust_bh_focal_6']:.6g}"
            )

    print("")
    print("RECEPTION × EXPERIENCE-STAGE INTERACTIONS")
    print("(BH across 12 novice/veteran interaction terms)")
    for role in scope["roles"]:
        for rec_col in rec_predictors:
            s = ic[
                (ic["role"] == role)
                & (ic["reception_source"] == rec_col)
                & ic["term"].isin(["reception_x_novice", "reception_x_veteran"])
            ]
            print(f"{role.title()} / {scope['reception_predictors'][rec_col]['label']}")
            for _, r in s.iterrows():
                print(
                    f"  {r['term']}: {r['estimate_percentage_points']:+.3f} pp; "
                    f"BH p={r['p_adjust_bh_interactions_12']:.6g}; "
                    f"significant={bool(r['significant_interaction_bh05'])}"
                )

    print("")
    print(
        f"Primary FDR-significant selective-continuation signals: "
        f"{int(primary_focal['significant_focal_bh05'].sum())}/6"
    )
    print(f"IPCW follow-up authorized by frozen gate: {'YES' if ipcw_authorized else 'NO'}")
    print("Interpretation: selective continuation association, not causal effect of reception.")
    print("Causal claims made: 0")
    print(f"Figures written: {len(figures)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
