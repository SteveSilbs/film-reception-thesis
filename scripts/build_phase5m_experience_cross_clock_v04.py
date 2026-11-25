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

from dmc_thesis.phase5m_v04 import (
    AGE_BANDS,
    age_band_dummies,
    as_bool,
    bh_adjust,
    category_dummies,
    fit_absorbed_model,
    holm_adjust,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load((ROOT / "config/phase5m_experience_cross_clock_v04.yaml").read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def experience_support_ids(df, *, role):
    g = (
        df[df["role"] == role]
        .groupby(["person_id", "experience_stage"])
        .agg(n_films=("film_key", "nunique"))
        .reset_index()
        .pivot_table(
            index="person_id",
            columns="experience_stage",
            values="n_films",
            fill_value=0,
            aggfunc="sum",
        )
        .reset_index()
    )
    for c in ["novice", "established", "veteran"]:
        if c not in g.columns:
            g[c] = 0
    return set(g.loc[(g["novice"] >= 1) & (g["established"] >= 1), "person_id"].astype(str))


def primary_design(g):
    exp = category_dummies(
        g["experience_stage"],
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    age = age_band_dummies(g["age_band"], reference="40-44")
    return pd.concat([exp, age], axis=1)


def joint_design(g):
    exp = category_dummies(
        g["experience_stage"],
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    car = category_dummies(
        g["true_career_stage"],
        categories=["early", "middle", "late"],
        reference="middle",
        prefix="career__",
    )
    age = age_band_dummies(g["age_band"], reference="40-44")
    return pd.concat([exp, car, age], axis=1)


def run_family(
    base,
    *,
    family,
    roles,
    outcomes,
    design_builder,
    target_terms,
    absorb1_builder,
    inf,
    minimum_creators,
):
    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []

    for role in roles:
        role_base = base[base["role"] == role].copy()
        ids = experience_support_ids(role_base, role=role)
        rg = role_base[role_base["person_id"].astype(str).isin(ids)].copy()

        for outcome in outcomes:
            g = rg[
                rg[outcome].notna()
                & rg["experience_stage"].notna()
                & rg["age_band"].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
            ].copy()

            if family == "joint_cross_clock":
                g = g[g["true_career_stage"].notna()].copy()

            ncreators = int(g["person_id"].nunique())
            nfilms = int(g["film_key"].nunique())
            if ncreators < int(minimum_creators):
                raise RuntimeError(
                    f"{family} {role}/{outcome} has {ncreators} creators, below {minimum_creators}."
                )
            if nfilms < int(inf["minimum_film_clusters"]):
                raise RuntimeError(
                    f"{family} {role}/{outcome} has {nfilms} films, below minimum."
                )

            design = design_builder(g)
            coef, diag = fit_absorbed_model(
                g,
                outcome=outcome,
                design=design,
                absorb_group1=absorb1_builder(g),
                absorb_group2=g["release_year"],
                target_terms=target_terms,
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
                "target_terms": "|".join(target_terms),
                "n_rows": diag["n_rows"],
                "n_creator_clusters": diag["n_creator_clusters"],
                "n_film_clusters": diag["n_film_clusters"],
                "wald_statistic": diag["target_omnibus_statistic"],
                "p_value": diag["target_omnibus_p_value"],
            })
            diag_rows.append({"family": family, "role": role, "outcome": outcome, **diag})

            support_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "eligible_creators": ncreators,
                "unique_films": nfilms,
                "person_film_rows": int(len(g)),
                "novice_rows": int((g["experience_stage"] == "novice").sum()),
                "established_rows": int((g["experience_stage"] == "established").sum()),
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
            })

    return (
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(omni_rows),
        pd.DataFrame(diag_rows),
        pd.DataFrame(support_rows),
    )


def adjust_family(coef, omni, *, focal_term, alpha, pcol_name):
    coef = coef.copy()
    omni = omni.copy()
    mask = coef["term"].eq(focal_term)
    coef[pcol_name] = float("nan")
    coef.loc[mask, pcol_name] = bh_adjust(coef.loc[mask, "p_value"])
    coef[f"significant_{pcol_name}_fdr05"] = coef[pcol_name] < alpha
    omni["p_adjust_holm_family"] = holm_adjust(omni["p_value"])
    omni["significant_holm05"] = omni["p_adjust_holm_family"] < alpha
    return coef, omni


def run_local_same_age_band(base, *, roles, outcomes, authorized_roles, inf):
    coef_rows, omni_rows, diag_rows, support_rows = [], [], [], []

    for role in roles:
        if role not in authorized_roles:
            continue
        rg = base[base["role"] == role].copy()

        # Select only creator x age-band cells containing BOTH novice and established films.
        cell_counts = (
            rg.groupby(["person_id", "age_band", "experience_stage"])
            .agg(n_films=("film_key", "nunique"))
            .reset_index()
            .pivot_table(
                index=["person_id", "age_band"],
                columns="experience_stage",
                values="n_films",
                fill_value=0,
                aggfunc="sum",
            )
            .reset_index()
        )
        for c in ["novice", "established", "veteran"]:
            if c not in cell_counts.columns:
                cell_counts[c] = 0
        cells = cell_counts[
            (cell_counts["novice"] >= 1) & (cell_counts["established"] >= 1)
        ][["person_id", "age_band"]].copy()
        cells["_local_cell"] = True

        local = rg.merge(cells, on=["person_id", "age_band"], how="inner")
        local["creator_age_band_fe"] = (
            local["person_id"].astype(str) + "||" + local["age_band"].astype(str)
        )

        for outcome in outcomes:
            g = local[
                local[outcome].notna()
                & local["experience_stage"].notna()
                & local["release_year"].notna()
                & local["film_key"].notna()
            ].copy()

            ncells = int(g["creator_age_band_fe"].nunique())
            ncreators = int(g["person_id"].nunique())
            nfilms = int(g["film_key"].nunique())
            if ncells < int(inf["minimum_creator_age_band_cells_local"]):
                raise RuntimeError(
                    f"local_same_age_band {role}/{outcome} has only {ncells} identifying cells."
                )
            if nfilms < int(inf["minimum_film_clusters"]):
                raise RuntimeError(f"local_same_age_band {role}/{outcome}: too few film clusters.")

            design = category_dummies(
                g["experience_stage"],
                categories=["novice", "established", "veteran"],
                reference="established",
            )
            coef, diag = fit_absorbed_model(
                g,
                outcome=outcome,
                design=design,
                absorb_group1=g["creator_age_band_fe"],
                absorb_group2=g["release_year"],
                target_terms=["novice"],
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            coef.insert(0, "outcome", outcome)
            coef.insert(0, "role", role)
            coef.insert(0, "family", "local_same_creator_age_band")
            coef_rows.append(coef)

            omni_rows.append({
                "family": "local_same_creator_age_band",
                "role": role,
                "outcome": outcome,
                "target_terms": "novice",
                "n_rows": diag["n_rows"],
                "n_creator_clusters": diag["n_creator_clusters"],
                "n_film_clusters": diag["n_film_clusters"],
                "n_creator_age_band_cells": ncells,
                "wald_statistic": diag["target_omnibus_statistic"],
                "p_value": diag["target_omnibus_p_value"],
            })
            diag_rows.append({
                "family": "local_same_creator_age_band",
                "role": role,
                "outcome": outcome,
                "n_creator_age_band_cells": ncells,
                **diag,
            })
            support_rows.append({
                "family": "local_same_creator_age_band",
                "role": role,
                "outcome": outcome,
                "eligible_creators": ncreators,
                "creator_age_band_cells": ncells,
                "unique_films": nfilms,
                "person_film_rows": int(len(g)),
                "novice_rows": int((g["experience_stage"] == "novice").sum()),
                "established_rows": int((g["experience_stage"] == "established").sum()),
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
            })

    if not coef_rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    return (
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(omni_rows),
        pd.DataFrame(diag_rows),
        pd.DataFrame(support_rows),
    )


def forest_plot(coef, *, family, term, title, xlabel, path):
    p = coef[(coef["family"] == family) & (coef["term"] == term)].copy()
    if p.empty:
        return None
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    p = p.reset_index(drop=True)
    y = list(range(len(p)))
    x = p["estimate"].astype(float)
    lo = p["ci95_low"].astype(float)
    hi = p["ci95_high"].astype(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def comparison_plot(primary, joint, late, local, path):
    frames = []
    specs = [
        (primary, "Primary age-band adjusted"),
        (joint, "Joint + true career stage"),
        (late, "Late starters ≥35"),
        (local, "Same creator + same age band"),
    ]
    for df, label in specs:
        if df is None or len(df) == 0:
            continue
        x = df[df["term"] == "novice"].copy()
        x["model"] = label
        frames.append(x)
    p = pd.concat(frames, ignore_index=True)
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )

    labels = list(dict.fromkeys(p["label"].tolist()))
    models = [s[1] for s in specs if s[0] is not None and len(s[0]) > 0]
    offsets = {m: (i - (len(models) - 1) / 2) * 0.14 for i, m in enumerate(models)}
    base_y = {lab: i for i, lab in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(10, 6.5))
    for model in models:
        d = p[p["model"] == model]
        yy = [base_y[v] + offsets[model] for v in d["label"]]
        ax.scatter(d["estimate"], yy, label=model)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Novice (0–4 prior movies) minus established (5–14) reception points")
    ax.set_title("Professional-experience contrast across Phase 5M v0.4.1 designs")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    pri = CFG["primary"]
    inf = CFG["inference"]
    alpha = float(inf["alpha"])

    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    exp = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)
    cross_support = pd.read_csv(ROOT / inp["v03_cross_clock_support"])
    local_support = pd.read_csv(ROOT / inp["v03_local_age_band_support"])
    reception = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    rec_cols = ["person_id", "role", "film_key", "release_year", "critic_score", "audience_score"]
    missing = set(rec_cols) - set(reception.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.2 reception bridge missing: {sorted(missing)}")
    rec = reception[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role keys in reception bridge.")

    x = exp.merge(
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
        raise RuntimeError(f"Release-year mismatch on {int(year_mismatch.sum())} rows.")
    x = x.drop(columns=["release_year_reception"])

    for col in pri["outcomes"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
        if not x[col].dropna().between(0, 100).all():
            raise ValueError(f"{col} outside [0,100].")

    x["primary_support_eligible"] = as_bool(x["primary_support_eligible"])
    x["late_starter"] = pd.to_numeric(x["debut_age_approx"], errors="coerce") >= 35

    configured_roles = list(pri["roles"])
    primary_ready = cross_support.loc[as_bool(cross_support["primary_cross_clock_ready"]), "role"].tolist()
    late_ready = cross_support.loc[as_bool(cross_support["late_starter_cross_clock_ready"]), "role"].tolist()
    local_ready = local_support.loc[as_bool(local_support["local_same_age_band_sensitivity_ready"]), "role"].tolist()

    if sorted(configured_roles) != sorted(primary_ready):
        raise RuntimeError(
            f"Configured primary roles {configured_roles} != v0.3 authorized roles {primary_ready}."
        )

    base = x[
        x["primary_support_eligible"]
        & x["experience_stage"].notna()
        & x["age_band"].notna()
    ].copy()

    # Primary: experience stage + creator FE + year FE + biological age-band controls.
    pc, po, pdg, ps = run_family(
        base,
        family="primary_experience_age_adjusted",
        roles=configured_roles,
        outcomes=pri["outcomes"],
        design_builder=primary_design,
        target_terms=["novice"],
        absorb1_builder=lambda g: g["person_id"],
        inf=inf,
        minimum_creators=int(inf["minimum_creator_clusters_primary"]),
    )
    pc, po = adjust_family(
        pc, po, focal_term="novice", alpha=alpha,
        pcol_name="p_adjust_bh_primary_novice_6"
    )

    # Joint clock model.
    jc, jo, jdg, js = run_family(
        base,
        family="joint_cross_clock",
        roles=configured_roles,
        outcomes=pri["outcomes"],
        design_builder=joint_design,
        target_terms=["novice", "career__early"],
        absorb1_builder=lambda g: g["person_id"],
        inf=inf,
        minimum_creators=int(inf["minimum_creator_clusters_primary"]),
    )
    jc, jo = adjust_family(
        jc, jo, focal_term="novice", alpha=alpha,
        pcol_name="p_adjust_bh_joint_novice_6"
    )
    career_early = jc["term"].eq("career__early")
    jc["p_adjust_bh_joint_career_early_6"] = float("nan")
    jc.loc[career_early, "p_adjust_bh_joint_career_early_6"] = bh_adjust(
        jc.loc[career_early, "p_value"]
    )
    jc["significant_joint_career_early_fdr05"] = (
        jc["p_adjust_bh_joint_career_early_6"] < alpha
    )

    # Late-starter sensitivity.
    late_base = base[base["late_starter"]].copy()
    lc, lo, ldg, ls = run_family(
        late_base,
        family="late_starter_experience_age_adjusted",
        roles=late_ready,
        outcomes=pri["outcomes"],
        design_builder=primary_design,
        target_terms=["novice"],
        absorb1_builder=lambda g: g["person_id"],
        inf=inf,
        minimum_creators=int(inf["minimum_creator_clusters_late_starter"]),
    )
    lc, lo = adjust_family(
        lc, lo, focal_term="novice", alpha=alpha,
        pcol_name="p_adjust_bh_late_novice"
    )

    # Strong local same biological-age-band sensitivity.
    locc, loco, locdg, locs = run_local_same_age_band(
        base,
        roles=configured_roles,
        outcomes=pri["outcomes"],
        authorized_roles=local_ready,
        inf=inf,
    )
    if len(locc):
        locc, loco = adjust_family(
            locc, loco, focal_term="novice", alpha=alpha,
            pcol_name="p_adjust_bh_local_novice"
        )

    support_audit = pd.concat([ps, js, ls, locs], ignore_index=True, sort=False)
    diagnostics = pd.concat([pdg, jdg, ldg, locdg], ignore_index=True, sort=False)

    join_audit = {
        "version": CFG["version"],
        "experience_bridge_rows": int(len(exp)),
        "joined_rows": int(len(x)),
        "release_year_mismatches": int(year_mismatch.sum()),
        "critic_score_coverage": float(x["critic_score"].notna().mean()),
        "audience_score_coverage": float(x["audience_score"].notna().mean()),
        "primary_authorized_roles_v03": primary_ready,
        "late_starter_authorized_roles_v03": late_ready,
        "local_same_age_band_authorized_roles_v03": local_ready,
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.4.1",
        "status": "EXPERIENCE_CROSS_CLOCK_INFERENCE_AFTER_OUTCOME_BLIND_FREEZE",
        "primary_question": (
            "Does accumulated role-specific movie experience predict within-creator reception "
            "after conditioning on release year and broad chronological-age stage?"
        ),
        "experience_stages": {
            "novice": "0-4 prior qualifying movie credits",
            "established": "5-14 prior qualifying movie credits [reference]",
            "veteran": "15+ prior qualifying movie credits",
        },
        "primary_model": (
            "Reception ~ novice + veteran + 5-year chronological-age-band controls, "
            "absorbing creator and release-year fixed effects."
        ),
        "joint_model": (
            "Primary model plus reconstructed true-career-stage indicators, asking whether "
            "credit accumulation retains a signal beyond elapsed professional years."
        ),
        "late_starter_model": (
            "Primary model restricted to reconstructed debut age >=35 creators, only for roles "
            "authorized by the outcome-blind v0.3 support audit."
        ),
        "local_same_age_band_model": (
            "Restrict to creator x 5-year biological-age-band cells containing both novice and "
            "established films; absorb creator-age-band and release-year fixed effects."
        ),
        "covariance": "two-way clustered by creator and film",
        "multiplicity": {
            "primary_novice": inf["primary_focal_multiple_testing"],
            "joint_novice": inf["joint_focal_multiple_testing"],
            "joint_true_career_early": inf["joint_true_career_multiple_testing"],
            "late_starter_novice": inf["late_starter_focal_multiple_testing"],
            "local_novice": inf["local_focal_multiple_testing"],
            "omnibus": inf["omnibus_multiple_testing"],
        },
        "interpretation_boundary": (
            "A novice-vs-established contrast that survives creator, year, and biological-age-band "
            "adjustment is evidence for professional-position association, not proof of a causal "
            "experience effect. The local same-age-band sensitivity materially weakens a simple "
            "biological-age-only explanation but cannot eliminate within-band aging or selection."
        ),
        "direct_clock_superiority_claim_authorized": False,
        "causal_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v03_primary_authorization_respected": True,
        "v03_late_starter_authorization_respected": True,
        "v03_local_same_age_band_authorization_respected": True,
        "experience_cutpoints_modified_after_outcomes": False,
        "chronological_age_band_adjustment_modified_after_outcomes": False,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "two_way_cluster_creator_film": True,
        "local_creator_age_band_absorption_used": True,
        "focal_multiple_testing_adjusted": True,
        "direct_clock_superiority_claim_allowed": False,
        "causal_claims_allowed": False,
    }

    def focal_row(df, role, outcome, term="novice"):
        z = df[
            (df["role"] == role)
            & (df["outcome"] == outcome)
            & (df["term"] == term)
        ]
        if len(z) != 1:
            raise RuntimeError(f"Expected one focal row for {role}/{outcome}/{term}, got {len(z)}")
        return z.iloc[0]

    models = []
    for role in configured_roles:
        for outcome in pri["outcomes"]:
            pr = focal_row(pc, role, outcome)
            jr = focal_row(jc, role, outcome)
            cr = focal_row(jc, role, outcome, "career__early")
            lr = focal_row(lc, role, outcome) if role in late_ready else None
            lcr = focal_row(locc, role, outcome) if role in local_ready else None

            models.append({
                "role": role,
                "outcome": outcome,
                "primary_novice_vs_established": {
                    "estimate_points": float(pr["estimate"]),
                    "ci95": [float(pr["ci95_low"]), float(pr["ci95_high"])],
                    "effect_sd_units": float(pr["effect_sd_units"]),
                    "p_bh": float(pr["p_adjust_bh_primary_novice_6"]),
                    "significant_fdr05": bool(pr["significant_p_adjust_bh_primary_novice_6_fdr05"]),
                },
                "joint_novice_vs_established": {
                    "estimate_points": float(jr["estimate"]),
                    "ci95": [float(jr["ci95_low"]), float(jr["ci95_high"])],
                    "effect_sd_units": float(jr["effect_sd_units"]),
                    "p_bh": float(jr["p_adjust_bh_joint_novice_6"]),
                    "significant_fdr05": bool(jr["significant_p_adjust_bh_joint_novice_6_fdr05"]),
                },
                "joint_true_career_early_vs_middle": {
                    "estimate_points": float(cr["estimate"]),
                    "ci95": [float(cr["ci95_low"]), float(cr["ci95_high"])],
                    "effect_sd_units": float(cr["effect_sd_units"]),
                    "p_bh": float(cr["p_adjust_bh_joint_career_early_6"]),
                    "significant_fdr05": bool(cr["significant_joint_career_early_fdr05"]),
                },
                "late_starter_novice_vs_established": None if lr is None else {
                    "estimate_points": float(lr["estimate"]),
                    "ci95": [float(lr["ci95_low"]), float(lr["ci95_high"])],
                    "effect_sd_units": float(lr["effect_sd_units"]),
                    "p_bh": float(lr["p_adjust_bh_late_novice"]),
                    "significant_fdr05": bool(lr["significant_p_adjust_bh_late_novice_fdr05"]),
                },
                "local_same_age_band_novice_vs_established": None if lcr is None else {
                    "estimate_points": float(lcr["estimate"]),
                    "ci95": [float(lcr["ci95_low"]), float(lcr["ci95_high"])],
                    "effect_sd_units": float(lcr["effect_sd_units"]),
                    "p_bh": float(lcr["p_adjust_bh_local_novice"]),
                    "significant_fdr05": bool(lcr["significant_p_adjust_bh_local_novice_fdr05"]),
                },
            })

    summary = {
        "version": CFG["version"],
        "primary_models": 6,
        "joint_models": 6,
        "late_starter_models": int(len(lo)),
        "local_same_age_band_models": int(len(loco)),
        "models": models,
        "causal_claims_made": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figure_dir"}}
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["primary_coefficients"], pc)
    write_csv(paths["primary_omnibus"], po)
    write_csv(paths["joint_coefficients"], jc)
    write_csv(paths["joint_omnibus"], jo)
    write_csv(paths["late_starter_coefficients"], lc)
    write_csv(paths["late_starter_omnibus"], lo)
    write_csv(paths["local_coefficients"], locc)
    write_csv(paths["local_omnibus"], loco)
    write_csv(paths["support_audit"], support_audit)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_json(paths["outcome_join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figures = []
    p1 = forest_plot(
        pc,
        family="primary_experience_age_adjusted",
        term="novice",
        title="Prior-film experience: novice vs established",
        xlabel="Novice (0–4) minus established (5–14) reception points",
        path=figdir / "phase5m_v041_primary_experience_forest.png",
    )
    if p1:
        figures.append(p1)
    p2 = forest_plot(
        locc,
        family="local_same_creator_age_band",
        term="novice",
        title="Same creator and same 5-year biological-age band",
        xlabel="Novice (0–4) minus established (5–14) reception points",
        path=figdir / "phase5m_v041_local_same_age_band_forest.png",
    )
    if p2:
        figures.append(p2)
    p3 = comparison_plot(
        pc, jc, lc, locc,
        figdir / "phase5m_v041_cross_clock_design_comparison.png",
    )
    figures.append(p3)

    complete = (
        "PASS — Phase 5M v0.4.1 accumulated-experience cross-clock inference complete.\n"
        "Primary experience models: 6\n"
        "Joint experience + true-career models: 6\n"
        f"Late-starter experience models: {len(lo)}\n"
        f"Local same-age-band models: {len(loco)}\n"
        "Creator/release-year fixed effects: YES\n"
        "Chronological-age-band adjustment: YES\n"
        "Two-way clustered SEs: YES\n"
        "Focal multiplicity adjustment: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["primary_coefficients"], paths["primary_omnibus"],
        paths["joint_coefficients"], paths["joint_omnibus"],
        paths["late_starter_coefficients"], paths["late_starter_omnibus"],
        paths["local_coefficients"], paths["local_omnibus"],
        paths["support_audit"], paths["model_diagnostics"],
        paths["outcome_join_audit"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"], *figures,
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

    print("PASS — Phase 5M v0.4.1 accumulated-experience cross-clock inference complete.")
    print("")
    print("PRIMARY — novice (0-4 prior movies) vs established (5-14),")
    print("creator FE + release-year FE + 5-year chronological-age-band controls")
    for role in configured_roles:
        for outcome in pri["outcomes"]:
            r = focal_row(pc, role, outcome)
            print(
                f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_primary_novice_6']:.6g}; "
                f"SD={r['effect_sd_units']:+.3f}"
            )

    print("")
    print("JOINT CROSS-CLOCK — experience plus reconstructed true-career stage")
    for role in configured_roles:
        for outcome in pri["outcomes"]:
            e = focal_row(jc, role, outcome)
            c = focal_row(jc, role, outcome, "career__early")
            print(
                f"{role.title()} / {outcome}: novice {e['estimate']:+.3f} "
                f"(BH p={e['p_adjust_bh_joint_novice_6']:.6g}); "
                f"true-career early {c['estimate']:+.3f} "
                f"(BH p={c['p_adjust_bh_joint_career_early_6']:.6g})"
            )

    print("")
    print("LATE STARTERS >=35 — novice vs established")
    for role in late_ready:
        for outcome in pri["outcomes"]:
            r = focal_row(lc, role, outcome)
            print(
                f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_late_novice']:.6g}"
            )

    print("")
    print("LOCAL SAME-AGE-BAND — creator x 5-year age-band FE + release-year FE")
    for role in local_ready:
        for outcome in pri["outcomes"]:
            r = focal_row(locc, role, outcome)
            print(
                f"{role.title()} / {outcome}: {r['estimate']:+.3f} points "
                f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
                f"BH p={r['p_adjust_bh_local_novice']:.6g}"
            )

    print("")
    print("Interpretation boundary: professional-position association, not causal experience.")
    print("Direct 'career clock beats biological age' superiority claim remains unauthorized.")
    print("Causal claims made: 0")
    print(f"Figures written: {len(figures)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
