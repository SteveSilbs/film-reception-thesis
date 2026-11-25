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

from dmc_thesis.phase5m_v18 import (
    as_bool,
    attenuation_percent,
    bh_adjust,
    core_project_mix_design,
    experience_age_design,
    extended_project_mix_design,
    fit_fe_model,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_project_mix_sensitivity_v18.yaml")
    .read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def build_design(g, kind, spec):
    base = experience_age_design(
        g,
        experience_categories=CFG["scope"]["experience_categories"],
        experience_reference=CFG["scope"]["experience_reference"],
        age_bands=CFG["scope"]["age_bands"],
        age_reference=CFG["scope"]["age_reference"],
    )
    if kind == "none":
        return base
    if kind == "core":
        return pd.concat(
            [base, core_project_mix_design(g, frozen_spec=spec)],
            axis=1,
        )
    if kind == "extended":
        return pd.concat(
            [base, extended_project_mix_design(g, frozen_spec=spec)],
            axis=1,
        )
    raise ValueError(kind)


def fit_family(
    x,
    *,
    family,
    sample_flag,
    design_kind,
    roles,
    spec,
    apply_bh,
):
    coefficient_rows = []
    support_rows = []
    diag_rows = []
    audit_rows = []
    key_rows = []

    for role in roles:
        for outcome in CFG["scope"]["outcomes"]:
            g = x[
                (x["role"] == role)
                & x[sample_flag]
                & x[outcome].notna()
            ].copy()
            g = g.sort_values(
                ["person_id", "film_key", "release_year"]
            ).reset_index(drop=True)

            if g.duplicated(["person_id", "role", "film_key"]).any():
                raise RuntimeError(
                    f"{family}/{role}/{outcome}: duplicate person-film-role keys."
                )

            design = build_design(g, design_kind, spec)
            coef, diag, audit = fit_fe_model(
                g,
                outcome=outcome,
                design=design,
                focal_term="novice",
                tol=float(CFG["inference"]["demean_tolerance"]),
                max_iter=int(CFG["inference"]["demean_max_iter"]),
            )

            if diag["n_creators"] < int(
                CFG["inference"]["minimum_creator_clusters"]
            ):
                raise RuntimeError(
                    f"{family}/{role}/{outcome}: insufficient creator clusters."
                )
            if diag["n_films"] < int(
                CFG["inference"]["minimum_film_clusters"]
            ):
                raise RuntimeError(
                    f"{family}/{role}/{outcome}: insufficient film clusters."
                )

            coef.insert(0, "outcome", outcome)
            coef.insert(0, "role", role)
            coef.insert(0, "family", family)
            coefficient_rows.append(coef)

            support_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "n_rows": diag["n_rows"],
                "n_creators": diag["n_creators"],
                "n_films": diag["n_films"],
                "novice_rows": int((g["experience_stage"] == "novice").sum()),
                "established_rows": int(
                    (g["experience_stage"] == "established").sum()
                ),
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
            })
            diag_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                **diag,
            })

            audit.insert(0, "outcome", outcome)
            audit.insert(0, "role", role)
            audit.insert(0, "family", family)
            audit_rows.append(audit)

            keys = g[["person_id", "role", "film_key"]].copy()
            keys["family"] = family
            keys["outcome"] = outcome
            key_rows.append(keys)

    coefs = pd.concat(coefficient_rows, ignore_index=True)
    coefs["p_adjust_bh_novice"] = np.nan
    coefs["novice_significant_bh05"] = False
    focal = coefs["term"].eq("novice")
    if apply_bh:
        coefs.loc[focal, "p_adjust_bh_novice"] = bh_adjust(
            coefs.loc[focal, "p_value"]
        )
        coefs.loc[focal, "novice_significant_bh05"] = (
            coefs.loc[focal, "p_adjust_bh_novice"] < 0.05
        )
    return (
        coefs,
        pd.DataFrame(support_rows),
        pd.DataFrame(diag_rows),
        pd.concat(audit_rows, ignore_index=True),
        pd.concat(key_rows, ignore_index=True),
    )


def exact_key_guard(base_keys, adjusted_keys, base_family, adjusted_family):
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            a = base_keys[
                (base_keys["family"] == base_family)
                & (base_keys["role"] == role)
                & (base_keys["outcome"] == outcome)
            ][["person_id", "role", "film_key"]].sort_values(
                ["person_id", "role", "film_key"]
            ).reset_index(drop=True)
            b = adjusted_keys[
                (adjusted_keys["family"] == adjusted_family)
                & (adjusted_keys["role"] == role)
                & (adjusted_keys["outcome"] == outcome)
            ][["person_id", "role", "film_key"]].sort_values(
                ["person_id", "role", "film_key"]
            ).reset_index(drop=True)
            if not a.equals(b):
                raise RuntimeError(
                    f"Same-sample guardrail failed: {base_family} vs "
                    f"{adjusted_family}, {role}/{outcome}"
                )


def focal_table(coefs, label):
    f = coefs[coefs["term"] == "novice"].copy()
    keep = [
        "role", "outcome", "estimate", "std_error", "p_value",
        "ci95_low", "ci95_high", "effect_sd_units",
        "p_adjust_bh_novice", "novice_significant_bh05",
    ]
    f = f[keep].copy()
    return f.rename(columns={
        c: f"{label}__{c}"
        for c in keep if c not in {"role", "outcome"}
    })


def plot_base_adjusted(comp, adjusted_prefix, title, path):
    p = comp.copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({
            "critic_score": "Critic",
            "audience_score": "Audience",
        })
    )
    y = np.arange(len(p))
    base = p["base__estimate"].to_numpy(float)
    adj = p[f"{adjusted_prefix}__estimate"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.scatter(base, y, marker="o", label="Same-sample base")
    ax.scatter(adj, y, marker="s", label="Project-mix adjusted")
    for i in range(len(p)):
        ax.plot([base[i], adj[i]], [y[i], y[i]], linewidth=1)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Novice minus established reception (raw RT score points)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_attenuation(comp, col, title, path):
    p = comp.copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({
            "critic_score": "Critic",
            "audience_score": "Audience",
        })
    )
    y = np.arange(len(p))
    vals = p[col].to_numpy(float)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(y, vals)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel(
        "Descriptive attenuation vs exact-same-sample base (%)"
    )
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def stage_balance_tables(x):
    numeric_cols = [
        "project_runtime_z",
        "project_runtime_z_sq",
        "language_english",
        "language_missing",
        "director_count",
        "writer_count",
        "principal_cast_count",
        "project_company_count_log1p",
        "project_company_count_missing",
    ]
    numeric_rows = []
    for role in CFG["scope"]["roles"]:
        for stage in CFG["scope"]["experience_categories"]:
            g = x[
                (x["role"] == role)
                & x["project_mix_core_ready_row"]
                & x["experience_stage"].eq(stage)
            ]
            row = {
                "role": role,
                "experience_stage": stage,
                "rows": int(len(g)),
                "unique_films": int(g["film_key"].nunique()),
            }
            for c in numeric_cols:
                row[f"{c}__mean"] = float(
                    pd.to_numeric(g[c], errors="coerce").mean()
                )
            numeric_rows.append(row)

    cat_rows = []
    genre_cols = [
        c for c in x.columns
        if c.startswith("genre_")
        and c not in {"genre_count_rt", "genre_count_imdb"}
    ]
    for role in CFG["scope"]["roles"]:
        for stage in CFG["scope"]["experience_categories"]:
            g = x[
                (x["role"] == role)
                & x["project_mix_core_ready_row"]
                & x["experience_stage"].eq(stage)
            ]
            for c in genre_cols:
                vals = pd.to_numeric(g[c], errors="coerce")
                if vals.notna().any():
                    cat_rows.append({
                        "role": role,
                        "experience_stage": stage,
                        "variable_family": "genre",
                        "level": c,
                        "share": float(vals.mean()),
                        "n_rows": int(len(g)),
                    })

            mpa = g["mpa_rating_group"].astype("string").fillna("__MISSING__")
            for lev, n in mpa.value_counts(dropna=False).items():
                cat_rows.append({
                    "role": role,
                    "experience_stage": stage,
                    "variable_family": "mpa_rating_group",
                    "level": str(lev),
                    "share": float(n / len(g)) if len(g) else np.nan,
                    "n_rows": int(len(g)),
                })

            dist = g["project_distributor_group"].astype(str)
            for lev, n in dist.value_counts(dropna=False).items():
                cat_rows.append({
                    "role": role,
                    "experience_stage": stage,
                    "variable_family": "distributor_group",
                    "level": str(lev),
                    "share": float(n / len(g)) if len(g) else np.nan,
                    "n_rows": int(len(g)),
                })

    return pd.DataFrame(numeric_rows), pd.DataFrame(cat_rows)


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]

    verify_hash_manifest(ROOT, ROOT / inp["v17_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    x = pd.read_csv(ROOT / inp["v17_project_mix_bridge"], low_memory=False)
    support17 = pd.read_csv(ROOT / inp["v17_role_support"])
    spec = json.loads(
        (ROOT / inp["v17_feature_spec"]).read_text(encoding="utf-8")
    )
    rec = pd.read_csv(
        ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False
    )

    for c in ["project_mix_core_ready_row", "project_mix_extended_ready_row"]:
        x[c] = as_bool(x[c])

    authorized_core = support17.loc[
        (support17["variant"] == "core")
        & support17["v18_ready"].astype(str).str.casefold().eq("true"),
        "role",
    ].tolist()
    authorized_extended = support17.loc[
        (support17["variant"] == "extended")
        & support17["v18_ready"].astype(str).str.casefold().eq("true"),
        "role",
    ].tolist()

    if sorted(authorized_core) != sorted(CFG["scope"]["roles"]):
        raise RuntimeError(
            f"Not all configured core roles authorized by v1.7: {authorized_core}"
        )
    if not authorized_extended:
        raise RuntimeError("v1.7 authorized no extended role.")

    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        *CFG["scope"]["outcomes"],
    ]
    missing = set(rec_cols) - set(rec.columns)
    if missing:
        raise KeyError(
            f"Phase 5L v0.2 reception bridge missing: {sorted(missing)}"
        )
    rec = rec[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Reception bridge has duplicate person-film-role keys.")

    merged = x.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    yr1 = pd.to_numeric(merged["release_year"], errors="coerce")
    yr2 = pd.to_numeric(merged["release_year_reception"], errors="coerce")
    mismatch = yr1.notna() & yr2.notna() & yr1.ne(yr2)
    if mismatch.any():
        raise RuntimeError(
            f"Release-year mismatch after reception join: {int(mismatch.sum())}"
        )
    merged = merged.drop(columns=["release_year_reception"])
    for outcome in CFG["scope"]["outcomes"]:
        merged[outcome] = pd.to_numeric(merged[outcome], errors="coerce")

    base_core, s_bc, d_bc, a_bc, k_bc = fit_family(
        merged,
        family="base_core_same_sample",
        sample_flag="project_mix_core_ready_row",
        design_kind="none",
        roles=authorized_core,
        spec=spec,
        apply_bh=False,
    )
    core, s_c, d_c, a_c, k_c = fit_family(
        merged,
        family="core_project_mix",
        sample_flag="project_mix_core_ready_row",
        design_kind="core",
        roles=authorized_core,
        spec=spec,
        apply_bh=True,
    )
    exact_key_guard(
        k_bc, k_c,
        "base_core_same_sample", "core_project_mix"
    )

    base_ext, s_be, d_be, a_be, k_be = fit_family(
        merged,
        family="base_extended_same_sample",
        sample_flag="project_mix_extended_ready_row",
        design_kind="none",
        roles=authorized_extended,
        spec=spec,
        apply_bh=False,
    )
    ext, s_e, d_e, a_e, k_e = fit_family(
        merged,
        family="extended_project_mix",
        sample_flag="project_mix_extended_ready_row",
        design_kind="extended",
        roles=authorized_extended,
        spec=spec,
        apply_bh=True,
    )
    exact_key_guard(
        k_be, k_e,
        "base_extended_same_sample", "extended_project_mix"
    )

    core_comp = focal_table(base_core, "base").merge(
        focal_table(core, "core"),
        on=["role", "outcome"],
        how="inner",
        validate="one_to_one",
    )
    core_comp["comparison"] = "base_core_vs_core"
    core_comp["adjusted_minus_base"] = (
        core_comp["core__estimate"] - core_comp["base__estimate"]
    )
    core_comp["attenuation_percent_vs_base"] = [
        attenuation_percent(b, a)
        for b, a in zip(core_comp["base__estimate"], core_comp["core__estimate"])
    ]

    ext_comp = focal_table(base_ext, "base").merge(
        focal_table(ext, "extended"),
        on=["role", "outcome"],
        how="inner",
        validate="one_to_one",
    )
    ext_comp["comparison"] = "base_extended_vs_extended"
    ext_comp["adjusted_minus_base"] = (
        ext_comp["extended__estimate"] - ext_comp["base__estimate"]
    )
    ext_comp["attenuation_percent_vs_base"] = [
        attenuation_percent(b, a)
        for b, a in zip(
            ext_comp["base__estimate"], ext_comp["extended__estimate"]
        )
    ]

    focal_comparison = pd.concat(
        [core_comp, ext_comp],
        ignore_index=True,
        sort=False,
    )

    model_support = pd.concat([s_bc, s_c, s_be, s_e], ignore_index=True)
    diagnostics = pd.concat([d_bc, d_c, d_be, d_e], ignore_index=True)
    design_audit = pd.concat([a_bc, a_c, a_be, a_e], ignore_index=True)
    num_bal, cat_bal = stage_balance_tables(merged)

    outcome_join_audit = {
        "version": CFG["version"],
        "v17_rows": int(len(x)),
        "joined_rows": int(len(merged)),
        "release_year_mismatches": int(mismatch.sum()),
        "core_ready_rows": int(merged["project_mix_core_ready_row"].sum()),
        "extended_ready_rows": int(
            merged["project_mix_extended_ready_row"].sum()
        ),
        "outcome_coverage": {
            c: float(merged[c].notna().mean())
            for c in CFG["scope"]["outcomes"]
        },
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.8",
        "status": "OBSERVED_PROJECT_MIX_SENSITIVITY",
        "primary_question": (
            "Does the novice-versus-established film-reception association persist "
            "after adjustment for the observed project-composition fields frozen "
            "outcome-blind in Phase 5M v1.7?"
        ),
        "base_model": (
            "reception ~ novice + veteran + chronological age-band indicators "
            "+ creator FE + release-year FE"
        ),
        "core_model": (
            "base + multi-label genre + runtime linear/quadratic + language indicators "
            "+ MPA rating group + director/writer/principal-cast counts"
        ),
        "extended_model": (
            "core + frozen top-25 distributor group + production-company count/missingness"
        ),
        "same_sample_rule": (
            "Every adjusted model is compared only against a base model fit on the "
            "exact same person-role-film rows for that role/outcome."
        ),
        "multiplicity": {
            "core": "BH across six authorized role x outcome novice coefficients",
            "extended": (
                "BH across all v1.7-authorized extended role x outcome novice coefficients"
            ),
        },
        "coefficient_change_inference": (
            "Adjusted-minus-base and percent attenuation are descriptive; no separate "
            "formal test of coefficient change is performed."
        ),
        "causal_claim_allowed": False,
        "mediation_claim_allowed": False,
        "limitations": [
            "project mix may be endogenous to professional stage",
            "budget unavailable in frozen canonical schema",
            "validated explicit franchise/sequel status unavailable",
            "unmeasured release scale, marketing, collaborator quality, and other project attributes may remain",
            "actor Rotten Tomatoes film reception is not individual acting quality",
        ],
    }

    compliance = {
        "version": CFG["version"],
        "v17_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v17_core_authorization_respected": True,
        "v17_extended_authorization_respected": True,
        "v17_frozen_feature_spec_used": True,
        "base_core_core_exact_same_rows_verified": True,
        "base_extended_extended_exact_same_rows_verified": True,
        "core_six_test_BH_family_used": True,
        "extended_authorized_cell_BH_family_used": True,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "chronological_age_band_controls": True,
        "two_way_creator_film_clustered_covariance": True,
        "coefficient_change_formally_tested": False,
        "budget_inferred": False,
        "franchise_sequel_status_inferred": False,
        "mediation_claims_allowed": False,
        "causal_claims_allowed": False,
    }

    core_f = core[core["term"] == "novice"].copy()
    ext_f = ext[ext["term"] == "novice"].copy()
    summary = {
        "version": CFG["version"],
        "core_BH_significant_novice_cells": int(
            core_f["novice_significant_bh05"].sum()
        ),
        "core_test_cells": int(len(core_f)),
        "extended_BH_significant_novice_cells": int(
            ext_f["novice_significant_bh05"].sum()
        ),
        "extended_test_cells": int(len(ext_f)),
        "core_comparisons": core_comp.to_dict(orient="records"),
        "extended_comparisons": ext_comp.to_dict(orient="records"),
        "causal_claims_made": 0,
        "mediation_claims_made": 0,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k not in {"report_dir", "figure_dir"}
    }
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["base_core_coefficients"], base_core)
    write_csv(paths["core_coefficients"], core)
    write_csv(paths["base_extended_coefficients"], base_ext)
    write_csv(paths["extended_coefficients"], ext)
    write_csv(paths["focal_comparison"], focal_comparison)
    write_csv(paths["model_support"], model_support)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_csv(paths["numeric_stage_balance"], num_bal)
    write_csv(paths["categorical_stage_balance"], cat_bal)
    write_csv(paths["design_audit"], design_audit)
    write_json(paths["outcome_join_audit"], outcome_join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figures = [
        plot_base_adjusted(
            core_comp,
            "core",
            "Phase 5M v1.8: same-sample base vs core project-mix adjustment",
            figdir / "phase5m_v18_core_base_vs_adjusted.png",
        ),
        plot_base_adjusted(
            ext_comp,
            "extended",
            "Phase 5M v1.8: same-sample base vs extended project-mix adjustment",
            figdir / "phase5m_v18_extended_base_vs_adjusted.png",
        ),
        plot_attenuation(
            core_comp,
            "attenuation_percent_vs_base",
            "Phase 5M v1.8: descriptive attenuation after core project-mix adjustment",
            figdir / "phase5m_v18_core_attenuation.png",
        ),
        plot_attenuation(
            ext_comp,
            "attenuation_percent_vs_base",
            "Phase 5M v1.8: descriptive attenuation after extended project-mix adjustment",
            figdir / "phase5m_v18_extended_attenuation.png",
        ),
    ]

    complete = (
        "PASS — Phase 5M v1.8 observed project-mix sensitivity complete.\n"
        f"Core adjusted BH-significant novice cells: "
        f"{int(core_f['novice_significant_bh05'].sum())}/{len(core_f)}\n"
        f"Extended adjusted BH-significant novice cells: "
        f"{int(ext_f['novice_significant_bh05'].sum())}/{len(ext_f)}\n"
        "Same-sample base/adjusted comparisons: VERIFIED\n"
        "Coefficient-change significance tests: 0\n"
        "Causal claims made: 0\n"
        "Mediation claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["base_core_coefficients"], paths["core_coefficients"],
        paths["base_extended_coefficients"], paths["extended_coefficients"],
        paths["focal_comparison"], paths["model_support"],
        paths["model_diagnostics"], paths["numeric_stage_balance"],
        paths["categorical_stage_balance"], paths["design_audit"],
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

    print("PASS — Phase 5M v1.8 observed project-mix sensitivity complete.")
    print("")
    print("CORE PROJECT-MIX ADJUSTMENT — EXACT SAME ROWS AS BASE")
    print("novice minus established; raw RT score points")
    for _, r in core_comp.iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"base={r['base__estimate']:+.3f}; "
            f"core={r['core__estimate']:+.3f} "
            f"(95% CI {r['core__ci95_low']:+.3f}, {r['core__ci95_high']:+.3f}); "
            f"BH p={r['core__p_adjust_bh_novice']:.6g}; "
            f"attenuation={r['attenuation_percent_vs_base']:+.1f}%; "
            f"significant={bool(r['core__novice_significant_bh05'])}"
        )

    print("")
    print("EXTENDED PROJECT-MIX ADJUSTMENT — EXACT SAME ROWS AS BASE")
    print("core + distributor + production-company scale")
    for _, r in ext_comp.iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"base={r['base__estimate']:+.3f}; "
            f"extended={r['extended__estimate']:+.3f} "
            f"(95% CI {r['extended__ci95_low']:+.3f}, "
            f"{r['extended__ci95_high']:+.3f}); "
            f"BH p={r['extended__p_adjust_bh_novice']:.6g}; "
            f"attenuation={r['attenuation_percent_vs_base']:+.1f}%; "
            f"significant={bool(r['extended__novice_significant_bh05'])}"
        )

    print("")
    print(
        f"Core adjusted BH-significant novice cells: "
        f"{int(core_f['novice_significant_bh05'].sum())}/{len(core_f)}"
    )
    print(
        f"Extended adjusted BH-significant novice cells: "
        f"{int(ext_f['novice_significant_bh05'].sum())}/{len(ext_f)}"
    )
    print("Coefficient-change comparisons are descriptive, not separately tested.")
    print("Budget and validated franchise/sequel status remain unmeasured.")
    print("Interpretation: observed project-composition sensitivity, not causal mediation.")
    print("Causal claims made: 0")
    print("Mediation claims made: 0")
    print(f"Figures written: {len(figures)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
