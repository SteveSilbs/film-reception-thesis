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

from dmc_thesis.phase5m_v16 import (
    as_bool,
    bh_adjust,
    category_dummies,
    fit_reception_fe,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_complete_window_replication_v16.yaml")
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


def make_design(g):
    exp = category_dummies(
        g["experience_stage"],
        categories=CFG["scope"]["experience_categories"],
        reference=CFG["scope"]["experience_reference"],
    )
    age = category_dummies(
        g["age_band"],
        categories=CFG["scope"]["age_bands"],
        reference=CFG["scope"]["age_reference"],
        prefix="ageband__",
    )
    return pd.concat([exp, age], axis=1)


def fit_family(
    x,
    *,
    family,
    sample_flag,
    outcomes,
    supported_roles,
):
    coef_rows = []
    support_rows = []
    diag_rows = []

    for role in supported_roles:
        for outcome in outcomes:
            g = x[
                (x["role"] == role)
                & x[sample_flag]
                & x[outcome].notna()
                & x["experience_stage"].notna()
                & x["age_band"].notna()
            ].copy()

            design = make_design(g)
            coef, diag = fit_reception_fe(
                g,
                outcome=outcome,
                design=design,
                target_terms=["novice"],
                tol=float(CFG["inference"]["demean_tolerance"]),
                max_iter=int(CFG["inference"]["demean_max_iter"]),
            )

            if diag["n_creator_clusters"] < int(
                CFG["inference"]["minimum_creator_clusters"]
            ):
                raise RuntimeError(
                    f"{family} {role}/{outcome}: too few creator clusters."
                )
            if diag["n_film_clusters"] < int(
                CFG["inference"]["minimum_film_clusters"]
            ):
                raise RuntimeError(
                    f"{family} {role}/{outcome}: too few film clusters."
                )

            coef.insert(0, "outcome", outcome)
            coef.insert(0, "role", role)
            coef.insert(0, "family", family)
            coef_rows.append(coef)

            support_rows.append({
                "family": family,
                "role": role,
                "outcome": outcome,
                "n_rows": diag["n_rows"],
                "n_creators": diag["n_creator_clusters"],
                "n_films": diag["n_film_clusters"],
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

    coef_df = pd.concat(coef_rows, ignore_index=True)
    focal = coef_df["term"].eq("novice")
    if int(focal.sum()) != 6:
        raise RuntimeError(
            f"{family}: expected six novice coefficients, found {int(focal.sum())}."
        )
    coef_df["p_adjust_bh_novice_6"] = np.nan
    coef_df.loc[focal, "p_adjust_bh_novice_6"] = bh_adjust(
        coef_df.loc[focal, "p_value"]
    )
    coef_df["novice_significant_bh05"] = (
        coef_df["p_adjust_bh_novice_6"] < 0.05
    )

    return coef_df, pd.DataFrame(support_rows), pd.DataFrame(diag_rows)


def plot_focal(df, title, xlabel, path):
    p = df[df["term"] == "novice"].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({
            "critic_score": "Critic",
            "audience_score": "Audience",
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
    )
    p = p.reset_index(drop=True)
    y = np.arange(len(p))
    center = p["estimate"].to_numpy(float)
    lo = p["ci95_low"].to_numpy(float)
    hi = p["ci95_high"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(
        center,
        y,
        xerr=[center - lo, hi - center],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]

    verify_hash_manifest(ROOT, ROOT / inp["v15_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    bridge = pd.read_csv(ROOT / inp["v15_cohort_bridge"], low_memory=False)
    role15 = pd.read_csv(ROOT / inp["v15_role_support"])
    cohort15 = pd.read_csv(ROOT / inp["v15_cohort_support"])
    rec = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    ready_roles = role15.loc[
        role15["v16_primary_ready"].astype(str).str.casefold().eq("true"),
        "role",
    ].tolist()
    if sorted(ready_roles) != sorted(CFG["scope"]["roles"]):
        raise RuntimeError(
            f"Configured roles differ from v1.5-authorized roles: {ready_roles}"
        )

    bridge["mature_window_primary_eligible"] = as_bool(
        bridge["mature_window_primary_eligible"]
    )
    bridge["left_truncation_clean_eligible"] = as_bool(
        bridge["left_truncation_clean_eligible"]
    )

    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        *CFG["scope"]["raw_outcomes"],
        *CFG["scope"]["year_z_outcomes"],
    ]
    missing = set(rec_cols) - set(rec.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.2 reception bridge missing: {sorted(missing)}")
    rec = rec[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role reception keys.")

    x = bridge.merge(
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
        raise RuntimeError(
            f"Release-year mismatch on {int(mismatch.sum())} rows."
        )
    x = x.drop(columns=["release_year_reception"])

    for c in CFG["scope"]["raw_outcomes"] + CFG["scope"]["year_z_outcomes"]:
        x[c] = pd.to_numeric(x[c], errors="coerce")

    primary, primary_support, d1 = fit_family(
        x,
        family="mature_window_primary_raw",
        sample_flag=CFG["primary"]["sample_flag"],
        outcomes=CFG["scope"]["raw_outcomes"],
        supported_roles=ready_roles,
    )
    yearz, yearz_support, d2 = fit_family(
        x,
        family="mature_window_year_z_sensitivity",
        sample_flag=CFG["year_z_sensitivity"]["sample_flag"],
        outcomes=CFG["scope"]["year_z_outcomes"],
        supported_roles=ready_roles,
    )
    broader, broader_support, d3 = fit_family(
        x,
        family="left_truncation_clean_raw_sensitivity",
        sample_flag=CFG["broader_left_truncation_clean_sensitivity"]["sample_flag"],
        outcomes=CFG["scope"]["raw_outcomes"],
        supported_roles=ready_roles,
    )

    # Frozen descriptive debut-cohort replication.
    supported_cohorts = cohort15[
        cohort15["descriptive_stratum_supported"]
        .astype(str).str.casefold().eq("true")
    ][["role", "debut_cohort"]].copy()

    cohort_coef_rows = []
    cohort_support_rows = []
    cohort_diag_rows = []

    for r in supported_cohorts.itertuples(index=False):
        for outcome in CFG["scope"]["raw_outcomes"]:
            g = x[
                (x["role"] == r.role)
                & x["mature_window_primary_eligible"]
                & x["debut_cohort"].eq(r.debut_cohort)
                & x[outcome].notna()
                & x["experience_stage"].notna()
                & x["age_band"].notna()
            ].copy()

            design = make_design(g)
            coef, diag = fit_reception_fe(
                g,
                outcome=outcome,
                design=design,
                target_terms=["novice"],
                tol=float(CFG["inference"]["demean_tolerance"]),
                max_iter=int(CFG["inference"]["demean_max_iter"]),
            )
            if diag["n_creator_clusters"] < int(
                CFG["inference"]["minimum_creator_clusters"]
            ):
                raise RuntimeError(
                    f"Cohort {r.role}/{r.debut_cohort}/{outcome}: "
                    "too few creator clusters."
                )
            if diag["n_film_clusters"] < int(
                CFG["inference"]["minimum_film_clusters"]
            ):
                raise RuntimeError(
                    f"Cohort {r.role}/{r.debut_cohort}/{outcome}: "
                    "too few film clusters."
                )

            coef.insert(0, "outcome", outcome)
            coef.insert(0, "debut_cohort", r.debut_cohort)
            coef.insert(0, "role", r.role)
            coef.insert(0, "family", "debut_cohort_descriptive")
            coef["formal_significance_claim_allowed"] = False
            cohort_coef_rows.append(coef)

            cohort_support_rows.append({
                "role": r.role,
                "debut_cohort": r.debut_cohort,
                "outcome": outcome,
                "n_rows": diag["n_rows"],
                "n_creators": diag["n_creator_clusters"],
                "n_films": diag["n_film_clusters"],
                "novice_rows": int((g["experience_stage"] == "novice").sum()),
                "established_rows": int(
                    (g["experience_stage"] == "established").sum()
                ),
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
            })
            cohort_diag_rows.append({
                "family": "debut_cohort_descriptive",
                "role": r.role,
                "debut_cohort": r.debut_cohort,
                "outcome": outcome,
                **diag,
            })

    cohort_coef = pd.concat(cohort_coef_rows, ignore_index=True)
    cohort_support_used = pd.DataFrame(cohort_support_rows)
    diagnostics = pd.concat(
        [d1, d2, d3, pd.DataFrame(cohort_diag_rows)],
        ignore_index=True,
        sort=False,
    )

    outcome_join_audit = {
        "version": CFG["version"],
        "v15_bridge_rows": int(len(bridge)),
        "joined_rows": int(len(x)),
        "release_year_mismatches": int(mismatch.sum()),
        "mature_window_primary_rows": int(
            x["mature_window_primary_eligible"].sum()
        ),
        "left_truncation_clean_rows": int(
            x["left_truncation_clean_eligible"].sum()
        ),
        "outcome_coverage": {
            c: float(x[c].notna().mean())
            for c in CFG["scope"]["raw_outcomes"]
            + CFG["scope"]["year_z_outcomes"]
        },
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.6",
        "status": "COMPLETE_WINDOW_DEBUT_COHORT_REPLICATION",
        "primary_question": (
            "Does the novice-versus-established reception association persist among "
            "creators whose reconstructed role-specific debut is observed within the "
            "DMC era and who have at least 15 calendar years of administrative follow-up "
            "to the 2023 source boundary?"
        ),
        "primary_sample": (
            "Reconstructed role-specific debut 1970-2008, Phase 5L primary support, "
            ">=8 unique films, >=2 novice films, >=2 established films."
        ),
        "primary_model": (
            "raw reception ~ novice + veteran + 5-year chronological age-band indicators "
            "+ creator FE + release-year FE; established reference; two-way creator/film "
            "clustered SE."
        ),
        "primary_multiplicity": "BH across six role x raw outcome novice coefficients.",
        "sensitivities": [
            "same mature-window model using release-year-standardized outcomes, BH across six",
            "same raw-score model on broader post-1970 left-truncation-clean sample, BH across six",
            "descriptive raw-score replication within v1.5-supported debut cohorts",
        ],
        "cohort_significance_boundary": (
            "Cohort-stratum coefficients retain cluster-robust CIs and raw p-values but "
            "are descriptive only; no cohort-specific formal significance family is claimed."
        ),
        "window_boundary": (
            "The 1970-2008 mature-window restriction reduces obvious left and right "
            "administrative truncation but does not create complete lifetime observation."
        ),
        "causal_claim_allowed": False,
        "actor_boundary": (
            "Actor experience remains based on IMDb principal movie credits, and Rotten "
            "Tomatoes film reception is not individual acting quality."
        ),
    }

    compliance = {
        "version": CFG["version"],
        "v15_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v15_authorized_roles_respected": True,
        "v15_mature_window_sample_used_without_redefinition": True,
        "v15_left_truncation_clean_sample_used_without_redefinition": True,
        "primary_raw_model_matches_v15_freeze": True,
        "primary_bh_six_test_family_used": True,
        "year_z_sensitivity_matches_v15_freeze": True,
        "year_z_bh_six_test_family_used": True,
        "broader_left_truncation_clean_sensitivity_matches_v15_freeze": True,
        "broader_bh_six_test_family_used": True,
        "only_v15_supported_cohort_strata_fit": True,
        "cohort_strata_formal_significance_claims": False,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "chronological_age_band_controls": True,
        "two_way_creator_film_clustered_covariance": True,
        "causal_claims_allowed": False,
    }

    def focal_records(df):
        return df[df["term"] == "novice"].copy()

    summary = {
        "version": CFG["version"],
        "primary_mature_window": [
            {
                "role": r["role"],
                "outcome": r["outcome"],
                "estimate": float(r["estimate"]),
                "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                "effect_sd_units": float(r["effect_sd_units"]),
                "p_bh": float(r["p_adjust_bh_novice_6"]),
                "significant_bh05": bool(r["novice_significant_bh05"]),
            }
            for _, r in focal_records(primary).iterrows()
        ],
        "year_z_sensitivity": [
            {
                "role": r["role"],
                "outcome": r["outcome"],
                "estimate": float(r["estimate"]),
                "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                "p_bh": float(r["p_adjust_bh_novice_6"]),
                "significant_bh05": bool(r["novice_significant_bh05"]),
            }
            for _, r in focal_records(yearz).iterrows()
        ],
        "broader_left_truncation_clean": [
            {
                "role": r["role"],
                "outcome": r["outcome"],
                "estimate": float(r["estimate"]),
                "ci95": [float(r["ci95_low"]), float(r["ci95_high"])],
                "effect_sd_units": float(r["effect_sd_units"]),
                "p_bh": float(r["p_adjust_bh_novice_6"]),
                "significant_bh05": bool(r["novice_significant_bh05"]),
            }
            for _, r in focal_records(broader).iterrows()
        ],
        "supported_descriptive_role_cohorts": int(
            supported_cohorts.shape[0]
        ),
        "cohort_model_count": int(
            cohort_coef[
                ["role", "debut_cohort", "outcome"]
            ].drop_duplicates().shape[0]
        ),
        "causal_claims_made": 0,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k not in {"report_dir", "figure_dir"}
    }
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["primary_coefficients"], primary)
    write_csv(paths["primary_support"], primary_support)
    write_csv(paths["year_z_coefficients"], yearz)
    write_csv(paths["year_z_support"], yearz_support)
    write_csv(paths["broader_coefficients"], broader)
    write_csv(paths["broader_support"], broader_support)
    write_csv(paths["cohort_coefficients"], cohort_coef)
    write_csv(paths["cohort_support_used"], cohort_support_used)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_json(paths["outcome_join_audit"], outcome_join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figures = [
        plot_focal(
            primary,
            "Phase 5M v1.6 mature-window replication",
            "Novice minus established reception (raw RT score points)",
            figdir / "phase5m_v16_mature_window_primary_forest.png",
        ),
        plot_focal(
            yearz,
            "Phase 5M v1.6 mature-window release-year-z sensitivity",
            "Novice minus established reception (release-year z units)",
            figdir / "phase5m_v16_mature_window_year_z_forest.png",
        ),
        plot_focal(
            broader,
            "Phase 5M v1.6 broader post-1970 debut sensitivity",
            "Novice minus established reception (raw RT score points)",
            figdir / "phase5m_v16_left_truncation_clean_forest.png",
        ),
    ]

    # Descriptive cohort figure: novice coefficients only.
    cp = cohort_coef[cohort_coef["term"] == "novice"].copy()
    cp["label"] = (
        cp["role"].str.title()
        + " / "
        + cp["debut_cohort"]
        + " / "
        + cp["outcome"].map({
            "critic_score": "Critic",
            "audience_score": "Audience",
        })
    )
    cp = cp.reset_index(drop=True)
    y = np.arange(len(cp))
    center = cp["estimate"].to_numpy(float)
    lo = cp["ci95_low"].to_numpy(float)
    hi = cp["ci95_high"].to_numpy(float)

    fig4 = figdir / "phase5m_v16_debut_cohort_descriptive_forest.png"
    fig, ax = plt.subplots(figsize=(11, max(7, 0.34 * len(cp) + 2)))
    ax.errorbar(
        center,
        y,
        xerr=[center - lo, hi - center],
        fmt="o",
        capsize=2,
    )
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, cp["label"])
    ax.set_xlabel("Novice minus established reception (raw RT score points)")
    ax.set_title(
        "Debut-cohort replication (descriptive; no formal cohort significance claims)"
    )
    fig.tight_layout()
    fig.savefig(fig4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    figures.append(fig4)

    p_sig = int(
        primary.loc[
            primary["term"].eq("novice"),
            "novice_significant_bh05",
        ].sum()
    )
    z_sig = int(
        yearz.loc[
            yearz["term"].eq("novice"),
            "novice_significant_bh05",
        ].sum()
    )
    b_sig = int(
        broader.loc[
            broader["term"].eq("novice"),
            "novice_significant_bh05",
        ].sum()
    )

    complete = (
        "PASS — Phase 5M v1.6 complete-window debut-cohort replication complete.\n"
        "Primary mature-window raw-score models: 6\n"
        f"Primary BH-significant novice coefficients: {p_sig}/6\n"
        "Mature-window release-year-z sensitivity models: 6\n"
        f"Year-z BH-significant novice coefficients: {z_sig}/6\n"
        "Broader post-1970-debut raw-score sensitivity models: 6\n"
        f"Broader BH-significant novice coefficients: {b_sig}/6\n"
        f"Supported descriptive role/cohort strata: {supported_cohorts.shape[0]}\n"
        f"Descriptive cohort models: "
        f"{cohort_coef[['role','debut_cohort','outcome']].drop_duplicates().shape[0]}\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["primary_coefficients"], paths["primary_support"],
        paths["year_z_coefficients"], paths["year_z_support"],
        paths["broader_coefficients"], paths["broader_support"],
        paths["cohort_coefficients"], paths["cohort_support_used"],
        paths["model_diagnostics"], paths["outcome_join_audit"],
        paths["protocol"], paths["compliance"], paths["summary"],
        paths["reports_complete"], *figures,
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

    print("PASS — Phase 5M v1.6 complete-window debut-cohort replication complete.")
    print("")
    print("PRIMARY — MATURE WINDOW (TRUE DEBUT 1970-2008), RAW RECEPTION")
    print("novice minus established; age-band + creator FE + release-year FE")
    for _, r in primary[primary["term"] == "novice"].iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"{r['estimate']:+.3f} points "
            f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
            f"SD={r['effect_sd_units']:+.3f}; "
            f"BH p={r['p_adjust_bh_novice_6']:.6g}; "
            f"significant={bool(r['novice_significant_bh05'])}"
        )

    print("")
    print("MATURE-WINDOW RELEASE-YEAR-Z SENSITIVITY")
    for _, r in yearz[yearz["term"] == "novice"].iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"{r['estimate']:+.4f} z "
            f"(95% CI {r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}); "
            f"BH p={r['p_adjust_bh_novice_6']:.6g}; "
            f"significant={bool(r['novice_significant_bh05'])}"
        )

    print("")
    print("BROADER POST-1970 TRUE-DEBUT SENSITIVITY — RAW RECEPTION")
    for _, r in broader[broader["term"] == "novice"].iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"{r['estimate']:+.3f} points "
            f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}); "
            f"BH p={r['p_adjust_bh_novice_6']:.6g}; "
            f"significant={bool(r['novice_significant_bh05'])}"
        )

    print("")
    print("DEBUT-COHORT DESCRIPTIVE REPLICATION — RAW RECEPTION")
    print("(cluster-robust intervals shown; no formal cohort significance claims)")
    for _, r in cp.iterrows():
        print(
            f"{r['role'].title()} / {r['debut_cohort']} / {r['outcome']}: "
            f"{r['estimate']:+.3f} "
            f"(95% CI {r['ci95_low']:+.3f}, {r['ci95_high']:+.3f})"
        )

    print("")
    print(
        f"Primary mature-window BH-significant novice coefficients: {p_sig}/6"
    )
    print(
        f"Year-z mature-window BH-significant novice coefficients: {z_sig}/6"
    )
    print(
        f"Broader post-1970 BH-significant novice coefficients: {b_sig}/6"
    )
    print("Interpretation: career-window replication, not causal identification.")
    print("Causal claims made: 0")
    print(f"Figures written: {len(figures)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
