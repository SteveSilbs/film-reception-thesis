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

from dmc_thesis.phase5l_v03 import (
    bh_adjust,
    fit_two_way_fe,
    holm_adjust,
    sha256_file,
    stage_from_age_band,
    verify_hash_manifest,
)

CFG_PATH = ROOT / "config" / "phase5l_creator_age_v03.yaml"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.casefold().map({"true": True, "false": False}).fillna(False)


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    out = cfg["outputs"]
    pm = cfg["primary_models"]
    inf = cfg["inference"]

    # Freeze to exact upstream artifacts before inference.
    verify_hash_manifest(ROOT, ROOT / inp["v01_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v02_hashes"])

    bridge = pd.read_csv(ROOT / inp["v02_bridge"], low_memory=False)
    support = pd.read_csv(ROOT / inp["v01_creator_support"], low_memory=False)

    required = {
        "person_id", "role", "film_key", "release_year", "age_band",
        "critic_score", "audience_score",
    }
    missing = required - set(bridge.columns)
    if missing:
        raise KeyError(f"v0.2 bridge missing required v0.3 columns: {sorted(missing)}")

    supported = support[as_bool(support["primary_support_eligible"])][["person_id", "role"]].drop_duplicates()
    supported["_primary_supported"] = True
    analysis = bridge.merge(supported, on=["person_id", "role"], how="left")
    analysis = analysis[analysis["_primary_supported"] == True].copy()
    analysis["age_stage"] = analysis["age_band"].map(stage_from_age_band)

    # Pre-inference estimand/support audit.
    support_rows = []
    for role in pm["roles"]:
        rg = analysis[analysis["role"] == role]
        for outcome in pm["outcomes"]:
            g = rg[
                rg[outcome].notna()
                & rg["age_band"].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
            ]
            for band in pm["full_age_band_order"]:
                b = g[g["age_band"] == band]
                support_rows.append({
                    "role": role,
                    "outcome": outcome,
                    "age_band": band,
                    "person_film_rows": int(len(b)),
                    "unique_creators": int(b["person_id"].nunique()),
                    "unique_films": int(b["film_key"].nunique()),
                    "release_year_min": int(b["release_year"].min()) if len(b) else None,
                    "release_year_max": int(b["release_year"].max()) if len(b) else None,
                })
    estimand_support = pd.DataFrame(support_rows)

    band_results = []
    stage_results = []
    omnibus_rows = []
    diagnostics_rows = []

    for role in pm["roles"]:
        rg = analysis[analysis["role"] == role].copy()
        for outcome in pm["outcomes"]:
            model_df = rg[
                rg[outcome].notna()
                & rg["age_band"].notna()
                & rg["age_stage"].notna()
                & rg["release_year"].notna()
                & rg["film_key"].notna()
            ].copy()

            if model_df["person_id"].nunique() < int(inf["minimum_creator_clusters"]):
                raise RuntimeError(f"Too few creator clusters for {role}/{outcome}.")
            if model_df["film_key"].nunique() < int(inf["minimum_film_clusters"]):
                raise RuntimeError(f"Too few film clusters for {role}/{outcome}.")

            bcoef, bdiag = fit_two_way_fe(
                model_df,
                outcome=outcome,
                category_col="age_band",
                categories=list(pm["full_age_band_order"]),
                reference=str(pm["full_age_band_reference"]),
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            bcoef.insert(0, "outcome", outcome)
            bcoef.insert(0, "role", role)
            bcoef["effect_sd_units"] = bcoef["estimate"] / bdiag["outcome_sd"]
            band_results.append(bcoef)

            omnibus_rows.append({
                "role": role,
                "outcome": outcome,
                "specification": "full_age_band",
                "reference": pm["full_age_band_reference"],
                "n_rows": bdiag["n_rows"],
                "n_parameters_tested": bdiag["n_parameters"],
                "wald_statistic": bdiag["omnibus_statistic"],
                "p_value": bdiag["omnibus_p_value"],
            })
            diagnostics_rows.append({
                "role": role,
                "outcome": outcome,
                "specification": "full_age_band",
                **{k: v for k, v in bdiag.items() if not isinstance(v, list)},
                "dropped_absorbed_terms": "|".join(bdiag["dropped_absorbed_terms"]),
            })

            scoef, sdiag = fit_two_way_fe(
                model_df,
                outcome=outcome,
                category_col="age_stage",
                categories=["young", "midlife", "older"],
                reference=str(pm["stage_reference"]),
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            scoef.insert(0, "outcome", outcome)
            scoef.insert(0, "role", role)
            scoef["effect_sd_units"] = scoef["estimate"] / sdiag["outcome_sd"]
            stage_results.append(scoef)
            diagnostics_rows.append({
                "role": role,
                "outcome": outcome,
                "specification": "three_stage",
                **{k: v for k, v in sdiag.items() if not isinstance(v, list)},
                "dropped_absorbed_terms": "|".join(sdiag["dropped_absorbed_terms"]),
            })

    band = pd.concat(band_results, ignore_index=True)
    stage = pd.concat(stage_results, ignore_index=True)
    omnibus = pd.DataFrame(omnibus_rows)
    diagnostics = pd.DataFrame(diagnostics_rows)

    band["p_adjust_bh_primary_family"] = bh_adjust(band["p_value"])
    stage["p_adjust_bh_primary_family"] = bh_adjust(stage["p_value"])
    omnibus["p_adjust_holm_six_models"] = holm_adjust(omnibus["p_value"])

    alpha = float(inf["alpha"])
    band["significant_fdr05"] = band["p_adjust_bh_primary_family"] < alpha
    stage["significant_fdr05"] = stage["p_adjust_bh_primary_family"] < alpha
    omnibus["significant_holm05"] = omnibus["p_adjust_holm_six_models"] < alpha

    protocol = {
        "version": cfg["version"],
        "phase": "Phase 5L v0.3",
        "status": "FROZEN_WITHIN_PERSON_INFERENCE",
        "primary_roles": list(pm["roles"]),
        "primary_outcomes": list(pm["outcomes"]),
        "sample": pm["sample"],
        "fixed_effects": ["creator", "release_year"],
        "covariance": pm["covariance"],
        "full_age_band_reference": pm["full_age_band_reference"],
        "full_age_band_order": list(pm["full_age_band_order"]),
        "three_stage_definition": {
            "young": "<35",
            "midlife": "35-54",
            "older": "55+",
            "reference": pm["stage_reference"],
        },
        "full_band_multiplicity": inf["full_band_multiple_testing"],
        "stage_multiplicity": inf["stage_multiple_testing"],
        "omnibus_multiplicity": inf["omnibus_multiple_testing"],
        "age_period_cohort_guardrail": (
            "No unrestricted linear age coefficient is interpreted with creator and release-year fixed effects. "
            "Inference is on predeclared nonlinear age-band/stage contrasts."
        ),
        "causal_age_effect_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
        "next_stage": "interpret_v03_within_person_results_then_freeze_v04_personal_best_permutation_analysis",
    }

    compliance = {
        "version": cfg["version"],
        "v01_hash_manifest_verified": True,
        "v02_hash_manifest_verified": True,
        "v01_primary_support_rule_modified": False,
        "v01_age_bands_modified": False,
        "roles_analyzed": list(pm["roles"]),
        "outcomes_analyzed": list(pm["outcomes"]),
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "two_way_cluster_creator_film": True,
        "naive_linear_age_coefficient_estimated": False,
        "full_band_reference": pm["full_age_band_reference"],
        "three_stage_cutpoints_frozen": {"young_max": 34, "midlife_min": 35, "midlife_max": 54, "older_min": 55},
        "multiple_testing_adjusted": True,
        "causal_claims_allowed": False,
        "ready_for_interpretation": True,
    }

    # Compact machine-readable summary without editorial overclaiming.
    summary_models = []
    for role in pm["roles"]:
        for outcome in pm["outcomes"]:
            o = omnibus[(omnibus["role"] == role) & (omnibus["outcome"] == outcome)].iloc[0]
            s = stage[(stage["role"] == role) & (stage["outcome"] == outcome)]
            entry = {
                "role": role,
                "outcome": outcome,
                "full_age_band_omnibus_p": float(o["p_value"]),
                "full_age_band_omnibus_p_holm": float(o["p_adjust_holm_six_models"]),
                "full_age_band_omnibus_significant_holm05": bool(o["significant_holm05"]),
                "stage_coefficients": {
                    row["term"]: {
                        "estimate_score_points_vs_midlife": float(row["estimate"]),
                        "std_error": float(row["std_error"]),
                        "p": float(row["p_value"]),
                        "p_bh": float(row["p_adjust_bh_primary_family"]),
                        "significant_fdr05": bool(row["significant_fdr05"]),
                        "effect_sd_units": float(row["effect_sd_units"]),
                    }
                    for _, row in s.iterrows()
                },
            }
            summary_models.append(entry)

    summary = {
        "version": cfg["version"],
        "primary_model_count": 6,
        "full_band_coefficient_count": int(len(band)),
        "stage_coefficient_count": int(len(stage)),
        "models": summary_models,
        "causal_claims_made": 0,
        "ready_for_interpretation": True,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv(paths["band_coefficients"], band)
    write_csv(paths["stage_coefficients"], stage)
    write_csv(paths["omnibus_tests"], omnibus)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_csv(paths["estimand_support"], estimand_support)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5L v0.3 within-person creator-age inference complete.\n"
        "Primary models: 6 (3 roles x 2 outcomes)\n"
        f"Full-band coefficients: {len(band)}\n"
        f"Three-stage coefficients: {len(stage)}\n"
        "Creator fixed effects: YES\n"
        "Release-year fixed effects: YES\n"
        "Two-way clustered SEs (creator + film): YES\n"
        "Naive linear age coefficient estimated: NO\n"
        "Multiple-testing adjustment: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["band_coefficients"], paths["stage_coefficients"], paths["omnibus_tests"],
        paths["model_diagnostics"], paths["estimand_support"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"],
    ]
    hashes = {
        "version": cfg["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in hash_targets
        },
    }
    write_json(paths["hashes"], hashes)

    print("PASS — Phase 5L v0.3 within-person creator-age inference complete.")
    print("Primary models: 6 (actor/director/writer × critic/audience)")
    print("Fixed effects: creator + release year")
    print("SEs: two-way clustered by creator + film")
    print("Full age-band reference: 40-44")
    print("Three-stage reference: midlife (35-54)")
    print("")
    for role in pm["roles"]:
        for outcome in pm["outcomes"]:
            o = omnibus[(omnibus["role"] == role) & (omnibus["outcome"] == outcome)].iloc[0]
            s = stage[(stage["role"] == role) & (stage["outcome"] == outcome)]
            print(
                f"{role.title()} / {outcome}: omnibus Holm p={o['p_adjust_holm_six_models']:.6g}; "
                f"significant={bool(o['significant_holm05'])}"
            )
            for _, row in s.iterrows():
                print(
                    f"  {row['term']} vs midlife: {row['estimate']:+.3f} points "
                    f"(95% CI {row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}); "
                    f"BH p={row['p_adjust_bh_primary_family']:.6g}; "
                    f"SD units={row['effect_sd_units']:+.3f}"
                )
    print("")
    print("Causal claims made: 0")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
