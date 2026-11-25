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

from dmc_thesis.phase5m_v15 import (
    as_bool,
    assert_reception_blind_columns,
    assign_debut_cohort,
    derive_debut_year,
    require_constant_debut_within_person_role,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_complete_window_freeze_v15.yaml").read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )


def creator_stage_counts(x):
    return (
        x.groupby(["person_id", "role", "experience_stage"])
        .agg(n_stage_films=("film_key", "nunique"))
        .reset_index()
        .pivot_table(
            index=["person_id", "role"],
            columns="experience_stage",
            values="n_stage_films",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    blind = CFG["outcome_blind_v15"]
    snap = CFG["snapshot"]
    samples = CFG["replication_samples"]
    gate = CFG["support_gate"]

    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v14_hashes"])

    x = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)
    assert_reception_blind_columns(
        x.columns, blind["forbidden_column_fragments"]
    )

    required = {
        "person_id", "role", "film_key", "release_year",
        "true_career_age_years", "experience_stage", "age_band",
        "primary_support_eligible",
    }
    missing = required - set(x.columns)
    if missing:
        raise KeyError(f"v0.3 bridge missing: {sorted(missing)}")

    x["primary_support_eligible"] = as_bool(x["primary_support_eligible"])
    x["release_year"] = pd.to_numeric(x["release_year"], errors="coerce")
    x["true_career_age_years"] = pd.to_numeric(
        x["true_career_age_years"], errors="coerce"
    )

    base = x[
        x["role"].isin(CFG["scope"]["roles"])
        & x["primary_support_eligible"]
        & x["release_year"].notna()
        & x["true_career_age_years"].notna()
        & x["experience_stage"].notna()
        & x["age_band"].notna()
    ].copy()
    base["release_year"] = base["release_year"].astype(int)

    base["derived_true_debut_year"] = derive_debut_year(
        base["release_year"],
        base["true_career_age_years"],
        integer_tolerance=float(
            CFG["derived_debut"]["require_integer_with_tolerance"]
        ),
    )
    invariant = require_constant_debut_within_person_role(
        base, debut_col="derived_true_debut_year"
    )

    debut_map = invariant[
        ["person_id", "role", "debut_year_min"]
    ].rename(columns={"debut_year_min": "derived_true_debut_year"})
    base = base.drop(columns=["derived_true_debut_year"]).merge(
        debut_map,
        on=["person_id", "role"],
        how="left",
        validate="many_to_one",
    )

    base["debut_cohort"] = base["derived_true_debut_year"].map(
        lambda y: assign_debut_cohort(y, CFG["debut_cohorts"])
    )

    scounts = creator_stage_counts(base)
    for c in ["novice", "established", "veteran"]:
        if c not in scounts.columns:
            scounts[c] = 0

    cbase = (
        base.groupby(["person_id", "role"], as_index=False)
        .agg(
            derived_true_debut_year=("derived_true_debut_year", "first"),
            debut_cohort=("debut_cohort", "first"),
            unique_films=("film_key", "nunique"),
            first_dmc_release_year=("release_year", "min"),
            last_dmc_release_year=("release_year", "max"),
            observed_dmc_year_span=("release_year", lambda s: int(s.max() - s.min())),
        )
        .merge(
            scounts[
                ["person_id", "role", "novice", "established", "veteran"]
            ],
            on=["person_id", "role"],
            how="left",
            validate="one_to_one",
        )
    )

    left = samples["left_truncation_clean"]
    mature = samples["mature_window_primary"]

    cbase["left_truncation_clean_eligible"] = (
        cbase["derived_true_debut_year"].between(
            int(left["debut_year_min"]), int(left["debut_year_max"])
        )
        & (cbase["unique_films"] >= int(left["creator_requirements"]["minimum_unique_films"]))
        & (cbase["novice"] >= int(left["creator_requirements"]["minimum_novice_films"]))
        & (cbase["established"] >= int(left["creator_requirements"]["minimum_established_films"]))
    )

    cbase["mature_window_primary_eligible"] = (
        cbase["derived_true_debut_year"].between(
            int(mature["debut_year_min"]), int(mature["debut_year_max"])
        )
        & (cbase["unique_films"] >= int(mature["creator_requirements"]["minimum_unique_films"]))
        & (cbase["novice"] >= int(mature["creator_requirements"]["minimum_novice_films"]))
        & (cbase["established"] >= int(mature["creator_requirements"]["minimum_established_films"]))
    )

    bridge = base.merge(
        cbase[
            [
                "person_id", "role",
                "left_truncation_clean_eligible",
                "mature_window_primary_eligible",
            ]
        ],
        on=["person_id", "role"],
        how="left",
        validate="many_to_one",
    )

    role_rows = []
    for role in CFG["scope"]["roles"]:
        rg = bridge[
            (bridge["role"] == role)
            & bridge["mature_window_primary_eligible"]
        ].copy()
        ready = (
            len(rg) >= int(gate["primary_minimum_target_rows_per_role"])
            and rg["person_id"].nunique() >= int(gate["primary_minimum_creators_per_role"])
            and rg["film_key"].nunique() >= int(gate["primary_minimum_unique_films_per_role"])
            and (rg["experience_stage"] == "novice").sum()
                >= int(gate["primary_minimum_novice_rows_per_role"])
            and (rg["experience_stage"] == "established").sum()
                >= int(gate["primary_minimum_established_rows_per_role"])
        )
        role_rows.append({
            "role": role,
            "mature_target_rows": int(len(rg)),
            "mature_creators": int(rg["person_id"].nunique()),
            "mature_unique_films": int(rg["film_key"].nunique()),
            "mature_novice_rows": int((rg["experience_stage"] == "novice").sum()),
            "mature_established_rows": int((rg["experience_stage"] == "established").sum()),
            "mature_veteran_rows": int((rg["experience_stage"] == "veteran").sum()),
            "v16_primary_ready": bool(ready),
        })
    role_support = pd.DataFrame(role_rows)

    cohort_rows = []
    strat = CFG["future_v16_sensitivities"]["debut_cohort_stratified"]
    for role in CFG["scope"]["roles"]:
        for cohort in [c["label"] for c in CFG["debut_cohorts"]]:
            g = bridge[
                (bridge["role"] == role)
                & bridge["mature_window_primary_eligible"]
                & bridge["debut_cohort"].eq(cohort)
            ]
            creators = int(g["person_id"].nunique())
            novice = int((g["experience_stage"] == "novice").sum())
            established = int((g["experience_stage"] == "established").sum())
            support_ok = (
                creators >= int(strat["minimum_creators_per_role_cohort"])
                and novice >= int(strat["minimum_novice_rows_per_role_cohort"])
                and established >= int(strat["minimum_established_rows_per_role_cohort"])
            )
            cohort_rows.append({
                "role": role,
                "debut_cohort": cohort,
                "rows": int(len(g)),
                "creators": creators,
                "unique_films": int(g["film_key"].nunique()),
                "novice_rows": novice,
                "established_rows": established,
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
                "descriptive_stratum_supported": bool(support_ok),
            })
    cohort_support = pd.DataFrame(cohort_rows)

    ready_roles = role_support.loc[
        role_support["v16_primary_ready"], "role"
    ].tolist()

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.5",
        "status": "OUTCOME_BLIND_COMPLETE_WINDOW_DEBUT_COHORT_REPLICATION_FREEZE",
        "purpose": (
            "Test whether the novice-versus-established reception pattern replicates among "
            "creators whose reconstructed role-specific debut occurs within the DMC observation "
            "era, with a primary mature-window restriction providing at least 15 calendar years "
            "between debut and the 2023 upper boundary."
        ),
        "primary_sample": (
            "Role-specific debut 1970-2008, Phase 5L primary support, >=8 unique films, "
            ">=2 novice films, >=2 established films."
        ),
        "broader_sensitivity_sample": (
            "Role-specific debut >=1970, >=5 unique films, >=1 novice and >=1 established film."
        ),
        "future_primary_model": (
            "raw critic/audience reception ~ novice + veteran + chronological age-band controls "
            "+ creator FE + release-year FE; established reference; two-way creator/film clustered SE."
        ),
        "future_primary_multiplicity": "BH across six role x outcome novice coefficients.",
        "future_year_z_sensitivity": (
            "Same mature-window model using pre-existing release-year-standardized critic/audience outcomes."
        ),
        "cohort_strata": (
            "1970s, 1980s, 1990s, and 2000-2008 descriptive cluster-robust replication where "
            "support thresholds are met; no formal cohort-specific significance family."
        ),
        "timing_boundary": (
            "Designed after Phase 5M v1.4 showed stable bounded-propensity weights and minimal "
            "one-step weighting shifts, and before reception outcomes are loaded for this cohort analysis."
        ),
        "outcomes_loaded_in_v15": False,
        "reception_models_fit_in_v15": 0,
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "v14_hash_manifest_verified": True,
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
        "derived_debut_formula_frozen_before_outcome_join": True,
        "derived_debut_constant_within_person_role_verified": True,
        "left_truncation_clean_definition_frozen": True,
        "mature_window_1970_2008_definition_frozen": True,
        "mature_window_minimum_film_support_frozen": True,
        "mature_window_minimum_novice_established_support_frozen": True,
        "future_primary_model_frozen_before_outcome_join": True,
        "future_primary_bh_six_test_family_frozen_before_outcome_join": True,
        "future_year_z_sensitivity_frozen_before_outcome_join": True,
        "debut_cohort_descriptive_strata_frozen_before_outcome_join": True,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "roles_ready_for_v16_primary": ready_roles,
        "role_support": {
            r["role"]: {
                "rows": int(r["mature_target_rows"]),
                "creators": int(r["mature_creators"]),
                "films": int(r["mature_unique_films"]),
                "novice_rows": int(r["mature_novice_rows"]),
                "established_rows": int(r["mature_established_rows"]),
                "ready": bool(r["v16_primary_ready"]),
            }
            for _, r in role_support.iterrows()
        },
        "outcomes_loaded": False,
        "reception_models_fit": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["cohort_bridge"], bridge)
    write_csv(paths["creator_support"], cbase)
    write_csv(paths["role_support"], role_support)
    write_csv(paths["cohort_support"], cohort_support)
    write_csv(paths["debut_invariant_audit"], invariant)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v1.5 complete-window debut-cohort design freeze complete.\n"
        "Reception outcomes loaded: NO\n"
        "Reception models fit: 0\n"
        f"Roles ready for v1.6 primary: {', '.join(ready_roles) if ready_roles else 'NONE'}\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["cohort_bridge"], paths["creator_support"], paths["role_support"],
        paths["cohort_support"], paths["debut_invariant_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"],
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in targets
        },
    })

    print("PASS — Phase 5M v1.5 complete-window debut-cohort design freeze complete.")
    print("Reception outcomes loaded: NO")
    print("Reception models fit: 0")
    print("")
    print("MATURE-WINDOW PRIMARY SUPPORT — reconstructed role-specific debut 1970-2008")
    for _, r in role_support.iterrows():
        print(
            f"{r['role'].title()}: rows={int(r['mature_target_rows']):,}; "
            f"creators={int(r['mature_creators']):,}; "
            f"films={int(r['mature_unique_films']):,}; "
            f"novice={int(r['mature_novice_rows']):,}; "
            f"established={int(r['mature_established_rows']):,}; "
            f"veteran={int(r['mature_veteran_rows']):,}; "
            f"v1.6 ready={bool(r['v16_primary_ready'])}"
        )
    print("")
    print("SUPPORTED DEBUT-COHORT DESCRIPTIVE STRATA")
    for _, r in cohort_support[cohort_support["descriptive_stratum_supported"]].iterrows():
        print(
            f"{r['role'].title()} / {r['debut_cohort']}: "
            f"creators={int(r['creators']):,}; rows={int(r['rows']):,}; "
            f"novice={int(r['novice_rows']):,}; established={int(r['established_rows']):,}"
        )
    print("")
    print(f"Roles ready for Phase 5M v1.6 primary: {', '.join(ready_roles) if ready_roles else 'NONE'}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
