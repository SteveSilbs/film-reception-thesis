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

from dmc_thesis.phase5m_v11 import (
    add_previous_distinct_dmc_year,
    as_bool,
    assert_reception_blind_columns,
    bool_from_roundtrip,
    build_creator_role_year_table,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_ipcw_freeze_v11.yaml").read_text(encoding="utf-8")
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


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    lag = CFG["lagged_target_design"]
    support_cfg = CFG["support"]
    blind = CFG["reception_blind_v11"]

    verify_hash_manifest(ROOT, ROOT / inp["v09_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v10_hashes"])

    v10_summary = json.loads((ROOT / inp["v10_summary"]).read_text(encoding="utf-8"))
    if CFG["authorization"]["require_v10_ipcw_followup_authorized"]:
        if not bool(v10_summary.get("ipcw_followup_authorized", False)):
            raise RuntimeError("Phase 5M v1.0 did not authorize IPCW follow-up.")
    if CFG["authorization"]["require_at_least_one_v10_primary_fdr_signal"]:
        if int(v10_summary.get("primary_significant_fdr_count", 0)) < 1:
            raise RuntimeError("No v1.0 primary FDR signal; IPCW gate remains closed.")

    cont = pd.read_csv(ROOT / inp["v09_continuation_bridge"], low_memory=False)
    assert_reception_blind_columns(
        cont.columns, blind["forbidden_column_fragments"]
    )

    required = {
        "person_id", "role", "film_key", "release_year",
        "experience_stage", "age_band", "true_career_stage",
        "continue_within_5y", "primary_support_eligible",
    }
    missing = required - set(cont.columns)
    if missing:
        raise KeyError(f"v0.9 continuation bridge missing: {sorted(missing)}")

    cont["primary_support_eligible"] = as_bool(cont["primary_support_eligible"])
    cont["continue_within_5y"] = bool_from_roundtrip(cont["continue_within_5y"])
    cont["release_year"] = pd.to_numeric(cont["release_year"], errors="raise").astype(int)

    base = cont[
        cont["primary_support_eligible"]
        & cont["role"].isin(["actor", "director", "writer"])
        & cont["experience_stage"].notna()
        & cont["age_band"].notna()
        & cont["true_career_stage"].notna()
    ].copy()

    year_table = build_creator_role_year_table(base)
    year_table = add_previous_distinct_dmc_year(year_table)

    # Selection-risk bridge used by v1.2 to fit denominator/numerator models.
    selection_year = year_table[
        (year_table["release_year"] <= int(lag["prior_index_year_max"]))
        & year_table["continue_within_5y"].notna()
    ].copy()
    selection_year = selection_year.rename(columns={
        "release_year": "prior_release_year",
        "experience_stage": "prior_experience_stage",
        "age_band": "prior_age_band",
        "true_career_stage": "prior_true_career_stage",
        "continue_within_5y": "prior_continue_within_5y",
        "n_dmc_films_in_year": "prior_n_dmc_films_in_year",
    })

    # Map every current creator-role-year to its immediately preceding DMC year
    # and then recover the prior selection-event metadata.
    current_year = year_table[
        ["person_id", "role", "release_year", "previous_DMC_release_year"]
    ].copy()

    prior_meta = selection_year[
        [
            "person_id", "role", "prior_release_year",
            "prior_experience_stage", "prior_age_band",
            "prior_true_career_stage", "prior_continue_within_5y",
            "prior_n_dmc_films_in_year",
        ]
    ].copy()

    current_year = current_year.merge(
        prior_meta,
        left_on=["person_id", "role", "previous_DMC_release_year"],
        right_on=["person_id", "role", "prior_release_year"],
        how="left",
        validate="many_to_one",
    )
    current_year["years_since_previous_DMC_year"] = (
        current_year["release_year"] - current_year["previous_DMC_release_year"]
    )

    current_year["lagged_ipcw_structurally_eligible"] = (
        current_year["previous_DMC_release_year"].notna()
        & current_year["prior_release_year"].notna()
        & current_year["prior_continue_within_5y"].fillna(False).astype(bool)
        & (current_year["years_since_previous_DMC_year"] >= 1)
        & (
            current_year["years_since_previous_DMC_year"]
            <= int(lag["primary_horizon_years"])
        )
    )

    # Attach the year-level lag structure back to all current film rows.
    target = base.merge(
        current_year[
            [
                "person_id", "role", "release_year",
                "previous_DMC_release_year", "prior_release_year",
                "prior_experience_stage", "prior_age_band",
                "prior_true_career_stage", "prior_continue_within_5y",
                "prior_n_dmc_films_in_year",
                "years_since_previous_DMC_year",
                "lagged_ipcw_structurally_eligible",
            ]
        ],
        on=["person_id", "role", "release_year"],
        how="left",
        validate="many_to_one",
    )

    # Structural invariant: an eligible current DMC year itself proves a within-5y
    # later DMC observation from the prior year, so prior continuation must be true.
    elig = target["lagged_ipcw_structurally_eligible"].fillna(False).astype(bool)
    if not target.loc[elig, "prior_continue_within_5y"].astype(bool).all():
        raise AssertionError("Eligible target row has prior continuation != 1.")
    if not target.loc[elig, "years_since_previous_DMC_year"].between(1, 5).all():
        raise AssertionError("Eligible lag outside frozen 1-5 year range.")
    if not (target.loc[elig, "prior_release_year"] <= 2018).all():
        raise AssertionError("Eligible prior risk year exceeds right-censoring boundary.")

    # Creator eligibility for the matched weighted trajectory comparison:
    # at least one lag-eligible novice and established current film.
    e = target[elig].copy()
    counts = (
        e.groupby(["person_id", "role", "experience_stage"])
        .agg(n_films=("film_key", "nunique"))
        .reset_index()
        .pivot_table(
            index=["person_id", "role"],
            columns="experience_stage",
            values="n_films",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for c in ["novice", "established", "veteran"]:
        if c not in counts.columns:
            counts[c] = 0
    counts["novice_established_target_eligible"] = (
        (counts["novice"] >= 1) & (counts["established"] >= 1)
    )
    elig_creators = counts.loc[
        counts["novice_established_target_eligible"],
        ["person_id", "role"],
    ].assign(_matched_creator=True)

    target = target.merge(
        elig_creators,
        on=["person_id", "role"],
        how="left",
        validate="many_to_one",
    )
    target["novice_established_target_eligible_creator"] = (
        target["_matched_creator"].fillna(False).astype(bool)
    )
    target = target.drop(columns=["_matched_creator"])
    target["v12_primary_target_row"] = (
        target["lagged_ipcw_structurally_eligible"].fillna(False).astype(bool)
        & target["novice_established_target_eligible_creator"]
    )

    # Support audit.
    support_rows = []
    for role in ["actor", "director", "writer"]:
        g = target[
            (target["role"] == role)
            & target["v12_primary_target_row"]
        ].copy()
        creators = int(g["person_id"].nunique())
        films = int(g["film_key"].nunique())
        novice = int((g["experience_stage"] == "novice").sum())
        established = int((g["experience_stage"] == "established").sum())
        veteran = int((g["experience_stage"] == "veteran").sum())
        matched_creators = int(
            g[["person_id", "role"]].drop_duplicates().shape[0]
        )
        ready = (
            len(g) >= int(support_cfg["minimum_target_rows_per_role"])
            and creators >= int(support_cfg["minimum_target_creators_per_role"])
            and novice >= int(support_cfg["minimum_novice_rows_per_role"])
            and established >= int(support_cfg["minimum_established_rows_per_role"])
            and matched_creators
                >= int(support_cfg["minimum_creators_with_novice_and_established_target_rows_per_role"])
            and films >= int(support_cfg["minimum_unique_films_per_role"])
        )
        support_rows.append({
            "role": role,
            "v12_primary_target_rows": int(len(g)),
            "target_creators": creators,
            "target_unique_films": films,
            "novice_rows": novice,
            "established_rows": established,
            "veteran_rows": veteran,
            "creators_with_novice_and_established_target_rows": matched_creators,
            "v12_weighted_trajectory_ready": bool(ready),
        })
    support_audit = pd.DataFrame(support_rows)
    ready_roles = support_audit.loc[
        support_audit["v12_weighted_trajectory_ready"], "role"
    ].tolist()

    # Lag audit at role level.
    lag_rows = []
    for role in ["actor", "director", "writer"]:
        rg = target[target["role"] == role]
        eg = rg[rg["lagged_ipcw_structurally_eligible"].fillna(False).astype(bool)]
        lag_rows.append({
            "role": role,
            "all_primary_supported_film_rows": int(len(rg)),
            "rows_with_previous_distinct_dmc_year": int(
                rg["previous_DMC_release_year"].notna().sum()
            ),
            "structurally_lag_eligible_rows": int(len(eg)),
            "lag_eligible_rate": float(len(eg) / len(rg)) if len(rg) else None,
            "median_years_since_previous_dmc_year": (
                float(eg["years_since_previous_DMC_year"].median())
                if len(eg) else None
            ),
            "p90_years_since_previous_dmc_year": (
                float(eg["years_since_previous_DMC_year"].quantile(0.90))
                if len(eg) else None
            ),
            "selection_risk_creator_year_rows_through_2018": int(
                len(selection_year[selection_year["role"] == role])
            ),
            "selection_risk_events_continue_5y": int(
                selection_year.loc[
                    selection_year["role"] == role,
                    "prior_continue_within_5y",
                ].astype(bool).sum()
            ),
        })
    lag_audit = pd.DataFrame(lag_rows)

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.1",
        "status": "LAGGED_IPCW_SURVIVORSHIP_SENSITIVITY_DESIGN_FREEZE",
        "authorization": {
            "v10_ipcw_gate_open": True,
            "v10_primary_fdr_significant_count": int(
                v10_summary["primary_significant_fdr_count"]
            ),
        },
        "why_lagged": (
            "Reception used in the selection model comes from the immediately preceding "
            "distinct DMC creator-role-year, while the weighted reception outcome comes "
            "from the later DMC year. This prevents same-row outcome/predictor reuse."
        ),
        "why_one_step_not_cumulative": (
            "The v1.0 continuation endpoint uses overlapping five-year windows. Multiplying "
            "such overlapping event probabilities would double-count partially shared future "
            "risk periods. v1.2 therefore uses one-step lagged stabilized weights rather than "
            "claiming a full cumulative marginal structural model."
        ),
        "selection_model_unit": "creator-role-calendar-year",
        "target_outcome_unit": "person-film-role",
        "selection_weight_model": {
            "denominator": (
                "5y continuation ~ prior-year mean reception z + experience stage + age band + "
                "true-career stage + creator FE + release-year FE"
            ),
            "numerator": (
                "5y continuation ~ experience stage + age band + true-career stage + "
                "creator FE + release-year FE"
            ),
            "separate_by_role_and_reception_source": True,
            "probability_clip": [0.01, 0.99],
            "primary_weight_truncation_quantiles": [0.01, 0.99],
            "sensitivity_weight_truncation_quantiles": [0.05, 0.95],
        },
        "weighted_reception_model": (
            "current release-year-standardized reception ~ novice + veteran + current age-band "
            "controls + creator FE + release-year FE, on lagged-IPCW eligible creators with both "
            "novice and established target rows; compare unweighted matched sample, 1/99 IPCW, "
            "and 5/95 IPCW."
        ),
        "formal_boundary": (
            "v1.2 is a survivorship sensitivity. It may show whether the novice-vs-established "
            "association strengthens, weakens, or reverses after one-step continuation weighting, "
            "but it is not a fully identified causal correction."
        ),
        "reception_columns_loaded_in_v11": False,
        "selection_weight_models_fit_in_v11": 0,
        "weighted_reception_models_fit_in_v11": 0,
        "design_timing_note": (
            "Designed after v1.0 established selective continuation and before any IPCW weight "
            "or weighted reception trajectory was estimated."
        ),
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v09_hash_manifest_verified": True,
        "v10_hash_manifest_verified": True,
        "v10_ipcw_gate_respected": True,
        "v10_primary_fdr_signal_required_and_present": True,
        "reception_columns_loaded": False,
        "selection_weight_models_fit": 0,
        "weighted_reception_models_fit": 0,
        "same_year_films_never_ordered": True,
        "prior_risk_year_max_2018": True,
        "lagged_current_year_within_5y_required": True,
        "prior_continuation_equals_one_required": True,
        "selection_model_unit_creator_role_year": True,
        "target_model_unit_person_film_role": True,
        "one_step_weights_not_cumulative": True,
        "primary_1_99_truncation_frozen": True,
        "sensitivity_5_95_truncation_frozen": True,
        "positivity_diagnostics_frozen": True,
        "weighted_model_specification_frozen_before_weight_fitting": True,
        "roles_ready_for_v12": ready_roles,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "v10_primary_fdr_significant_count": int(
            v10_summary["primary_significant_fdr_count"]
        ),
        "v10_ipcw_gate_open": True,
        "roles": {
            r["role"]: {
                "target_rows": int(r["v12_primary_target_rows"]),
                "target_creators": int(r["target_creators"]),
                "target_unique_films": int(r["target_unique_films"]),
                "novice_rows": int(r["novice_rows"]),
                "established_rows": int(r["established_rows"]),
                "v12_ready": bool(r["v12_weighted_trajectory_ready"]),
            }
            for _, r in support_audit.iterrows()
        },
        "roles_ready_for_v12": ready_roles,
        "reception_columns_loaded": False,
        "selection_weight_models_fit": 0,
        "weighted_reception_models_fit": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["lagged_target_bridge"], target)
    write_csv_gz(paths["selection_year_bridge"], selection_year)
    write_csv(paths["support_audit"], support_audit)
    write_csv(paths["lag_structure_audit"], lag_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v1.1 lagged IPCW survivorship-sensitivity design freeze complete.\n"
        "v1.0 IPCW gate open: YES\n"
        "Reception columns loaded: NO\n"
        "Selection-weight models fit: 0\n"
        "Weighted reception models fit: 0\n"
        f"Roles ready for v1.2: {', '.join(ready_roles) if ready_roles else 'NONE'}\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["lagged_target_bridge"], paths["selection_year_bridge"],
        paths["support_audit"], paths["lag_structure_audit"], paths["protocol"],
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

    print("PASS — Phase 5M v1.1 lagged IPCW survivorship-sensitivity design freeze complete.")
    print("v1.0 IPCW gate open: YES")
    print("Reception columns loaded: NO")
    print("Selection-weight models fit: 0")
    print("Weighted reception models fit: 0")
    print("")
    print("LAGGED IPCW TARGET SUPPORT")
    for _, r in support_audit.iterrows():
        print(
            f"{r['role'].title()}: rows={int(r['v12_primary_target_rows']):,}; "
            f"creators={int(r['target_creators']):,}; films={int(r['target_unique_films']):,}; "
            f"novice={int(r['novice_rows']):,}; established={int(r['established_rows']):,}; "
            f"veteran={int(r['veteran_rows']):,}; "
            f"novice+established creators="
            f"{int(r['creators_with_novice_and_established_target_rows']):,}; "
            f"v1.2 ready={bool(r['v12_weighted_trajectory_ready'])}"
        )

    print("")
    print("LAG STRUCTURE")
    for _, r in lag_audit.iterrows():
        print(
            f"{r['role'].title()}: structurally eligible rows="
            f"{int(r['structurally_lag_eligible_rows']):,} "
            f"({100*r['lag_eligible_rate']:.1f}% of primary-supported rows); "
            f"median lag={r['median_years_since_previous_dmc_year']:.1f}y; "
            f"selection risk creator-years through 2018="
            f"{int(r['selection_risk_creator_year_rows_through_2018']):,}"
        )

    print("")
    print(f"Roles ready for Phase 5M v1.2: {', '.join(ready_roles) if ready_roles else 'NONE'}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
