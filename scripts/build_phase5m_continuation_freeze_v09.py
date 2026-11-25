from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v09 import (
    as_bool,
    assert_reception_blind_columns,
    build_credit_year_lookup,
    continuation_within_horizon,
    next_credit_after_year,
    sha256_file,
    support_switcher_count,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_continuation_freeze_v09.yaml").read_text(encoding="utf-8")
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
    cdef = CFG["continuation_definition"]
    scope = CFG["scope"]
    support_cfg = CFG["support"]
    blind = CFG["reception_blind_guardrails"]

    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])

    bridge = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)
    credits = pd.read_csv(ROOT / inp["v03_credit_year_counts"], low_memory=False)

    assert_reception_blind_columns(
        bridge.columns, blind["forbidden_column_fragments"]
    )
    assert_reception_blind_columns(
        credits.columns, blind["forbidden_column_fragments"]
    )

    required = {
        "person_id", "role", "film_key", "release_year",
        "primary_support_eligible", "experience_stage",
        "age_band", "true_career_stage",
    }
    missing = required - set(bridge.columns)
    if missing:
        raise KeyError(f"v0.3 bridge missing: {sorted(missing)}")

    bridge["primary_support_eligible"] = as_bool(bridge["primary_support_eligible"])
    base = bridge[
        bridge["primary_support_eligible"]
        & bridge["role"].isin(scope["roles"])
        & bridge["experience_stage"].notna()
        & bridge["age_band"].notna()
        & bridge["true_career_stage"].notna()
        & bridge["release_year"].notna()
    ].copy()
    base["release_year"] = pd.to_numeric(base["release_year"], errors="raise").astype(int)

    lookup = build_credit_year_lookup(credits)

    next_year = []
    for r in base[["role", "person_id", "release_year"]].itertuples(index=False):
        next_year.append(
            next_credit_after_year(
                lookup,
                role=r.role,
                person_id=r.person_id,
                index_year=int(r.release_year),
            )
        )
    base["next_qualifying_role_movie_credit_year"] = pd.array(next_year, dtype="Int64")
    base["years_to_next_qualifying_role_movie_credit"] = (
        base["next_qualifying_role_movie_credit_year"]
        - base["release_year"]
    ).astype("Int64")

    h5 = int(cdef["primary_horizon_years"])
    h3 = int(cdef["sensitivity_horizon_years"])
    last5 = int(cdef["primary_last_fully_observed_index_year"])
    last3 = int(cdef["sensitivity_last_fully_observed_index_year"])

    base["right_censored_5y"] = base["release_year"] > last5
    base["right_censored_3y"] = base["release_year"] > last3

    base["continue_within_5y"] = pd.array(
        [
            None if cens else continuation_within_horizon(
                nxt, index_year=yr, horizon_years=h5
            )
            for nxt, yr, cens in zip(
                base["next_qualifying_role_movie_credit_year"],
                base["release_year"],
                base["right_censored_5y"],
            )
        ],
        dtype="boolean",
    )
    base["continue_within_3y"] = pd.array(
        [
            None if cens else continuation_within_horizon(
                nxt, index_year=yr, horizon_years=h3
            )
            for nxt, yr, cens in zip(
                base["next_qualifying_role_movie_credit_year"],
                base["release_year"],
                base["right_censored_3y"],
            )
        ],
        dtype="boolean",
    )

    # There must never be a "future" credit from the same calendar year.
    gap = pd.to_numeric(
        base["years_to_next_qualifying_role_movie_credit"], errors="coerce"
    ).dropna()
    if (gap <= 0).any():
        raise RuntimeError("Continuation lookup produced non-positive future-credit gap.")

    # Reception-blind support audit for future FE LPM.
    support_rows = []
    for role in scope["roles"]:
        rg = base[base["role"] == role]
        for horizon, outcome in [(5, "continue_within_5y"), (3, "continue_within_3y")]:
            g = rg[rg[outcome].notna()].copy()
            events = int(g[outcome].astype(bool).sum())
            nonevents = int(len(g) - events)
            creators = int(g["person_id"].nunique())
            films = int(g["film_key"].nunique())
            switchers = support_switcher_count(
                g, creator_col="person_id", outcome_col=outcome
            )

            authorized = (
                creators >= int(support_cfg["minimum_creator_clusters_per_role"])
                and films >= int(support_cfg["minimum_film_clusters_per_role"])
                and events >= int(support_cfg["minimum_events_per_role"])
                and nonevents >= int(support_cfg["minimum_nonevents_per_role"])
                and switchers >= int(support_cfg["minimum_within_creator_outcome_switchers_per_role"])
            )
            support_rows.append({
                "role": role,
                "horizon_years": horizon,
                "continuation_outcome": outcome,
                "eligible_index_rows": int(len(g)),
                "creator_clusters": creators,
                "film_clusters": films,
                "continuation_events": events,
                "continuation_nonevents": nonevents,
                "continuation_rate": float(events / len(g)) if len(g) else None,
                "within_creator_outcome_switchers": switchers,
                "future_reception_continuation_model_ready": bool(authorized),
            })
    support_audit = pd.DataFrame(support_rows)

    primary_support = support_audit[support_audit["horizon_years"] == 5]
    ready_roles = primary_support.loc[
        primary_support["future_reception_continuation_model_ready"], "role"
    ].tolist()

    # Descriptive continuation rates by frozen career clocks only; no reception loaded.
    stage_rows = []
    for role in scope["roles"]:
        rg = base[
            (base["role"] == role)
            & base["continue_within_5y"].notna()
        ].copy()
        for variable, order in [
            ("experience_stage", ["novice", "established", "veteran"]),
            ("true_career_stage", ["early", "middle", "late"]),
            ("age_band", ["<25","25-29","30-34","35-39","40-44","45-49",
                          "50-54","55-59","60-64","65-69","70+"]),
        ]:
            for level in order:
                g = rg[rg[variable].astype(str) == level]
                if len(g) == 0:
                    continue
                events = int(g["continue_within_5y"].astype(bool).sum())
                stage_rows.append({
                    "role": role,
                    "stage_variable": variable,
                    "stage": level,
                    "n_index_rows": int(len(g)),
                    "n_creators": int(g["person_id"].nunique()),
                    "continuation_events_5y": events,
                    "continuation_rate_5y": float(events / len(g)),
                })
    stage_rates = pd.DataFrame(stage_rows)

    censor_rows = []
    for role in scope["roles"]:
        rg = base[base["role"] == role]
        censor_rows.append({
            "role": role,
            "all_index_rows": int(len(rg)),
            "right_censored_5y_rows": int(rg["right_censored_5y"].sum()),
            "right_censored_5y_rate": float(rg["right_censored_5y"].mean()),
            "fully_observed_5y_rows": int((~rg["right_censored_5y"]).sum()),
            "right_censored_3y_rows": int(rg["right_censored_3y"].sum()),
            "right_censored_3y_rate": float(rg["right_censored_3y"].mean()),
            "fully_observed_3y_rows": int((~rg["right_censored_3y"]).sum()),
        })
    censoring = pd.DataFrame(censor_rows)

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.9",
        "status": "RECEPTION_BLIND_SELECTIVE_CONTINUATION_DESIGN_FREEZE",
        "purpose": (
            "Test the survivorship-selection threat to creator-life-cycle reception results by "
            "asking whether current film reception predicts subsequent qualifying role-specific "
            "movie continuation."
        ),
        "continuation_definition": {
            "primary": (
                "at least one qualifying same-role IMDb movie credit in calendar years 1-5 "
                "after the DMC index-film release year"
            ),
            "sensitivity": (
                "at least one qualifying same-role IMDb movie credit in calendar years 1-3 "
                "after the DMC index-film release year"
            ),
            "same_year": "ignored because within-calendar-year order is not identified",
            "five_year_last_index_year": last5,
            "three_year_last_index_year": last3,
        },
        "future_v10_primary": (
            "continue_within_5y ~ release-year-standardized current-film reception + "
            "experience-stage indicators + creator FE + release-year FE; LPM with "
            "two-way creator/film clustered SEs. Run separately by role and critic/audience."
        ),
        "future_v10_sensitivities": [
            "same model with 3-year continuation outcome",
            "5-year model additionally adjusting 5-year chronological age bands",
            "5-year model additionally adjusting reconstructed true-career stage",
            "5-year reception x experience-stage interaction model",
        ],
        "primary_focal_multiplicity": "BH across 6 role x reception-source coefficients",
        "selection_interpretation": (
            "Positive reception coefficient means better-received current films are associated "
            "with higher subsequent qualifying-movie continuation probability within creator. "
            "That is evidence of selective continuation, not a causal effect of reception."
        ),
        "future_ipcw_gate": (
            "A separately frozen IPCW trajectory sensitivity is authorized only if at least one "
            "primary reception-continuation coefficient survives FDR."
        ),
        "actor_boundary": (
            "Actor continuation means another IMDb principal movie acting credit, not exhaustive "
            "acting employment and not permanent career survival."
        ),
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
        "design_timing_note": (
            "This phase was designed after observing Phase 5M v0.8 clock-decomposition results, "
            "but before joining reception to the continuation outcome or estimating any "
            "reception-continuation association."
        ),
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
        "continuation_horizons_frozen_before_reception_join": True,
        "right_censoring_rules_frozen_before_reception_join": True,
        "primary_lpm_specification_frozen_before_reception_join": True,
        "primary_six_test_bh_family_frozen_before_reception_join": True,
        "three_year_sensitivity_frozen_before_reception_join": True,
        "age_band_sensitivity_frozen_before_reception_join": True,
        "true_career_stage_sensitivity_frozen_before_reception_join": True,
        "stage_interaction_frozen_before_reception_join": True,
        "ipcw_gate_frozen_before_reception_join": True,
        "same_year_credit_not_ordered": True,
        "actor_principal_credit_limitation_explicit": True,
        "roles_ready_for_v10_primary": ready_roles,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "primary_5y_support": {
            r["role"]: {
                "eligible_index_rows": int(r["eligible_index_rows"]),
                "creator_clusters": int(r["creator_clusters"]),
                "film_clusters": int(r["film_clusters"]),
                "events": int(r["continuation_events"]),
                "nonevents": int(r["continuation_nonevents"]),
                "continuation_rate": float(r["continuation_rate"]),
                "within_creator_switchers": int(r["within_creator_outcome_switchers"]),
                "ready": bool(r["future_reception_continuation_model_ready"]),
            }
            for _, r in primary_support.iterrows()
        },
        "roles_ready_for_v10_primary": ready_roles,
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["continuation_bridge"], base)
    write_csv(paths["support_audit"], support_audit)
    write_csv(paths["stage_event_rates"], stage_rates)
    write_csv(paths["censoring_audit"], censoring)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v0.9 reception-blind selective-continuation design freeze complete.\n"
        "Reception columns loaded: NO\n"
        "Reception-continuation models fit: 0\n"
        f"Roles ready for 5-year primary model: {', '.join(ready_roles) if ready_roles else 'NONE'}\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["continuation_bridge"], paths["support_audit"], paths["stage_event_rates"],
        paths["censoring_audit"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"],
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

    print("PASS — Phase 5M v0.9 reception-blind selective-continuation design freeze complete.")
    print("Reception columns loaded: NO")
    print("Reception-continuation models fit: 0")
    print("")
    print("PRIMARY 5-YEAR CONTINUATION SUPPORT")
    for _, r in primary_support.iterrows():
        print(
            f"{r['role'].title()}: rows={int(r['eligible_index_rows']):,}; "
            f"creators={int(r['creator_clusters']):,}; films={int(r['film_clusters']):,}; "
            f"continue={int(r['continuation_events']):,}; "
            f"no-continue={int(r['continuation_nonevents']):,}; "
            f"rate={100*r['continuation_rate']:.1f}%; "
            f"within-creator switchers={int(r['within_creator_outcome_switchers']):,}; "
            f"v1.0 ready={bool(r['future_reception_continuation_model_ready'])}"
        )

    print("")
    print("RIGHT-CENSORING AUDIT")
    for _, r in censoring.iterrows():
        print(
            f"{r['role'].title()}: 5y fully observed={int(r['fully_observed_5y_rows']):,} "
            f"({100*(1-r['right_censored_5y_rate']):.1f}%); "
            f"3y fully observed={int(r['fully_observed_3y_rows']):,} "
            f"({100*(1-r['right_censored_3y_rate']):.1f}%)"
        )

    print("")
    print(f"Roles ready for Phase 5M v1.0 primary: {', '.join(ready_roles) if ready_roles else 'NONE'}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
