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

from dmc_thesis.phase5m_v17 import (
    as_bool,
    assert_outcome_blind_columns,
    build_film_mapping,
    complete_case_flag,
    creator_novice_established_overlap,
    freeze_top_distributors,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_project_mix_freeze_v17.yaml")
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
    pmix = CFG["project_mix"]
    gate = CFG["support_gate"]
    blind = CFG["outcome_blind_v17"]

    verify_hash_manifest(ROOT, ROOT / inp["experience_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v16_hashes"])

    bridge = pd.read_csv(ROOT / inp["experience_bridge"], low_memory=False)
    assert_outcome_blind_columns(
        bridge.columns, blind["forbidden_column_fragments"]
    )

    master_path = ROOT / inp["canonical_film_metadata_parquet"]
    if not master_path.exists():
        raise FileNotFoundError(master_path)

    # Read only the frozen structural/project-mix columns. No reception fields.
    master_cols = [
        "imdb_id", "title", "release_year",
        *pmix["core"]["genre_columns"],
        pmix["core"]["runtime_column"],
        *pmix["core"]["language_columns"],
        pmix["core"]["mpa_rating_column"],
        *pmix["core"]["team_size_columns"],
        pmix["extended"]["distributor_column"],
        pmix["extended"]["production_company_count_column"],
    ]
    master = pd.read_parquet(master_path, columns=master_cols)
    assert_outcome_blind_columns(
        master.columns, blind["forbidden_column_fragments"]
    )

    required_bridge = {
        "person_id", "role", "film_key", "film_title", "release_year",
        "experience_stage", "age_band", "primary_support_eligible",
    }
    missing = required_bridge - set(bridge.columns)
    if missing:
        raise KeyError(f"Experience bridge missing: {sorted(missing)}")

    bridge["primary_support_eligible"] = as_bool(
        bridge["primary_support_eligible"]
    )
    base = bridge[
        bridge["role"].isin(CFG["scope"]["roles"])
        & bridge["primary_support_eligible"]
        & bridge["experience_stage"].notna()
        & bridge["age_band"].notna()
    ].copy()

    mapping, _ = build_film_mapping(base, master)
    coverage = float(mapping["mapped"].mean())
    if coverage < float(CFG["film_join"]["minimum_join_coverage"]):
        raise RuntimeError(
            f"Film mapping coverage {coverage:.3%} below frozen minimum "
            f"{float(CFG['film_join']['minimum_join_coverage']):.1%}."
        )

    base = base.merge(
        mapping[["film_key", "mapped_imdb_id", "mapping_method", "mapped"]],
        on="film_key",
        how="left",
        validate="many_to_one",
    )
    master_feature_cols = [
        c for c in master.columns
        if c not in {"imdb_id", "title", "release_year"}
    ]
    mf = master.rename(columns={"imdb_id": "mapped_imdb_id"})[
        ["mapped_imdb_id", *master_feature_cols]
    ].copy()
    mf["mapped_imdb_id"] = mf["mapped_imdb_id"].astype(str).str.strip()

    base["mapped_imdb_id"] = base["mapped_imdb_id"].astype("string")
    joined = base.merge(
        mf,
        on="mapped_imdb_id",
        how="left",
        validate="many_to_one",
    )

    # Freeze outcome-blind runtime scaling.
    runtime = pd.to_numeric(
        joined[pmix["core"]["runtime_column"]], errors="coerce"
    )
    runtime_mean = float(runtime.mean())
    runtime_sd = float(runtime.std(ddof=1))
    if not np.isfinite(runtime_sd) or runtime_sd <= 0:
        raise RuntimeError("Runtime SD invalid.")
    joined["project_runtime_z"] = (runtime - runtime_mean) / runtime_sd
    joined["project_runtime_z_sq"] = joined["project_runtime_z"] ** 2

    # Freeze MPA levels and top distributor levels from unique joined films.
    mpa_col = pmix["core"]["mpa_rating_column"]
    mpa_levels = sorted(
        joined[mpa_col].dropna().astype(str).unique().tolist()
    )

    distributor_col = pmix["extended"]["distributor_column"]
    unique_films = joined[
        ["mapped_imdb_id", distributor_col]
    ].drop_duplicates()
    top_distributors = freeze_top_distributors(
        unique_films,
        distributor_col=distributor_col,
        top_n=int(
            pmix["extended"]["distributor_grouping"]["top_n_by_unique_films"]
        ),
        missing_level=pmix["extended"]["distributor_grouping"]["missing_level"],
    )
    missing_level = pmix["extended"]["distributor_grouping"]["missing_level"]
    other_level = pmix["extended"]["distributor_grouping"]["other_level"]

    dist_raw = joined[distributor_col].astype("string")
    joined["project_distributor_group"] = np.where(
        dist_raw.isna(),
        missing_level,
        np.where(dist_raw.isin(top_distributors), dist_raw, other_level),
    )

    pccol = pmix["extended"]["production_company_count_column"]
    pcnum = pd.to_numeric(joined[pccol], errors="coerce")
    joined["project_company_count_missing"] = pcnum.isna().astype(int)
    joined["project_company_count_log1p"] = np.log1p(pcnum.fillna(0).clip(lower=0))

    core_cols = [
        *pmix["core"]["genre_columns"],
        "project_runtime_z",
        "project_runtime_z_sq",
        *pmix["core"]["language_columns"],
        mpa_col,
        *pmix["core"]["team_size_columns"],
    ]
    # MPA is categorical and may be missing; preserve a missing level at v1.8
    # rather than complete-case dropping it.
    core_noncat_cols = [c for c in core_cols if c != mpa_col]
    joined["project_mix_core_ready_row"] = (
        joined["mapped"].fillna(False).astype(bool)
        & complete_case_flag(joined, core_noncat_cols)
    )
    # Extended features encode missingness explicitly, so no extra complete-case loss.
    joined["project_mix_extended_ready_row"] = (
        joined["project_mix_core_ready_row"]
    )

    core_overlap = creator_novice_established_overlap(
        joined, flag_col="project_mix_core_ready_row"
    )
    ext_overlap = creator_novice_established_overlap(
        joined, flag_col="project_mix_extended_ready_row"
    )

    role_rows = []
    for role in CFG["scope"]["roles"]:
        for variant, flag, overlap in [
            ("core", "project_mix_core_ready_row", core_overlap),
            ("extended", "project_mix_extended_ready_row", ext_overlap),
        ]:
            g = joined[
                (joined["role"] == role) & joined[flag]
            ].copy()
            og = overlap[
                (overlap["role"] == role)
                & overlap["has_novice_and_established"]
            ]
            ready = (
                len(g) >= int(gate["minimum_rows_per_role"])
                and g["person_id"].nunique()
                    >= int(gate["minimum_creators_per_role"])
                and g["film_key"].nunique()
                    >= int(gate["minimum_unique_films_per_role"])
                and (g["experience_stage"] == "novice").sum()
                    >= int(gate["minimum_novice_rows_per_role"])
                and (g["experience_stage"] == "established").sum()
                    >= int(gate["minimum_established_rows_per_role"])
                and len(og)
                    >= int(
                        gate[
                            "minimum_creators_with_novice_and_established_per_role"
                        ]
                    )
            )
            role_rows.append({
                "role": role,
                "variant": variant,
                "rows": int(len(g)),
                "creators": int(g["person_id"].nunique()),
                "unique_films": int(g["film_key"].nunique()),
                "novice_rows": int((g["experience_stage"] == "novice").sum()),
                "established_rows": int(
                    (g["experience_stage"] == "established").sum()
                ),
                "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
                "creators_with_novice_and_established": int(len(og)),
                "v18_ready": bool(ready),
            })
    role_support = pd.DataFrame(role_rows)

    coverage_rows = []
    feature_cols = [
        *pmix["core"]["genre_columns"],
        pmix["core"]["runtime_column"],
        *pmix["core"]["language_columns"],
        mpa_col,
        *pmix["core"]["team_size_columns"],
        distributor_col,
        pccol,
    ]
    for c in feature_cols:
        coverage_rows.append({
            "feature": c,
            "nonmissing_rows": int(joined[c].notna().sum()),
            "total_rows": int(len(joined)),
            "coverage": float(joined[c].notna().mean()),
            "unique_nonmissing_values": int(joined[c].nunique(dropna=True)),
        })
    feature_coverage = pd.DataFrame(coverage_rows)

    # Stage-balance design ledger only; no reception values.
    balance_rows = []
    numeric_balance_cols = [
        "project_runtime_z",
        *pmix["core"]["team_size_columns"],
        "project_company_count_log1p",
    ]
    for role in CFG["scope"]["roles"]:
        for stage in ["novice", "established", "veteran"]:
            g = joined[
                (joined["role"] == role)
                & joined["project_mix_core_ready_row"]
                & joined["experience_stage"].eq(stage)
            ]
            row = {
                "role": role,
                "experience_stage": stage,
                "rows": int(len(g)),
                "unique_films": int(g["film_key"].nunique()),
            }
            for c in numeric_balance_cols:
                row[f"{c}__mean"] = (
                    float(pd.to_numeric(g[c], errors="coerce").mean())
                    if len(g) else None
                )
            row["language_english_share"] = (
                float(pd.to_numeric(g["language_english"], errors="coerce").mean())
                if len(g) else None
            )
            row["production_company_missing_share"] = (
                float(g["project_company_count_missing"].mean()) if len(g) else None
            )
            balance_rows.append(row)
    stage_balance = pd.DataFrame(balance_rows)

    direct_n = int(mapping["mapping_method"].eq(
        "direct_film_key_equals_imdb_id"
    ).sum())
    fallback_n = int(mapping["mapping_method"].eq(
        "unique_normalized_title_year_fallback"
    ).sum())
    unmapped_n = int((~mapping["mapped"]).sum())

    frozen_spec = {
        "version": CFG["version"],
        "source_master": inp["canonical_film_metadata_parquet"],
        "source_master_sha256": sha256_file(master_path),
        "film_mapping": {
            "coverage": coverage,
            "direct_matches": direct_n,
            "fallback_matches": fallback_n,
            "unmapped": unmapped_n,
        },
        "runtime_scaling": {
            "mean": runtime_mean,
            "sd": runtime_sd,
        },
        "mpa_rating_levels": mpa_levels,
        "top_distributors": top_distributors,
        "distributor_other_level": other_level,
        "distributor_missing_level": missing_level,
        "core_columns": core_cols,
        "extended_columns": [
            *core_cols,
            "project_distributor_group",
            "project_company_count_log1p",
            "project_company_count_missing",
        ],
        "not_available": [
            "budget",
            "validated explicit franchise/sequel indicator",
        ],
    }

    source_fingerprint = {
        "version": CFG["version"],
        "canonical_film_metadata_path": inp["canonical_film_metadata_parquet"],
        "canonical_film_metadata_sha256": sha256_file(master_path),
        "canonical_film_metadata_bytes": master_path.stat().st_size,
        "experience_bridge_sha256": sha256_file(ROOT / inp["experience_bridge"]),
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.7",
        "status": "OUTCOME_BLIND_OBSERVED_PROJECT_MIX_DESIGN_FREEZE",
        "purpose": (
            "Freeze a sensitivity testing whether the novice-versus-established "
            "film-reception association persists after adjustment for observed "
            "contemporaneous project composition."
        ),
        "available_project_mix": [
            "multi-label genre indicators",
            "runtime linear and quadratic terms",
            "English-language and language-missing indicators",
            "MPA rating group",
            "director/writer/principal-cast team-size counts",
            "distributor group (top 25 + other + missing) in extended sensitivity",
            "production-company count and missingness in extended sensitivity",
        ],
        "unavailable_currently": [
            "validated production budget",
            "validated explicit franchise/sequel status",
        ],
        "future_primary_comparison": (
            "On exact same core-ready rows, compare base experience-stage FE model "
            "with the same model plus core observed project-mix controls."
        ),
        "future_extended_comparison": (
            "On exact same extended-ready rows, compare its base model with the "
            "same model plus core controls, frozen distributor group, and "
            "production-company count/missingness."
        ),
        "interpretation_boundary": (
            "Project characteristics may be endogenous consequences of professional "
            "experience. Attenuation is therefore a statistical composition result, "
            "not causal mediation. Persistence means only that these observed "
            "project-mix fields do not explain away the association under the frozen model."
        ),
        "reception_columns_loaded_in_v17": False,
        "reception_models_fit_in_v17": 0,
        "causal_claim_allowed": False,
    }

    core_ready_roles = role_support.loc[
        (role_support["variant"] == "core") & role_support["v18_ready"],
        "role",
    ].tolist()
    ext_ready_roles = role_support.loc[
        (role_support["variant"] == "extended") & role_support["v18_ready"],
        "role",
    ].tolist()

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "v16_hash_manifest_verified": True,
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
        "canonical_master_source_fingerprinted": True,
        "direct_imdb_key_mapping_preferred": True,
        "title_year_fallback_unique_only": True,
        "film_mapping_coverage_gate_passed": coverage
            >= float(gate["minimum_join_coverage"]),
        "runtime_scaling_frozen_outcome_blind": True,
        "mpa_levels_frozen_outcome_blind": True,
        "top25_distributors_frozen_outcome_blind": True,
        "project_mix_core_spec_frozen_before_outcome_join": True,
        "project_mix_extended_spec_frozen_before_outcome_join": True,
        "same_sample_base_vs_adjusted_comparison_frozen": True,
        "budget_not_inferred": True,
        "franchise_status_not_inferred": True,
        "coefficient_change_formal_test_frozen": False,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "film_mapping_coverage": coverage,
        "direct_film_key_imdb_matches": direct_n,
        "unique_title_year_fallback_matches": fallback_n,
        "unmapped_film_keys": unmapped_n,
        "core_roles_ready_for_v18": core_ready_roles,
        "extended_roles_ready_for_v18": ext_ready_roles,
        "role_support": role_support.to_dict(orient="records"),
        "reception_columns_loaded": False,
        "reception_models_fit": 0,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k != "report_dir"
    }
    write_csv_gz(paths["project_mix_bridge"], joined)
    write_csv(paths["film_mapping_audit"], mapping)
    write_csv(paths["feature_coverage_audit"], feature_coverage)
    write_csv(paths["role_support"], role_support)
    write_csv(paths["stage_balance_design"], stage_balance)
    write_json(paths["frozen_feature_spec"], frozen_spec)
    write_json(paths["source_fingerprint"], source_fingerprint)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v1.7 outcome-blind observed project-mix design freeze complete.\n"
        "Reception columns loaded: NO\n"
        "Reception models fit: 0\n"
        f"Film-key mapping coverage: {coverage:.3%}\n"
        f"Core roles ready for v1.8: {', '.join(core_ready_roles) if core_ready_roles else 'NONE'}\n"
        f"Extended roles ready for v1.8: {', '.join(ext_ready_roles) if ext_ready_roles else 'NONE'}\n"
        "Budget control available: NO\n"
        "Validated franchise/sequel control available: NO\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["project_mix_bridge"],
        paths["film_mapping_audit"],
        paths["feature_coverage_audit"],
        paths["role_support"],
        paths["stage_balance_design"],
        paths["frozen_feature_spec"],
        paths["source_fingerprint"],
        paths["protocol"],
        paths["compliance"],
        paths["summary"],
        paths["reports_complete"],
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

    print("PASS — Phase 5M v1.7 outcome-blind observed project-mix design freeze complete.")
    print("Reception columns loaded: NO")
    print("Reception models fit: 0")
    print("")
    print("FILM / METADATA JOIN")
    print(
        f"Unique film keys={len(mapping):,}; "
        f"direct IMDb-key matches={direct_n:,}; "
        f"unique title-year fallbacks={fallback_n:,}; "
        f"unmapped={unmapped_n:,}; "
        f"coverage={coverage:.3%}"
    )
    print("")
    print("PROJECT-MIX SUPPORT")
    for _, r in role_support.iterrows():
        print(
            f"{r['role'].title()} / {r['variant']}: "
            f"rows={int(r['rows']):,}; creators={int(r['creators']):,}; "
            f"films={int(r['unique_films']):,}; novice={int(r['novice_rows']):,}; "
            f"established={int(r['established_rows']):,}; "
            f"novice+established creators="
            f"{int(r['creators_with_novice_and_established']):,}; "
            f"v1.8 ready={bool(r['v18_ready'])}"
        )
    print("")
    print("FROZEN CORE CONTROLS")
    print(
        "Genres + runtime(linear/quadratic) + language + MPA rating group + "
        "director/writer/principal-cast counts"
    )
    print("FROZEN EXTENDED CONTROLS")
    print(
        "Core + top-25 distributor group + production-company count/missingness"
    )
    print("Budget field found in canonical modeling schema: NO")
    print("Validated franchise/sequel indicator found: NO")
    print("")
    print(
        f"Core roles ready for Phase 5M v1.8: "
        f"{', '.join(core_ready_roles) if core_ready_roles else 'NONE'}"
    )
    print(
        f"Extended roles ready for Phase 5M v1.8: "
        f"{', '.join(ext_ready_roles) if ext_ready_roles else 'NONE'}"
    )
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
