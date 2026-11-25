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

from dmc_thesis.phase5m_v03 import (
    add_credit_count,
    as_bool,
    assert_outcome_blind_columns,
    build_credit_lookup,
    counts_before_and_same_year,
    experience_stage,
    locate_unique_source,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load((ROOT / "config/phase5m_experience_clock_v03.yaml").read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def scan_movie_years(path, *, chunk_size, min_year, max_year):
    movie_years = {}
    reader = pd.read_csv(
        path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=True,
        usecols=["tconst", "titleType", "startYear"],
        chunksize=chunk_size, low_memory=False,
    )
    for i, chunk in enumerate(reader, 1):
        x = chunk[chunk["titleType"].eq("movie")].copy()
        if len(x):
            x["startYear"] = pd.to_numeric(x["startYear"], errors="coerce")
            x = x[x["startYear"].between(min_year, max_year)]
            movie_years.update(zip(x["tconst"].astype(str), x["startYear"].astype(int)))
        if i % 10 == 0:
            print(f"  title.basics chunks: {i}; qualifying movies={len(movie_years):,}")
    return movie_years


def scan_actor_credit_years(path, movie_years, target_people, *, chunk_size, categories, store):
    reader = pd.read_csv(
        path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=True,
        usecols=["tconst", "nconst", "category"],
        chunksize=chunk_size, low_memory=False,
    )
    for i, chunk in enumerate(reader, 1):
        x = chunk[
            chunk["category"].isin(categories)
            & chunk["nconst"].isin(target_people)
        ][["tconst", "nconst"]].copy()
        if len(x):
            x["credit_year"] = x["tconst"].map(movie_years)
            x = x.dropna(subset=["credit_year"])
            if len(x):
                x["credit_year"] = x["credit_year"].astype(int)
                x = x.drop_duplicates(["nconst", "tconst"])
                g = (
                    x.groupby(["nconst", "credit_year"])["tconst"]
                    .nunique().reset_index(name="n")
                )
                for r in g.itertuples(index=False):
                    add_credit_count(
                        store, role="actor", person_id=r.nconst,
                        year=r.credit_year, count=r.n
                    )
        if i % 20 == 0:
            npeople = len({pid for role, pid, year in store if role == "actor"})
            print(f"  title.principals chunks: {i}; actor people with credits={npeople:,}")


def scan_crew_credit_years(path, movie_years, director_people, writer_people, *, chunk_size, store):
    reader = pd.read_csv(
        path, sep="\t", dtype=str, na_values=["\\N"], keep_default_na=True,
        usecols=["tconst", "directors", "writers"],
        chunksize=chunk_size, low_memory=False,
    )
    for i, chunk in enumerate(reader, 1):
        for role, col, targets in [
            ("director", "directors", director_people),
            ("writer", "writers", writer_people),
        ]:
            x = chunk[["tconst", col]].dropna(subset=[col]).copy()
            if len(x):
                x[col] = x[col].astype(str).str.split(",")
                x = x.explode(col)
                x[col] = x[col].astype(str).str.strip()
                x = x[x[col].isin(targets)]
                if len(x):
                    x["credit_year"] = x["tconst"].map(movie_years)
                    x = x.dropna(subset=["credit_year"])
                    if len(x):
                        x["credit_year"] = x["credit_year"].astype(int)
                        x = x.drop_duplicates([col, "tconst"])
                        g = (
                            x.groupby([col, "credit_year"])["tconst"]
                            .nunique().reset_index(name="n")
                        )
                        for r in g.itertuples(index=False):
                            add_credit_count(
                                store, role=role, person_id=getattr(r, col),
                                year=r.credit_year, count=r.n
                            )
        if i % 20 == 0:
            nd = len({pid for role, pid, year in store if role == "director"})
            nw = len({pid for role, pid, year in store if role == "writer"})
            print(f"  title.crew chunks: {i}; directors={nd:,}; writers={nw:,}")


def main():
    inp = CFG["inputs"]
    rec = CFG["reconstruction"]
    blind = CFG["outcome_blind"]
    out = CFG["outputs"]
    support_cfg = CFG["support"]

    input_strings = [str(v) for v in inp.values() if isinstance(v, str)]
    bad = [
        s for s in input_strings
        if any(f.casefold() in s.casefold() for f in blind["forbidden_input_fragments"])
    ]
    if bad:
        raise AssertionError(f"Outcome-blind input violation: {bad}")

    verify_hash_manifest(ROOT, ROOT / inp["v011_hashes"])
    bridge = pd.read_csv(ROOT / inp["v011_true_career_bridge"], low_memory=False)
    assert_outcome_blind_columns(bridge.columns, blind["forbidden_column_fragments"])

    required = {
        "person_id", "role", "film_key", "release_year", "age_at_release", "age_band",
        "debut_age_approx", "debut_age_group", "true_career_age_years",
        "true_career_stage", "primary_support_eligible",
    }
    missing = required - set(bridge.columns)
    if missing:
        raise KeyError(f"v0.1.1 bridge missing required columns: {sorted(missing)}")

    title_basics = locate_unique_source(ROOT, inp["title_basics_candidates"], "title.basics.tsv.gz")
    principals = locate_unique_source(ROOT, inp["title_principals_candidates"], "title.principals.tsv.gz")
    crew = locate_unique_source(ROOT, inp["title_crew_candidates"], "title.crew.tsv.gz")

    source_hashes = {
        "title_basics": {"path": str(title_basics.relative_to(ROOT)), "sha256": sha256_file(title_basics), "bytes": title_basics.stat().st_size},
        "title_principals": {"path": str(principals.relative_to(ROOT)), "sha256": sha256_file(principals), "bytes": principals.stat().st_size},
        "title_crew": {"path": str(crew.relative_to(ROOT)), "sha256": sha256_file(crew), "bytes": crew.stat().st_size},
    }

    targets = {
        role: set(bridge.loc[bridge["role"].eq(role), "person_id"].dropna().astype(str))
        for role in ["actor", "director", "writer"]
    }

    chunk = int(rec["pandas_chunk_size"])
    print("Phase 5M v0.3 — reconstructing prior qualifying movie-credit experience (OUTCOME BLIND)")
    print("Scanning title.basics...")
    movie_years = scan_movie_years(
        title_basics, chunk_size=chunk,
        min_year=int(rec["minimum_year"]), max_year=int(rec["maximum_year"])
    )
    if not movie_years:
        raise RuntimeError("No qualifying movie years recovered.")

    store = {}
    print("Scanning title.principals for actor experience histories...")
    scan_actor_credit_years(
        principals, movie_years, targets["actor"], chunk_size=chunk,
        categories=set(rec["actor_categories"]), store=store
    )

    print("Scanning title.crew for director/writer experience histories...")
    scan_crew_credit_years(
        crew, movie_years, targets["director"], targets["writer"],
        chunk_size=chunk, store=store
    )

    credit_rows = [
        {"role": role, "person_id": pid, "credit_year": year, "n_unique_movie_credits": count}
        for (role, pid, year), count in sorted(store.items())
    ]
    credit_year_counts = pd.DataFrame(credit_rows)
    lookup = build_credit_lookup(credit_year_counts)

    enriched = bridge.copy()
    prior = []
    same = []
    for r in enriched[["role", "person_id", "release_year"]].itertuples(index=False):
        if pd.isna(r.release_year):
            prior.append(None)
            same.append(None)
            continue
        p, s = counts_before_and_same_year(
            lookup, r.role, r.person_id, int(r.release_year)
        )
        prior.append(p)
        same.append(s)

    enriched["prior_qualifying_movie_credits"] = pd.array(prior, dtype="Int64")
    enriched["same_year_qualifying_movie_credits"] = pd.array(same, dtype="Int64")
    enriched["experience_stage"] = enriched["prior_qualifying_movie_credits"].map(experience_stage)
    enriched["experience_clock_recovered"] = enriched["prior_qualifying_movie_credits"].notna()
    assert_outcome_blind_columns(enriched.columns, blind["forbidden_column_fragments"])

    # Audit reconstruction coverage.
    audit_roles = {}
    for role in ["actor", "director", "writer"]:
        g = enriched[enriched["role"] == role]
        audit_roles[role] = {
            "person_film_rows": int(len(g)),
            "rows_with_experience_clock": int(g["experience_clock_recovered"].sum()),
            "experience_clock_coverage_rate": float(g["experience_clock_recovered"].mean()) if len(g) else None,
            "unique_people": int(g["person_id"].nunique()),
            "people_with_experience_clock": int(g.loc[g["experience_clock_recovered"], "person_id"].nunique()),
        }

    # Stage support by role and biological age band.
    support_rows = []
    for role in ["actor", "director", "writer"]:
        rg = enriched[(enriched["role"] == role) & enriched["experience_stage"].notna()]
        for stage in ["novice", "established", "veteran"]:
            sg = rg[rg["experience_stage"] == stage]
            support_rows.append({
                "role": role,
                "experience_stage": stage,
                "person_film_rows": int(len(sg)),
                "unique_creators": int(sg["person_id"].nunique()),
                "unique_films": int(sg["film_key"].nunique()),
                "median_chronological_age": float(pd.to_numeric(sg["age_at_release"], errors="coerce").median()) if len(sg) else None,
                "median_true_career_age": float(pd.to_numeric(sg["true_career_age_years"], errors="coerce").median()) if len(sg) else None,
            })
    experience_support = pd.DataFrame(support_rows)

    # Creator-level support for future novice-vs-established comparisons.
    primary = enriched[
        as_bool(enriched["primary_support_eligible"])
        & enriched["experience_stage"].notna()
    ].copy()

    counts = (
        primary.groupby(["person_id", "role", "experience_stage"])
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

    cross_rows = []
    for role in ["actor", "director", "writer"]:
        rc = counts[counts["role"] == role].copy()
        eligible = rc[(rc["novice"] >= 1) & (rc["established"] >= 1)]
        late_ids = set(
            primary.loc[
                (primary["role"] == role)
                & (pd.to_numeric(primary["debut_age_approx"], errors="coerce") >= 35),
                "person_id"
            ].astype(str)
        )
        late_eligible = eligible[eligible["person_id"].astype(str).isin(late_ids)]
        cross_rows.append({
            "role": role,
            "primary_supported_creators_with_experience": int(rc["person_id"].nunique()),
            "novice_established_eligible_creators": int(len(eligible)),
            "late_starter_novice_established_eligible_creators": int(len(late_eligible)),
            "primary_cross_clock_ready": bool(len(eligible) >= int(support_cfg["minimum_creator_clusters_primary_role"])),
            "late_starter_cross_clock_ready": bool(len(late_eligible) >= int(support_cfg["minimum_creator_clusters_late_starter_role"])),
        })
    cross_support = pd.DataFrame(cross_rows)

    # Strong local support: same creator AND same 5-year biological-age band contains
    # both novice and established observations.
    local = primary[primary["age_band"].notna()].copy()
    local_counts = (
        local.groupby(["person_id", "role", "age_band", "experience_stage"])
        .agg(n_films=("film_key", "nunique"))
        .reset_index()
        .pivot_table(
            index=["person_id", "role", "age_band"],
            columns="experience_stage",
            values="n_films",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for c in ["novice", "established", "veteran"]:
        if c not in local_counts.columns:
            local_counts[c] = 0
    local_counts["novice_established_within_same_age_band"] = (
        (local_counts["novice"] >= 1) & (local_counts["established"] >= 1)
    )

    local_rows = []
    for role in ["actor", "director", "writer"]:
        g = local_counts[local_counts["role"] == role]
        e = g[g["novice_established_within_same_age_band"]]
        local_rows.append({
            "role": role,
            "creator_age_band_cells_total": int(len(g)),
            "creator_age_band_cells_with_novice_and_established": int(len(e)),
            "unique_creators_contributing_local_overlap": int(e["person_id"].nunique()),
            "local_same_age_band_sensitivity_ready": bool(
                len(e) >= int(support_cfg["minimum_creator_age_cells_local_sensitivity"])
            ),
        })
    local_support = pd.DataFrame(local_rows)

    reconstruction_audit = {
        "version": CFG["version"],
        "sources": source_hashes,
        "qualifying_movie_titles": int(len(movie_years)),
        "credit_year_rows": int(len(credit_year_counts)),
        "count_rule": rec["count_rule"],
        "same_year_rule": rec["same_year_rule"],
        "actor_source_limitation": rec["actor_source_limitation"],
        "role_coverage": audit_roles,
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.3",
        "status": "OUTCOME_BLIND_EXPERIENCE_CLOCK_AND_CROSS_CLOCK_DESIGN_FREEZE",
        "purpose": (
            "Construct a professional-experience clock that varies with accumulated movie credits "
            "rather than elapsed calendar years, reducing mechanical dependence on chronological age."
        ),
        "experience_definition": (
            "Number of unique qualifying IMDb movie credits in the same role with title startYear "
            "strictly before the DMC film release year. Same-year credits are counted separately and "
            "never arbitrarily ordered."
        ),
        "experience_stages": {
            "novice": "0-4 prior qualifying movie credits",
            "established": "5-14 prior qualifying movie credits",
            "veteran": "15+ prior qualifying movie credits",
        },
        "frozen_v04_primary_model": (
            "Reception ~ experience-stage indicators + creator FE + release-year FE + 5-year "
            "chronological-age-band FE; focal contrast novice vs established; two-way clustered "
            "standard errors by creator and film."
        ),
        "frozen_v04_joint_model": (
            "Reception ~ experience stage + reconstructed true-career stage + creator FE + release-year FE "
            "+ chronological-age-band FE, testing whether accumulated-credit position carries information "
            "beyond elapsed career years."
        ),
        "frozen_v04_late_starter_sensitivity": (
            "Repeat novice-vs-established contrast among reconstructed debut age >=35 creators if the "
            "outcome-blind support threshold is satisfied."
        ),
        "frozen_v04_local_same_age_band_sensitivity": (
            "Restrict identifying variation to creator x 5-year chronological-age-band cells that contain "
            "both novice and established films; include creator-age-band FE plus release-year FE. "
            "Run only if the outcome-blind support threshold is satisfied."
        ),
        "actor_interpretive_boundary": (
            "Actor experience uses IMDb title.principals and therefore counts principal movie acting credits, "
            "not an exhaustive acting filmography."
        ),
        "outcomes_loaded": False,
        "reception_comparisons_performed": 0,
    }

    compliance = {
        "version": CFG["version"],
        "v011_hash_manifest_verified": True,
        "reception_outcomes_loaded": False,
        "critic_scores_read": False,
        "audience_scores_read": False,
        "reception_comparisons_performed": 0,
        "experience_thresholds_frozen_before_outcome_reopening": True,
        "future_age_band_adjustment_frozen_before_outcome_reopening": True,
        "late_starter_sensitivity_rule_frozen_before_outcome_reopening": True,
        "local_same_age_band_rule_frozen_before_outcome_reopening": True,
        "actor_principal_credit_limitation_explicit": True,
        "roles_primary_ready": cross_support.loc[cross_support["primary_cross_clock_ready"], "role"].tolist(),
        "roles_late_starter_ready": cross_support.loc[cross_support["late_starter_cross_clock_ready"], "role"].tolist(),
        "roles_local_same_age_band_ready": local_support.loc[local_support["local_same_age_band_sensitivity_ready"], "role"].tolist(),
    }

    summary = {
        "version": CFG["version"],
        "experience_clock_coverage": audit_roles,
        "cross_clock_support": {
            r["role"]: {
                "novice_established_eligible_creators": int(r["novice_established_eligible_creators"]),
                "late_starter_eligible_creators": int(r["late_starter_novice_established_eligible_creators"]),
                "primary_ready": bool(r["primary_cross_clock_ready"]),
                "late_starter_ready": bool(r["late_starter_cross_clock_ready"]),
            }
            for _, r in cross_support.iterrows()
        },
        "local_same_age_band_support": {
            r["role"]: {
                "eligible_creator_age_band_cells": int(r["creator_age_band_cells_with_novice_and_established"]),
                "unique_creators": int(r["unique_creators_contributing_local_overlap"]),
                "ready": bool(r["local_same_age_band_sensitivity_ready"]),
            }
            for _, r in local_support.iterrows()
        },
        "outcomes_loaded": False,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["experience_bridge"], enriched)
    write_csv_gz(paths["person_role_credit_years"], credit_year_counts)
    write_csv(paths["experience_support"], experience_support)
    write_csv(paths["cross_clock_support"], cross_support)
    write_csv(paths["local_age_band_support"], local_support)
    write_json(paths["reconstruction_audit"], reconstruction_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v0.3 outcome-blind prior-credit experience clock freeze complete.\n"
        f"Qualifying IMDb movie titles: {len(movie_years):,}\n"
        f"Person-role-year credit rows: {len(credit_year_counts):,}\n"
        "Reception outcomes loaded: NO\n"
        "Reception comparisons performed: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["experience_bridge"], paths["person_role_credit_years"],
        paths["experience_support"], paths["cross_clock_support"],
        paths["local_age_band_support"], paths["reconstruction_audit"],
        paths["protocol"], paths["compliance"], paths["summary"],
        paths["reports_complete"],
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in hash_targets
        },
    })

    print("")
    print("PASS — Phase 5M v0.3 outcome-blind prior-credit experience clock freeze complete.")
    print("Reception outcomes loaded: NO")
    print("Reception comparisons performed: 0")
    print("")
    for role in ["actor", "director", "writer"]:
        a = audit_roles[role]
        print(
            f"{role.title()} experience-clock coverage: "
            f"{a['rows_with_experience_clock']:,}/{a['person_film_rows']:,} "
            f"({100*a['experience_clock_coverage_rate']:.1f}%)"
        )
    print("")
    for _, r in cross_support.iterrows():
        print(
            f"{r['role'].title()} novice+established support: "
            f"{int(r['novice_established_eligible_creators']):,} creators; "
            f"late starters={int(r['late_starter_novice_established_eligible_creators']):,}; "
            f"primary ready={bool(r['primary_cross_clock_ready'])}; "
            f"late-starter ready={bool(r['late_starter_cross_clock_ready'])}"
        )
    print("")
    for _, r in local_support.iterrows():
        print(
            f"{r['role'].title()} same-creator/same-age-band local overlap: "
            f"{int(r['creator_age_band_cells_with_novice_and_established']):,} cells from "
            f"{int(r['unique_creators_contributing_local_overlap']):,} creators; "
            f"ready={bool(r['local_same_age_band_sensitivity_ready'])}"
        )
    print("")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
