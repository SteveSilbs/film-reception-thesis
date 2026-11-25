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

from dmc_thesis.phase5l import (
    PERSON_ID_CANDIDATES,
    ROLE_CANDIDATES,
    TITLE_CANDIDATES,
    YEAR_CANDIDATES,
    age_band_label,
    assert_outcome_blind_columns,
    choose_join_keys,
    creator_support_table,
    normalize_role_classes,
    resolve_column,
    sha256_file,
)

CFG_PATH = ROOT / "config" / "phase5l_creator_age_v01.yaml"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def locate_name_basics(cfg: dict) -> Path:
    candidates = [ROOT / p for p in cfg["inputs"].get("name_basics_candidates", [])]
    for p in candidates:
        if p.exists():
            return p

    found = sorted(
        p for p in (ROOT / "data").rglob("*")
        if p.is_file() and "name.basics" in p.name.casefold() and (".tsv" in p.name.casefold())
    )
    if not found:
        raise FileNotFoundError(
            "IMDb name.basics was not found. Expected one of the configured paths or a file "
            "under data/** whose filename contains 'name.basics' and '.tsv'."
        )
    gz = [p for p in found if p.suffix == ".gz" or p.name.endswith(".tsv.gz")]
    return gz[0] if gz else found[0]


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    out = cfg["outputs"]
    forbidden_cols = cfg["outcome_blind"]["forbidden_column_fragments"]
    forbidden_inputs = cfg["outcome_blind"]["forbidden_input_fragments"]

    # Fail closed if this v0.1 config itself ever points at outcome/reception inputs.
    input_strings = [str(v) for v in cfg.get("inputs", {}).values() if isinstance(v, str)]
    bad_inputs = [
        s for s in input_strings
        if any(f.casefold() in s.casefold() for f in forbidden_inputs)
    ]
    if bad_inputs:
        raise AssertionError(f"Outcome-blind violation in configured inputs: {bad_inputs}")

    person_path = ROOT / cfg["inputs"]["person_links"]
    meta_path = ROOT / cfg["inputs"]["metadata_backbone"]
    name_path = locate_name_basics(cfg)

    if not person_path.exists():
        raise FileNotFoundError(person_path)
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)

    person = pd.read_csv(person_path, low_memory=False)
    meta = pd.read_csv(meta_path, low_memory=False)
    names = pd.read_csv(
        name_path,
        sep="\t",
        dtype=str,
        na_values=["\\N"],
        keep_default_na=True,
        low_memory=False,
        usecols=lambda c: c in {"nconst", "primaryName", "birthYear"},
    )

    # We may inspect input schemas, but the constructed bridge itself is a strict whitelist.
    assert_outcome_blind_columns([], forbidden_cols)

    person_id_col = resolve_column(person.columns, PERSON_ID_CANDIDATES, label="IMDb person ID")
    role_col = resolve_column(person.columns, ROLE_CANDIDATES, label="role/category")
    person_film_col, meta_film_col, join_audit = choose_join_keys(person, meta)
    year_col = resolve_column(meta.columns, YEAR_CANDIDATES, label="release year")
    title_col = resolve_column(meta.columns, TITLE_CANDIDATES, label="film title", required=False)

    raw_role_counts = (
        person[role_col].fillna("<NA>").astype(str).value_counts(dropna=False).head(100).to_dict()
    )

    role_cfg = cfg["roles"]
    work = person[[person_id_col, person_film_col, role_col]].copy()
    work.columns = ["person_id", "person_film_key", "raw_role"]
    work["role"] = work["raw_role"].map(
        lambda x: normalize_role_classes(
            x,
            actor_tokens=role_cfg["actor_tokens"],
            director_tokens=role_cfg["director_tokens"],
            writer_tokens=role_cfg["writer_tokens"],
        )
    )
    recognized_rows = int(work["role"].map(bool).sum())
    unmapped_rows = int((~work["role"].map(bool)).sum())
    work = work.explode("role").dropna(subset=["role"]).copy()

    meta_cols = [meta_film_col, year_col] + ([title_col] if title_col else [])
    m = meta[meta_cols].copy()
    rename = {meta_film_col: "metadata_film_key", year_col: "release_year"}
    if title_col:
        rename[title_col] = "film_title"
    m = m.rename(columns=rename)
    m["metadata_film_key"] = m["metadata_film_key"].fillna("").astype(str).str.strip()
    m["release_year"] = pd.to_numeric(m["release_year"], errors="coerce")

    # Collapse harmless duplicate metadata rows; reject contradictory release years.
    contradictory = (
        m.dropna(subset=["release_year"])
        .groupby("metadata_film_key")["release_year"]
        .nunique()
    )
    contradictory = contradictory[contradictory > 1]
    if len(contradictory):
        raise RuntimeError(
            f"Metadata film key has contradictory release years for {len(contradictory)} keys; "
            f"examples={contradictory.head(10).index.tolist()}"
        )
    m = m.sort_values(["metadata_film_key", "release_year"], kind="stable").drop_duplicates("metadata_film_key")

    work["person_film_key"] = work["person_film_key"].fillna("").astype(str).str.strip()
    work["person_id"] = work["person_id"].fillna("").astype(str).str.strip()
    bridge = work.merge(m, left_on="person_film_key", right_on="metadata_film_key", how="left", validate="many_to_one")
    bridge = bridge.rename(columns={"person_film_key": "film_key"}).drop(columns=["metadata_film_key"])

    names = names.rename(columns={"nconst": "person_id", "primaryName": "person_name", "birthYear": "birth_year"})
    names["person_id"] = names["person_id"].fillna("").astype(str).str.strip()
    names["birth_year"] = pd.to_numeric(names["birth_year"], errors="coerce")
    names = names.drop_duplicates("person_id")
    bridge = bridge.merge(names, on="person_id", how="left", validate="many_to_one")

    bridge["release_year"] = pd.to_numeric(bridge["release_year"], errors="coerce")
    bridge["birth_year"] = pd.to_numeric(bridge["birth_year"], errors="coerce")
    bridge["age_at_release"] = bridge["release_year"] - bridge["birth_year"]

    amin = int(cfg["age"]["min_valid_age"])
    amax = int(cfg["age"]["max_valid_age"])
    invalid_age = bridge["age_at_release"].notna() & ~bridge["age_at_release"].between(amin, amax)
    bridge.loc[invalid_age, "age_at_release"] = pd.NA
    bridge["age_band"] = bridge["age_at_release"].map(age_band_label)

    # Career age is role-specific and does not require birth year.
    first_year = bridge.groupby(["person_id", "role"])["release_year"].transform("min")
    bridge["career_age_years"] = bridge["release_year"] - first_year

    # Deduplicate at the intended observational unit.
    bridge = (
        bridge.sort_values(["role", "person_id", "release_year", "film_key"], kind="stable")
        .drop_duplicates(["person_id", "film_key", "role"])
        .reset_index(drop=True)
    )

    allowed = [
        "person_id", "person_name", "birth_year", "role", "film_key",
        "film_title", "release_year", "age_at_release", "age_band", "career_age_years",
    ]
    allowed = [c for c in allowed if c in bridge.columns]
    bridge = bridge[allowed].copy()
    assert_outcome_blind_columns(bridge.columns, forbidden_cols)

    support_cfg = cfg["support"]
    support = creator_support_table(
        bridge,
        primary_min_films=int(support_cfg["primary_min_films"]),
        primary_min_span_years=int(support_cfg["primary_min_span_years"]),
        primary_min_age_bands=int(support_cfg["primary_min_age_bands"]),
        stayer_min_films=int(support_cfg["stayer_min_films"]),
        stayer_min_span_years=int(support_cfg["stayer_min_span_years"]),
        stayer_min_age_bands=int(support_cfg["stayer_min_age_bands"]),
    )

    role_rows = []
    for role in ("actor", "director", "writer"):
        g = bridge[bridge["role"] == role]
        s = support[support["role"] == role]
        valid_age = g[g["age_at_release"].notna()]
        role_rows.append({
            "role": role,
            "person_film_rows": int(len(g)),
            "unique_creators": int(g["person_id"].nunique()),
            "creators_with_birth_year": int(g.loc[g["birth_year"].notna(), "person_id"].nunique()),
            "person_film_rows_with_valid_age": int(len(valid_age)),
            "age_coverage_rate": float(len(valid_age) / len(g)) if len(g) else None,
            "median_observed_age": float(valid_age["age_at_release"].median()) if len(valid_age) else None,
            "median_creator_film_count": float(s["n_films"].median()) if len(s) else None,
            "median_creator_career_span_years": float(s["career_span_years"].median()) if len(s) else None,
            "primary_support_creators": int(s["primary_support_eligible"].sum()) if len(s) else 0,
            "stayer_support_creators": int(s["stayer_support_eligible"].sum()) if len(s) else 0,
        })
    role_summary = pd.DataFrame(role_rows)

    age_band_order = ["<25","25-29","30-34","35-39","40-44","45-49","50-54","55-59","60-64","65-69","70+"]
    age_rows = []
    supported_ids = {
        role: set(support.loc[(support["role"] == role) & support["primary_support_eligible"], "person_id"])
        for role in ("actor", "director", "writer")
    }
    for role in ("actor", "director", "writer"):
        rg = bridge[bridge["role"] == role]
        for band in age_band_order:
            bg = rg[rg["age_band"] == band]
            age_rows.append({
                "role": role,
                "age_band": band,
                "person_film_rows": int(len(bg)),
                "unique_creators": int(bg["person_id"].nunique()),
                "primary_supported_creators": int(bg.loc[bg["person_id"].isin(supported_ids[role]), "person_id"].nunique()),
            })
    age_support = pd.DataFrame(age_rows)

    # Birth-year coverage by role and release decade, outcome-blind.
    bc = bridge.copy()
    bc["release_decade"] = (bc["release_year"] // 10 * 10).astype("Int64")
    coverage_rows = []
    for (role, decade), g in bc.groupby(["role", "release_decade"], dropna=False, sort=True):
        coverage_rows.append({
            "role": role,
            "release_decade": None if pd.isna(decade) else int(decade),
            "person_film_rows": int(len(g)),
            "rows_with_birth_year": int(g["birth_year"].notna().sum()),
            "birth_year_coverage_rate": float(g["birth_year"].notna().mean()) if len(g) else None,
            "unique_creators": int(g["person_id"].nunique()),
            "creators_with_birth_year": int(g.loc[g["birth_year"].notna(), "person_id"].nunique()),
        })
    birth_coverage = pd.DataFrame(coverage_rows)

    schema_audit = {
        "version": cfg["version"],
        "person_links_path": str(person_path.relative_to(ROOT)),
        "metadata_backbone_path": str(meta_path.relative_to(ROOT)),
        "name_basics_path": str(name_path.relative_to(ROOT)),
        "person_links_columns": list(person.columns),
        "metadata_backbone_columns": list(meta.columns),
        "resolved_person_id_column": person_id_col,
        "resolved_role_column": role_col,
        "resolved_release_year_column": year_col,
        "resolved_title_column": title_col,
        "join_audit": join_audit,
        "recognized_person_link_rows": recognized_rows,
        "unmapped_person_link_rows": unmapped_rows,
        "top_raw_role_values": raw_role_counts,
    }

    protocol = {
        "version": cfg["version"],
        "phase": "Phase 5L v0.1",
        "status": "DESIGN_FREEZE_OUTCOME_BLIND",
        "primary_question": "Within creators, how much role-specific age support exists for later estimation of reception trajectories?",
        "roles": ["actor", "director", "writer"],
        "age_definition": "release_year_minus_IMDb_birth_year; approximate to plus_or_minus_1_year when only birth year is known",
        "career_age_definition": "release_year_minus_first_observed_release_year_within_person_role",
        "primary_age_bands": age_band_order,
        "primary_support_rule": {
            "minimum_role_specific_films": int(support_cfg["primary_min_films"]),
            "minimum_observed_career_span_years": int(support_cfg["primary_min_span_years"]),
            "minimum_distinct_age_bands": int(support_cfg["primary_min_age_bands"]),
        },
        "stayer_sensitivity_rule": {
            "minimum_role_specific_films": int(support_cfg["stayer_min_films"]),
            "minimum_observed_career_span_years": int(support_cfg["stayer_min_span_years"]),
            "minimum_distinct_age_bands": int(support_cfg["stayer_min_age_bands"]),
        },
        "future_primary_estimand": "within_person_age_stage_association_with_film_reception_by_role",
        "future_model_guardrail": "Do not estimate a naive linear age coefficient with both person and release-year fixed effects because age=year-birth_year creates exact age-period-cohort collinearity.",
        "outcomes_loaded_in_v01": False,
        "next_stage": "review_age_and_birth_year_support_before_freezing_v02_reception_analysis",
    }

    compliance = {
        "version": cfg["version"],
        "outcome_blind": True,
        "phase1c_outcomes_loaded": False,
        "critic_scores_read": False,
        "audience_scores_read": False,
        "score_gaps_read": False,
        "reception_comparisons_performed": 0,
        "bridge_forbidden_outcome_columns_present": False,
        "roles_limited_to_actor_director_writer": sorted(bridge["role"].dropna().unique().tolist()) == ["actor", "director", "writer"],
        "age_support_thresholds_frozen_before_outcome_analysis": True,
        "ready_for_v02_support_review": bool(len(bridge) > 0 and len(role_summary) == 3),
    }

    summary = {
        "version": cfg["version"],
        "person_film_role_rows": int(len(bridge)),
        "unique_people": int(bridge["person_id"].nunique()),
        "valid_age_rows": int(bridge["age_at_release"].notna().sum()),
        "roles": {
            row["role"]: {
                "person_film_rows": int(row["person_film_rows"]),
                "unique_creators": int(row["unique_creators"]),
                "creators_with_birth_year": int(row["creators_with_birth_year"]),
                "age_coverage_rate": row["age_coverage_rate"],
                "primary_support_creators": int(row["primary_support_creators"]),
                "stayer_support_creators": int(row["stayer_support_creators"]),
            }
            for row in role_rows
        },
        "outcomes_loaded": False,
        "ready_for_v02_support_review": compliance["ready_for_v02_support_review"],
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir"}}
    write_csv_gz(paths["bridge"], bridge)
    write_csv_gz(paths["creator_support"], support)
    write_csv(paths["role_summary"], role_summary)
    write_csv(paths["age_band_support"], age_support)
    write_csv(paths["birth_year_coverage"], birth_coverage)
    write_json(paths["schema_audit"], schema_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete_text = (
        "PASS — Phase 5L v0.1 outcome-blind creator-age design/support freeze complete.\n"
        f"Person-film-role rows: {len(bridge):,}\n"
        f"Unique people: {bridge['person_id'].nunique():,}\n"
        f"Rows with valid age: {bridge['age_at_release'].notna().sum():,}\n"
        "Reception outcomes loaded: NO\n"
        "Reception comparisons performed: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete_text, encoding="utf-8")

    hash_targets = [
        paths["bridge"], paths["creator_support"], paths["role_summary"], paths["age_band_support"],
        paths["birth_year_coverage"], paths["schema_audit"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"],
    ]
    hashes = {
        "version": cfg["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in hash_targets
        },
    }
    write_json(paths["hashes"], hashes)

    print("PASS — Phase 5L v0.1 outcome-blind creator-age design/support freeze complete.")
    print(f"Person-film-role rows: {len(bridge):,}")
    print(f"Unique people: {bridge['person_id'].nunique():,}")
    print(f"Rows with valid age: {bridge['age_at_release'].notna().sum():,}")
    for row in role_rows:
        cov = row["age_coverage_rate"]
        cov_text = "NA" if cov is None else f"{100*cov:.1f}%"
        print(
            f"{row['role'].title()}: {row['unique_creators']:,} creators; "
            f"{row['person_film_rows']:,} person-films; age coverage {cov_text}; "
            f"primary support {row['primary_support_creators']:,}; "
            f"stayer support {row['stayer_support_creators']:,}"
        )
    print("Reception outcomes loaded: NO")
    print("Reception comparisons performed: 0")
    print(f"Schema audit: {paths['schema_audit'].relative_to(ROOT)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
