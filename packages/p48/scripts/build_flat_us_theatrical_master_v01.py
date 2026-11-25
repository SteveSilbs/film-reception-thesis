from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Install this file as: scripts/build_flat_us_theatrical_master_v01.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import (
    sha256_file,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_parquet_deterministic,
)

PROCESSED = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "master_dataset"

STUDY_START = pd.Timestamp("1970-01-01")
STUDY_END = pd.Timestamp("2023-04-12")
EXPECTED_ROWS = 13_180

INPUTS = {
    "phase0": PROCESSED / "phase0_rt_candidate_cohort.parquet",
    "metadata": PROCESSED / "phase1a_metadata_backbone_v01.parquet",
    "person_links": PROCESSED / "phase1a_imdb_person_links_v01.parquet",
    "features": PROCESSED / "phase1b_feature_candidates_v01.parquet",
    "outcomes": PROCESSED / "phase1c_outcomes_v01.parquet",
    "splits": PROCESSED / "phase1c_temporal_split_assignments_v01.parquet",
    "companies": PROCESSED / "phase5er_production_company_links_v01.parquet",
}

CSV_OUT = PROCESSED / "dmc_us_theatrical_master_1970_2023-04-12_v01.csv.gz"
PARQUET_OUT = PROCESSED / "dmc_us_theatrical_master_1970_2023-04-12_v01.parquet"
SUMMARY_OUT = REPORT_DIR / "dmc_us_theatrical_master_1970_2023-04-12_v01_summary.json"


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def _require_unique_film_id(df: pd.DataFrame, label: str) -> None:
    if "film_id" not in df.columns:
        raise ValueError(f"{label} is missing film_id")
    if df["film_id"].isna().any():
        raise ValueError(f"{label} contains null film_id values")
    if df["film_id"].duplicated().any():
        raise ValueError(f"{label} is not one row per film_id")


def _merge_new_columns(master: pd.DataFrame, other: pd.DataFrame, label: str) -> pd.DataFrame:
    """Left-join all uniquely named columns from another one-row-per-film table."""
    _require_unique_film_id(other, label)
    master = master.copy()
    other = other.copy()
    master["film_id"] = master["film_id"].astype(str)
    other["film_id"] = other["film_id"].astype(str)
    new_cols = [c for c in other.columns if c != "film_id" and c not in master.columns]
    if not new_cols:
        return master
    subset = other[["film_id", *new_cols]].copy()
    out = master.merge(subset, on="film_id", how="left", validate="one_to_one", indicator=True)
    missing = out["_merge"].ne("both")
    if missing.any():
        examples = out.loc[missing, "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"{label} is missing master film_ids, e.g. {examples}")
    return out.drop(columns="_merge")


def _json_ready(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _records_json(group: pd.DataFrame, *, drop: tuple[str, ...] = ("film_id",)) -> str:
    cols = [c for c in group.columns if c not in drop]
    records = []
    for row in group[cols].to_dict("records"):
        records.append({k: _json_ready(v) for k, v in row.items()})
    # Compact JSON, no embedded newlines: still one physical CSV line per film.
    return json.dumps(records, ensure_ascii=False, separators=(",", ":"), default=str)


def _pipe_unique(values) -> str:
    seen = set()
    result = []
    for value in values:
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return "|".join(result)


def aggregate_person_links(person_links: pd.DataFrame) -> pd.DataFrame:
    required = {"film_id", "person_id", "credit_role"}
    missing = required - set(person_links.columns)
    if missing:
        raise ValueError(f"Person-link table missing columns: {sorted(missing)}")

    p = person_links.copy()
    # Same canonicalization rule already used by Phase 1B / Phase 5E-R.
    p = p.drop_duplicates(["film_id", "person_id", "credit_role"], keep="first")
    sort_cols = [c for c in ["film_id", "credit_role", "credit_order", "person_id"] if c in p.columns]
    p = p.sort_values(sort_cols, kind="stable", na_position="last")

    rows = []
    for film_id, group in p.groupby("film_id", sort=True, dropna=False):
        rows.append(
            {
                "film_id": str(film_id),
                "imdb_person_link_count": int(len(group)),
                "imdb_person_links_json": _records_json(group),
            }
        )
    return pd.DataFrame(rows)


def aggregate_production_companies(companies: pd.DataFrame) -> pd.DataFrame:
    required = {"film_id", "tmdb_company_id", "production_company_name"}
    missing = required - set(companies.columns)
    if missing:
        raise ValueError(f"Production-company table missing columns: {sorted(missing)}")

    c = companies.copy()
    c = c.drop_duplicates(["film_id", "tmdb_company_id"], keep="first")
    sort_cols = [cname for cname in ["film_id", "production_company_name", "tmdb_company_id"] if cname in c.columns]
    c = c.sort_values(sort_cols, kind="stable", na_position="last")

    rows = []
    for film_id, group in c.groupby("film_id", sort=True, dropna=False):
        rows.append(
            {
                "film_id": str(film_id),
                "production_company_count": int(group["tmdb_company_id"].nunique(dropna=True)),
                "production_company_ids": _pipe_unique(group["tmdb_company_id"]),
                "production_company_names": _pipe_unique(group["production_company_name"]),
                "production_company_origin_countries": _pipe_unique(group["origin_country"]) if "origin_country" in group.columns else "",
                "production_company_links_json": _records_json(group),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    for label, path in INPUTS.items():
        _require_file(path, label)

    # Phase 1A is the canonical one-row-per-film U.S.-theatrical handoff.
    metadata = pd.read_parquet(INPUTS["metadata"])
    _require_unique_film_id(metadata, "Phase 1A metadata backbone")
    if len(metadata) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} Phase 1A films, observed {len(metadata):,}")

    release = pd.to_datetime(metadata["release_date_us_rt"], errors="coerce")
    if release.isna().any():
        raise ValueError("Phase 1A metadata contains missing canonical RT theatrical dates")
    if not release.between(STUDY_START, STUDY_END, inclusive="both").all():
        bad = metadata.loc[~release.between(STUDY_START, STUDY_END, inclusive="both"), ["film_id", "release_date_us_rt"]].head(10)
        raise ValueError(f"Rows fall outside the frozen study window:\n{bad}")

    master = metadata.copy()

    # Add all uniquely named canonical Phase 0 columns, including RT outcomes,
    # snapshot/support diagnostics, and retained source fields.
    phase0 = pd.read_parquet(INPUTS["phase0"])
    _require_unique_film_id(phase0, "Phase 0 candidate cohort")
    phase0 = phase0.loc[phase0["film_id"].astype(str).isin(master["film_id"].astype(str))].copy()
    master = _merge_new_columns(master, phase0, "Phase 0 candidate cohort")

    # Add every uniquely named Phase 1B engineered predictor candidate.
    features = pd.read_parquet(INPUTS["features"])
    master = _merge_new_columns(master, features, "Phase 1B feature candidates")

    # Add canonical target labels and sensitivity outcomes.
    outcomes = pd.read_parquet(INPUTS["outcomes"])
    master = _merge_new_columns(master, outcomes, "Phase 1C outcomes")

    # Add temporal split / research-design labels.
    splits = pd.read_parquet(INPUTS["splits"])
    master = _merge_new_columns(master, splits, "Phase 1C temporal split assignments")

    # Preserve full detailed IMDb person-link records in a compact JSON cell per film.
    person_links = pd.read_parquet(INPUTS["person_links"])
    person_agg = aggregate_person_links(person_links)
    master = master.merge(person_agg, on="film_id", how="left", validate="one_to_one")
    master["imdb_person_link_count"] = pd.to_numeric(master["imdb_person_link_count"], errors="coerce").fillna(0).astype("Int64")
    master["imdb_person_links_json"] = master["imdb_person_links_json"].fillna("[]")

    # Add post-freeze genuine TMDb production-company data as list fields + JSON.
    companies = pd.read_parquet(INPUTS["companies"])
    company_agg = aggregate_production_companies(companies)
    master = master.merge(company_agg, on="film_id", how="left", validate="one_to_one")
    master["production_company_count"] = pd.to_numeric(master["production_company_count"], errors="coerce").fillna(0).astype("Int64")
    for col in [
        "production_company_ids",
        "production_company_names",
        "production_company_origin_countries",
    ]:
        master[col] = master[col].fillna("")
    master["production_company_links_json"] = master["production_company_links_json"].fillna("[]")

    # Final invariants: exactly one line/row per scoped film and the frozen study window.
    _require_unique_film_id(master, "Flattened master dataset")
    if len(master) != EXPECTED_ROWS:
        raise AssertionError(f"Flattening changed row count: expected {EXPECTED_ROWS:,}, observed {len(master):,}")

    final_release = pd.to_datetime(master["release_date_us_rt"], errors="coerce")
    if final_release.min() < STUDY_START or final_release.max() > STUDY_END:
        raise AssertionError("Final master dataset exceeds frozen study-window dates")

    # Put the most useful identity/reception columns first; preserve every other column after them.
    preferred_front = [
        "film_id",
        "title",
        "imdb_id",
        "tmdb_movie_id",
        "release_date_us_rt",
        "release_year",
        "critic_score",
        "audience_score",
        "score_gap",
        "gap_direction_class",
        "is_polarized",
        "tmdb_us_theatrical_pattern",
        "genres_rt",
        "mpa_rating",
        "runtime_minutes_primary",
        "original_language",
        "distributor",
        "imdb_director_names",
        "imdb_writer_names",
        "imdb_principal_cast_names",
        "production_company_names",
    ]
    front = [c for c in preferred_front if c in master.columns]
    rest = [c for c in master.columns if c not in front]
    master = master[front + rest].sort_values(["release_date_us_rt", "film_id"], kind="stable").reset_index(drop=True)

    write_gzip_csv_deterministic(master, CSV_OUT)
    write_parquet_deterministic(master, PARQUET_OUT)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_definition": "one-row-per-film flattened export of the frozen 13,180-film U.S.-theatrical corpus",
        "important_scope_note": "U.S.-theatrical marketplace participation; not U.S. production nationality",
        "study_start": STUDY_START.date().isoformat(),
        "study_end": STUDY_END.date().isoformat(),
        "rows": int(len(master)),
        "columns": int(len(master.columns)),
        "unique_film_ids": int(master["film_id"].nunique()),
        "minimum_release_date": pd.to_datetime(master["release_date_us_rt"]).min().date().isoformat(),
        "maximum_release_date": pd.to_datetime(master["release_date_us_rt"]).max().date().isoformat(),
        "films_with_production_company": int(master["production_company_count"].gt(0).sum()),
        "csv_gz": CSV_OUT.relative_to(ROOT).as_posix(),
        "csv_gz_sha256": sha256_file(CSV_OUT),
        "parquet": PARQUET_OUT.relative_to(ROOT).as_posix(),
        "parquet_sha256": sha256_file(PARQUET_OUT),
        "inputs": {k: {"path": v.relative_to(ROOT).as_posix(), "sha256": sha256_file(v)} for k, v in INPUTS.items()},
    }
    write_json_deterministic(summary, SUMMARY_OUT)

    print("PASS — flattened U.S.-theatrical master dataset complete.")
    print(f"Rows: {len(master):,}")
    print(f"Columns: {len(master.columns):,}")
    print(f"Study window: {STUDY_START.date()} through {STUDY_END.date()}")
    print(f"Films with production-company coverage: {int(master['production_company_count'].gt(0).sum()):,}")
    print(f"CSV.GZ: {CSV_OUT.relative_to(ROOT)}")
    print(f"Parquet: {PARQUET_OUT.relative_to(ROOT)}")
    print(f"Summary: {SUMMARY_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
