from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

INPUT_CANDIDATES = [
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet",
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v02_mpa_enriched.parquet",
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet",
]

EVIDENCE_PATH = (
    ROOT
    / "reports/phase0b/phase0b_tmdb_us_release_evidence_v07.csv"
)

RAW_ROOT = ROOT / "data/raw"

OUTPUT_PATH = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v04_release_timing.parquet"
)

REPORT_DIR = ROOT / "reports/release_timing"


# =============================================================================
# BASIC HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def choose_input() -> Path:
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path

    raise FileNotFoundError(
        "No canonical master parquet found.\nChecked:\n"
        + "\n".join(f"  {p}" for p in INPUT_CANDIDATES)
    )


def normalize_imdb_id(value):
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()

    if (
        text.startswith("tt")
        and text[2:].isdigit()
    ):
        return text

    return None


def parse_date(value):
    if value is None:
        return None

    try:
        value = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )
    except Exception:
        return None

    if pd.isna(value):
        return None

    return value.tz_convert(None).normalize()


def unwrap_known_wrappers(obj):
    """
    Some DMC cache files wrap API responses like:

        {"response": {...}}

    or:

        {"payload": {...}}

    Strip these when present.
    """

    if not isinstance(obj, dict):
        return obj

    for key in [
        "response",
        "payload",
        "data",
    ]:
        value = obj.get(key)

        if isinstance(value, dict):
            # Only unwrap when it looks like an API response,
            # not arbitrary metadata.
            if (
                "results" in value
                or "movie_results" in value
                or "release_dates" in value
            ):
                return value

    return obj


# =============================================================================
# TMDB RAW RELEASE-DATE EXTRACTION
# =============================================================================

def extract_tmdb_release_response(obj):
    """
    Recursively locate TMDB /movie/{id}/release_dates responses.

    Expected native TMDB structure:

        {
            "id": 123,
            "results": [
                {
                    "iso_3166_1": "US",
                    "release_dates": [
                        {
                            "type": 2 or 3,
                            "release_date": "..."
                        }
                    ]
                }
            ]
        }

    Returns:
        list of
        (tmdb_movie_id, release_type, normalized_date)
    """

    found = []

    if isinstance(obj, list):

        for value in obj:
            found.extend(
                extract_tmdb_release_response(value)
            )

        return found

    if not isinstance(obj, dict):
        return found

    candidate = unwrap_known_wrappers(obj)

    if candidate is not obj:
        found.extend(
            extract_tmdb_release_response(candidate)
        )

    # -------------------------------------------------------------
    # Native TMDB release_dates response.
    # -------------------------------------------------------------

    if (
        "id" in obj
        and isinstance(obj.get("results"), list)
    ):

        try:
            tmdb_id = int(obj["id"])
        except Exception:
            tmdb_id = None

        if tmdb_id is not None:

            for country_block in obj["results"]:

                if not isinstance(country_block, dict):
                    continue

                if (
                    country_block.get("iso_3166_1")
                    != "US"
                ):
                    continue

                release_dates = (
                    country_block.get(
                        "release_dates",
                        []
                    )
                )

                if not isinstance(
                    release_dates,
                    list,
                ):
                    continue

                for record in release_dates:

                    if not isinstance(
                        record,
                        dict,
                    ):
                        continue

                    try:
                        release_type = int(
                            record.get("type")
                        )
                    except Exception:
                        continue

                    if release_type not in {
                        2,
                        3,
                    }:
                        continue

                    release_date = parse_date(
                        record.get(
                            "release_date"
                        )
                    )

                    if release_date is None:
                        continue

                    found.append(
                        (
                            tmdb_id,
                            release_type,
                            release_date,
                        )
                    )

    # -------------------------------------------------------------
    # DMC-style derived records that may also have been cached.
    # -------------------------------------------------------------

    tmdb_id = None

    for key in [
        "tmdb_movie_id",
        "tmdb_id",
    ]:
        if obj.get(key) is not None:
            try:
                tmdb_id = int(
                    obj[key]
                )
                break
            except Exception:
                pass

    if tmdb_id is not None:

        for key in [
            "release_records",
            "us_release_records",
            "tmdb_release_records",
        ]:

            records = obj.get(key)

            if not isinstance(
                records,
                list,
            ):
                continue

            for record in records:

                if not isinstance(
                    record,
                    dict,
                ):
                    continue

                try:
                    release_type = int(
                        record.get(
                            "release_type",
                            record.get("type"),
                        )
                    )
                except Exception:
                    continue

                if release_type not in {
                    2,
                    3,
                }:
                    continue

                release_date = parse_date(
                    record.get(
                        "release_date"
                    )
                )

                if release_date is None:
                    continue

                found.append(
                    (
                        tmdb_id,
                        release_type,
                        release_date,
                    )
                )

    # -------------------------------------------------------------
    # Recursively inspect nested structures.
    # -------------------------------------------------------------

    for value in obj.values():

        if isinstance(
            value,
            (dict, list),
        ):
            found.extend(
                extract_tmdb_release_response(
                    value
                )
            )

    return found


def scan_all_raw_json():
    """
    Scan every JSON file below data/raw.

    We do NOT depend on any particular historical cache folder name.
    Only objects matching TMDB release-date-response structure matter.
    """

    if not RAW_ROOT.exists():
        raise FileNotFoundError(
            f"Raw-data directory missing: {RAW_ROOT}"
        )

    json_files = list(
        RAW_ROOT.rglob("*.json")
    )

    print(
        f"JSON files found below data/raw: "
        f"{len(json_files):,}"
    )

    records_by_tmdb = {}

    files_with_release_records = 0
    total_release_records = 0

    for idx, path in enumerate(
        json_files,
        start=1,
    ):

        if (
            idx == 1
            or idx % 1000 == 0
            or idx == len(json_files)
        ):
            print(
                f"Scanning JSON "
                f"{idx:,}/{len(json_files):,}"
            )

        try:
            obj = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            continue

        extracted = (
            extract_tmdb_release_response(
                obj
            )
        )

        if not extracted:
            continue

        files_with_release_records += 1

        for (
            tmdb_id,
            release_type,
            release_date,
        ) in extracted:

            records_by_tmdb.setdefault(
                tmdb_id,
                set(),
            ).add(
                (
                    release_type,
                    release_date,
                )
            )

            total_release_records += 1

    records_by_tmdb = {
        tmdb_id: sorted(
            values,
            key=lambda x: (
                x[0],
                x[1],
            ),
        )
        for tmdb_id, values
        in records_by_tmdb.items()
    }

    print()
    print(
        "JSON files containing TMDB "
        f"release records: "
        f"{files_with_release_records:,}"
    )

    print(
        "Unique TMDB movies with "
        f"release records: "
        f"{len(records_by_tmdb):,}"
    )

    print(
        "Raw qualifying type-2/type-3 "
        f"records recovered: "
        f"{total_release_records:,}"
    )

    return records_by_tmdb


# =============================================================================
# MAIN
# =============================================================================

def main():

    input_path = choose_input()

    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(
            f"Phase 0B evidence missing:\n"
            f"  {EVIDENCE_PATH}"
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "DMC RELEASE TIMING ENRICHMENT v0.3"
    )
    print("=" * 78)

    print(
        f"Input master : {input_path}"
    )

    print(
        f"IMDb/TMDB map: {EVIDENCE_PATH}"
    )

    print(
        f"Raw cache root: {RAW_ROOT}"
    )

    print(
        f"Output       : {OUTPUT_PATH}"
    )

    print()

    # -----------------------------------------------------------------
    # LOAD MASTER
    # -----------------------------------------------------------------

    master = pd.read_parquet(
        input_path
    ).copy()

    original_rows = len(master)

    if "imdb_id" not in master.columns:
        raise KeyError(
            "Master does not contain imdb_id."
        )

    master["imdb_id"] = (
        master["imdb_id"]
        .map(normalize_imdb_id)
    )

    if master["imdb_id"].isna().any():
        raise RuntimeError(
            f"{int(master['imdb_id'].isna().sum()):,} "
            "master rows have invalid IMDb IDs."
        )

    if master[
        "imdb_id"
    ].duplicated().any():
        raise RuntimeError(
            "Master contains duplicate IMDb IDs."
        )

    print(
        f"Master rows: {len(master):,}"
    )

    # -----------------------------------------------------------------
    # LOAD COMPLETE IMDB -> TMDB MAPPING
    # -----------------------------------------------------------------

    evidence = pd.read_csv(
        EVIDENCE_PATH,
        low_memory=False,
    )

    required = {
        "imdb_id",
        "tmdb_movie_id",
    }

    missing = (
        required
        - set(evidence.columns)
    )

    if missing:
        raise KeyError(
            "Phase 0B evidence is missing "
            f"required columns: {sorted(missing)}\n\n"
            f"Actual columns:\n"
            f"{list(evidence.columns)}"
        )

    evidence = evidence[
        [
            "imdb_id",
            "tmdb_movie_id",
        ]
    ].copy()

    evidence["imdb_id"] = (
        evidence["imdb_id"]
        .map(normalize_imdb_id)
    )

    evidence["tmdb_movie_id"] = (
        pd.to_numeric(
            evidence["tmdb_movie_id"],
            errors="coerce",
        )
        .astype("Int64")
    )

    evidence = (
        evidence
        .dropna(
            subset=[
                "imdb_id",
                "tmdb_movie_id",
            ]
        )
        .drop_duplicates()
    )

    # Check one IMDb -> one TMDB ID.
    mapping_counts = (
        evidence
        .groupby("imdb_id")[
            "tmdb_movie_id"
        ]
        .nunique()
    )

    conflicting = (
        mapping_counts[
            mapping_counts > 1
        ]
    )

    if len(conflicting):
        raise RuntimeError(
            f"{len(conflicting):,} IMDb IDs map "
            "to multiple TMDB movie IDs."
        )

    imdb_tmdb = (
        evidence
        .drop_duplicates(
            subset="imdb_id"
        )
        .set_index("imdb_id")[
            "tmdb_movie_id"
        ]
        .astype(int)
        .to_dict()
    )

    print(
        "Phase 0B IMDb->TMDB mappings: "
        f"{len(imdb_tmdb):,}"
    )

    # Verify all master IDs have a TMDB mapping.
    missing_mapping = [
        imdb_id
        for imdb_id
        in master["imdb_id"]
        if imdb_id not in imdb_tmdb
    ]

    if missing_mapping:

        path = (
            REPORT_DIR
            / "release_timing_v03_missing_tmdb_mapping.csv"
        )

        master[
            master["imdb_id"].isin(
                missing_mapping
            )
        ].to_csv(
            path,
            index=False,
        )

        raise RuntimeError(
            f"{len(missing_mapping):,} master rows "
            "lack Phase 0B TMDB mappings.\n"
            f"See: {path}"
        )

    # -----------------------------------------------------------------
    # SCAN ALL HISTORICAL RAW JSON CACHE
    # -----------------------------------------------------------------

    records_by_tmdb = (
        scan_all_raw_json()
    )

    # -----------------------------------------------------------------
    # BUILD ONE PREFERRED DATE PER MASTER FILM
    # -----------------------------------------------------------------

    selected_rows = []

    for imdb_id in master["imdb_id"]:

        tmdb_id = int(
            imdb_tmdb[imdb_id]
        )

        records = records_by_tmdb.get(
            tmdb_id,
            [],
        )

        type3_dates = sorted(
            {
                date
                for release_type, date
                in records
                if release_type == 3
            }
        )

        type2_dates = sorted(
            {
                date
                for release_type, date
                in records
                if release_type == 2
            }
        )

        # -------------------------------------------------------------
        # USER-SPECIFIED PRIORITY:
        #
        # 1. Wide/theatrical (TMDB type 3)
        # 2. Limited theatrical (TMDB type 2) only when type 3 absent
        # -------------------------------------------------------------

        if type3_dates:

            preferred_date = (
                type3_dates[0]
            )

            basis = (
                "tmdb_us_type3_theatrical"
            )

        elif type2_dates:

            preferred_date = (
                type2_dates[0]
            )

            basis = (
                "tmdb_us_type2_limited_fallback"
            )

        else:

            preferred_date = pd.NaT

            basis = None

        selected_rows.append(
            {
                "imdb_id":
                    imdb_id,

                "tmdb_movie_id_release":
                    tmdb_id,

                "release_date_us_preferred":
                    preferred_date,

                "release_date_basis":
                    basis,

                "tmdb_type3_date_count":
                    len(type3_dates),

                "tmdb_type2_date_count":
                    len(type2_dates),

                "tmdb_first_type3_date":
                    (
                        type3_dates[0]
                        if type3_dates
                        else pd.NaT
                    ),

                "tmdb_first_type2_date":
                    (
                        type2_dates[0]
                        if type2_dates
                        else pd.NaT
                    ),
            }
        )

    selected = pd.DataFrame(
        selected_rows
    )

    # -----------------------------------------------------------------
    # REQUIRE COMPLETE DATE COVERAGE
    # -----------------------------------------------------------------

    missing_date_mask = (
        selected[
            "release_date_us_preferred"
        ].isna()
    )

    missing_date_n = int(
        missing_date_mask.sum()
    )

    if missing_date_n:

        missing_ids = set(
            selected.loc[
                missing_date_mask,
                "imdb_id",
            ]
        )

        audit = master[
            master["imdb_id"].isin(
                missing_ids
            )
        ].copy()

        audit = audit.merge(
            selected[
                [
                    "imdb_id",
                    "tmdb_movie_id_release",
                    "tmdb_type3_date_count",
                    "tmdb_type2_date_count",
                ]
            ],
            on="imdb_id",
            how="left",
            validate="one_to_one",
        )

        columns = [
            c
            for c in [
                "film_id",
                "imdb_id",
                "tmdb_movie_id_release",
                "title",
                "release_year",
                "tmdb_type3_date_count",
                "tmdb_type2_date_count",
            ]
            if c in audit.columns
        ]

        path = (
            REPORT_DIR
            / "release_timing_v03_missing_dates.csv"
        )

        audit[
            columns
        ].to_csv(
            path,
            index=False,
        )

        print()
        print("=" * 78)
        print(
            "INCOMPLETE — NO MASTER WRITTEN"
        )
        print("=" * 78)

        print(
            "Master rows without a recovered "
            "type-3/type-2 date: "
            f"{missing_date_n:,}"
        )

        print(
            f"Audit:\n  {path}"
        )

        raise RuntimeError(
            "Release-date cache recovery remains "
            "incomplete. See audit above."
        )

    # -----------------------------------------------------------------
    # JOIN TO MASTER
    # -----------------------------------------------------------------

    out = master.merge(
        selected,
        on="imdb_id",
        how="left",
        validate="one_to_one",
    )

    if len(out) != original_rows:
        raise RuntimeError(
            "Master row count changed."
        )

    # -----------------------------------------------------------------
    # PRESERVE PRIOR RELEASE YEAR
    # -----------------------------------------------------------------

    if "release_year" in out.columns:

        if (
            "release_year_prior_rt_chronology"
            not in out.columns
        ):

            out[
                "release_year_prior_rt_chronology"
            ] = (
                pd.to_numeric(
                    out["release_year"],
                    errors="coerce",
                )
                .astype("Int64")
            )

    # -----------------------------------------------------------------
    # BUILD REQUESTED FOUR FEATURES
    # -----------------------------------------------------------------

    dates = pd.to_datetime(
        out[
            "release_date_us_preferred"
        ],
        errors="raise",
    )

    out["release_year"] = (
        dates.dt.year
        .astype("Int64")
    )

    out["release_month"] = (
        dates.dt.month
        .astype("Int64")
    )

    day_of_year = (
        dates.dt.dayofyear
        .astype(float)
    )

    days_in_year = np.where(
        dates.dt.is_leap_year,
        366.0,
        365.0,
    )

    angle = (
        2.0
        * np.pi
        * (
            (day_of_year - 1.0)
            / days_in_year
        )
    )

    out[
        "release_day_of_year_sin"
    ] = np.sin(angle)

    out[
        "release_day_of_year_cos"
    ] = np.cos(angle)

    # -----------------------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------------------

    requested = [
        "release_year",
        "release_month",
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]

    for column in requested:

        missing_n = int(
            out[column]
            .isna()
            .sum()
        )

        if missing_n:
            raise RuntimeError(
                f"{column} has "
                f"{missing_n:,} missing values."
            )

    if not (
        out["release_month"]
        .between(1, 12)
        .all()
    ):
        raise RuntimeError(
            "release_month outside 1-12."
        )

    for column in [
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]:

        if not (
            out[column]
            .between(
                -1.0000001,
                1.0000001,
            )
            .all()
        ):
            raise RuntimeError(
                f"{column} outside [-1,1]."
            )

    if out["imdb_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate IMDb IDs introduced."
        )

    # -----------------------------------------------------------------
    # AUDIT OLD YEAR VS SELECTED U.S. RELEASE YEAR
    # -----------------------------------------------------------------

    old_year = (
        out[
            "release_year_prior_rt_chronology"
        ]
    )

    new_year = out[
        "release_year"
    ]

    changed = (
        old_year.notna()
        & new_year.notna()
        & old_year.ne(new_year)
    )

    audit_columns = [
        c
        for c in [
            "film_id",
            "imdb_id",
            "tmdb_movie_id_release",
            "title",
            "release_year_prior_rt_chronology",
            "release_year",
            "release_month",
            "release_date_us_preferred",
            "release_date_basis",
            "tmdb_first_type2_date",
            "tmdb_first_type3_date",
            "tmdb_type2_date_count",
            "tmdb_type3_date_count",
            "release_day_of_year_sin",
            "release_day_of_year_cos",
        ]
        if c in out.columns
    ]

    selected_path = (
        REPORT_DIR
        / "release_timing_v03_selected_dates.csv"
    )

    diff_path = (
        REPORT_DIR
        / "release_timing_v03_year_differences.csv"
    )

    out[
        audit_columns
    ].to_csv(
        selected_path,
        index=False,
    )

    out.loc[
        changed,
        audit_columns,
    ].to_csv(
        diff_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # WRITE ONLY AFTER ALL CHECKS PASS
    # -----------------------------------------------------------------

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists:\n"
            f"  {OUTPUT_PATH}\n\n"
            "Delete it manually before rebuilding."
        )

    temporary = (
        OUTPUT_PATH.with_suffix(
            ".tmp.parquet"
        )
    )

    if temporary.exists():
        temporary.unlink()

    out.to_parquet(
        temporary,
        index=False,
    )

    temporary.replace(
        OUTPUT_PATH
    )

    # -----------------------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------------------

    basis_counts = (
        out[
            "release_date_basis"
        ]
        .value_counts()
        .to_dict()
    )

    type3_n = int(
        basis_counts.get(
            "tmdb_us_type3_theatrical",
            0,
        )
    )

    type2_n = int(
        basis_counts.get(
            "tmdb_us_type2_limited_fallback",
            0,
        )
    )

    summary = {
        "version":
            "release_timing_v0.3",

        "rows":
            int(len(out)),

        "input_master":
            str(input_path),

        "input_master_sha256":
            sha256_file(input_path),

        "phase0b_mapping":
            str(EVIDENCE_PATH),

        "phase0b_mapping_sha256":
            sha256_file(EVIDENCE_PATH),

        "output_master":
            str(OUTPUT_PATH),

        "output_master_sha256":
            sha256_file(OUTPUT_PATH),

        "release_rule": (
            "Earliest U.S. TMDB type-3 theatrical "
            "date if any type-3 record exists; "
            "otherwise earliest U.S. TMDB type-2 "
            "limited theatrical date."
        ),

        "type3_selected":
            type3_n,

        "type2_limited_fallback":
            type2_n,

        "release_year_changed_vs_prior_rt":
            int(changed.sum()),

        "features": requested,
    }

    summary_path = (
        REPORT_DIR
        / "release_timing_v03_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print(
        "PASS — RELEASE TIMING ENRICHMENT v0.3 COMPLETE"
    )
    print("=" * 78)

    print(
        f"Rows preserved: {len(out):,}"
    )

    print(
        f"Type-3 theatrical selected: "
        f"{type3_n:,}"
    )

    print(
        f"Type-2 limited fallback selected: "
        f"{type2_n:,}"
    )

    print(
        "Release year differs from prior "
        f"RT chronology: "
        f"{int(changed.sum()):,}"
    )

    print()

    print("Added/defined analytical features:")

    for column in requested:
        print(f"  {column}")

    print()

    print(
        f"Output parquet:\n  {OUTPUT_PATH}"
    )

    print(
        f"\nSelected-date audit:\n  "
        f"{selected_path}"
    )

    print(
        f"\nYear-difference audit:\n  "
        f"{diff_path}"
    )

    print(
        f"\nSummary:\n  "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()
