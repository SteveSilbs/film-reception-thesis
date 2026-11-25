from __future__ import annotations

import hashlib
import json
import math
import re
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

TMDB_CACHE_DIR = ROOT / "data/raw/tmdb"

OUTPUT_PATH = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v04_release_timing.parquet"
)

REPORT_DIR = ROOT / "reports/release_timing"


# ============================================================================
# HELPERS
# ============================================================================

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
        "No canonical master parquet was found.\nChecked:\n"
        + "\n".join(f"  {p}" for p in INPUT_CANDIDATES)
    )


def clean_colname(value: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().casefold(),
    ).strip("_")


def normalize_imdb_id(value) -> str | None:
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()

    match = re.search(r"\btt\d{5,10}\b", text)

    if match:
        return match.group(0)

    return None


def parse_release_date(value):
    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    try:
        ts = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )
    except Exception:
        return None

    if pd.isna(ts):
        return None

    return ts.tz_convert(None).normalize()


def parse_release_type(value):
    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    text = str(value).strip().casefold()

    # Numeric TMDB release types.
    try:
        num = int(float(text))

        if num in {2, 3}:
            return num
    except Exception:
        pass

    # Textual forms.
    if "limited" in text:
        return 2

    if (
        "wide" in text
        or text == "theatrical"
        or "type 3" in text
        or "type_3" in text
        or "type3" in text
    ):
        return 3

    return None


def safe_json_load(value):
    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    if not (
        value.startswith("{")
        or value.startswith("[")
    ):
        return None

    try:
        return json.loads(value)
    except Exception:
        return None


# ============================================================================
# RELEASE-RECORD EXTRACTION
# ============================================================================

def recursively_extract_release_records(obj):
    """
    Search arbitrary JSON/list/dict structures for TMDB-style
    release records containing a release type and release date.

    Returns:
        list[(release_type, Timestamp)]
    """

    found = []

    if isinstance(obj, list):

        for item in obj:
            found.extend(
                recursively_extract_release_records(item)
            )

        return found

    if not isinstance(obj, dict):
        return found

    normalized = {
        clean_colname(k): v
        for k, v in obj.items()
    }

    type_value = None
    date_value = None

    for candidate in [
        "release_type",
        "releasetype",
        "type",
        "tmdb_release_type",
    ]:
        if candidate in normalized:
            type_value = normalized[candidate]
            break

    for candidate in [
        "release_date",
        "releasedate",
        "date",
        "tmdb_release_date",
    ]:
        if candidate in normalized:
            date_value = normalized[candidate]
            break

    release_type = parse_release_type(type_value)
    release_date = parse_release_date(date_value)

    if (
        release_type in {2, 3}
        and release_date is not None
    ):
        found.append(
            (release_type, release_date)
        )

    # Traverse nested values too.
    for value in obj.values():

        if isinstance(value, (dict, list)):
            found.extend(
                recursively_extract_release_records(
                    value
                )
            )

        elif isinstance(value, str):
            parsed = safe_json_load(value)

            if parsed is not None:
                found.extend(
                    recursively_extract_release_records(
                        parsed
                    )
                )

    return found


def dates_from_text(value):
    """
    Extract YYYY-MM-DD-style values from a string.
    """

    if value is None:
        return []

    text = str(value)

    matches = re.findall(
        r"\b\d{4}-\d{2}-\d{2}\b",
        text,
    )

    dates = []

    for match in matches:
        parsed = parse_release_date(match)

        if parsed is not None:
            dates.append(parsed)

    return dates


def extract_row_records(row):
    """
    Extract type-2/type-3 release records from one Phase 0B
    evidence row.

    Handles:
    - release_type + release_date columns
    - nested JSON record columns
    - columns explicitly named as limited/type2 or wide/type3 dates
    """

    records = []

    row_dict = row.to_dict()

    # --------------------------------------------------------------
    # 1. Generic dict/JSON inspection.
    # --------------------------------------------------------------

    records.extend(
        recursively_extract_release_records(
            row_dict
        )
    )

    # --------------------------------------------------------------
    # 2. Explicitly named date columns.
    # --------------------------------------------------------------

    for column, value in row_dict.items():

        name = clean_colname(column)

        if "release" not in name:
            continue

        if "date" not in name:
            continue

        inferred_type = None

        if (
            "limited" in name
            or "type2" in name
            or "type_2" in name
        ):
            inferred_type = 2

        elif (
            "wide" in name
            or "type3" in name
            or "type_3" in name
            or "theatrical" in name
        ):
            inferred_type = 3

        if inferred_type is None:
            continue

        parsed_json = safe_json_load(value)

        if parsed_json is not None:

            nested = recursively_extract_release_records(
                parsed_json
            )

            if nested:
                records.extend(nested)
                continue

        for date in dates_from_text(value):
            records.append(
                (inferred_type, date)
            )

    # Remove duplicates.
    unique = sorted(
        set(records),
        key=lambda x: (
            x[0],
            x[1],
        ),
    )

    return unique


# ============================================================================
# EVIDENCE COLUMN DISCOVERY
# ============================================================================

def find_imdb_column(df):
    preferred = [
        "imdb_id",
        "imdb_tconst",
        "tconst",
        "resolved_imdb_id",
        "accepted_imdb_id",
        "working_imdb_id",
    ]

    normalized_map = {
        clean_colname(c): c
        for c in df.columns
    }

    for name in preferred:
        if name in normalized_map:
            return normalized_map[name]

    # Fall back to any column whose values actually look like IMDb IDs.
    for column in df.columns:

        sample = (
            df[column]
            .dropna()
            .astype(str)
            .head(500)
        )

        if len(sample) == 0:
            continue

        rate = (
            sample
            .str.match(r"^tt\d{5,10}$")
            .mean()
        )

        if rate >= 0.80:
            return column

    raise KeyError(
        "Could not identify the IMDb-ID column in "
        f"{EVIDENCE_PATH}.\n"
        f"Columns were:\n{list(df.columns)}"
    )


def find_tmdb_id_column(df):
    normalized_map = {
        clean_colname(c): c
        for c in df.columns
    }

    for name in [
        "tmdb_movie_id",
        "tmdb_id",
        "movie_id_tmdb",
    ]:
        if name in normalized_map:
            return normalized_map[name]

    return None


# ============================================================================
# OPTIONAL RAW CACHE FALLBACK
# ============================================================================

def unwrap_json(payload):
    if (
        isinstance(payload, dict)
        and "response" in payload
        and isinstance(
            payload["response"],
            (dict, list),
        )
    ):
        return payload["response"]

    return payload


def scan_tmdb_cache():
    """
    Recover IMDb -> TMDB IDs and TMDB-ID -> U.S. theatrical records
    from the original Phase 0B cache.

    This is used only if the Phase 0B CSV itself does not expose
    enough date detail.
    """

    imdb_to_tmdb = {}
    tmdb_to_records = {}

    if not TMDB_CACHE_DIR.exists():
        return imdb_to_tmdb, tmdb_to_records

    json_files = list(
        TMDB_CACHE_DIR.rglob("*.json")
    )

    if json_files:
        print(
            f"Scanning TMDB cache fallback: "
            f"{len(json_files):,} JSON files"
        )

    for path in json_files:

        try:
            payload = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            continue

        payload = unwrap_json(payload)

        stem = path.stem

        # ----------------------------------------------------------
        # IMDb -> TMDB mapping from /find cache.
        # ----------------------------------------------------------

        imdb_id = normalize_imdb_id(stem)

        if (
            imdb_id is not None
            and isinstance(payload, dict)
        ):

            movie_results = payload.get(
                "movie_results"
            )

            if (
                isinstance(movie_results, list)
                and len(movie_results) == 1
                and isinstance(
                    movie_results[0],
                    dict,
                )
                and movie_results[0].get("id")
                is not None
            ):
                try:
                    imdb_to_tmdb[imdb_id] = int(
                        movie_results[0]["id"]
                    )
                except Exception:
                    pass

        # ----------------------------------------------------------
        # Release-date cache.
        # ----------------------------------------------------------

        if not isinstance(payload, dict):
            continue

        results = payload.get("results")

        if not isinstance(results, list):
            continue

        release_records = []

        for block in results:

            if not isinstance(block, dict):
                continue

            if block.get("iso_3166_1") != "US":
                continue

            for record in block.get(
                "release_dates",
                [],
            ):

                if not isinstance(record, dict):
                    continue

                rtype = parse_release_type(
                    record.get("type")
                )

                rdate = parse_release_date(
                    record.get("release_date")
                )

                if (
                    rtype in {2, 3}
                    and rdate is not None
                ):
                    release_records.append(
                        (rtype, rdate)
                    )

        if not release_records:
            continue

        # TMDB release-cache filenames are commonly numeric.
        tmdb_id = None

        if stem.isdigit():
            tmdb_id = int(stem)

        elif payload.get("id") is not None:
            try:
                tmdb_id = int(
                    payload["id"]
                )
            except Exception:
                pass

        if tmdb_id is not None:
            tmdb_to_records.setdefault(
                tmdb_id,
                [],
            ).extend(
                release_records
            )

    # Deduplicate.
    for tmdb_id in list(
        tmdb_to_records
    ):
        tmdb_to_records[tmdb_id] = sorted(
            set(
                tmdb_to_records[tmdb_id]
            ),
            key=lambda x: (
                x[0],
                x[1],
            ),
        )

    return imdb_to_tmdb, tmdb_to_records


# ============================================================================
# MAIN
# ============================================================================

def main():

    input_path = choose_input()

    if not EVIDENCE_PATH.exists():
        raise FileNotFoundError(
            "\nFull Phase 0B TMDB evidence file is missing:\n"
            f"  {EVIDENCE_PATH}\n"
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
    print("DMC RELEASE TIMING ENRICHMENT v0.2")
    print("=" * 78)
    print(f"Input master : {input_path}")
    print(f"Release data : {EVIDENCE_PATH}")
    print(f"Output       : {OUTPUT_PATH}")
    print()

    # ----------------------------------------------------------------
    # LOAD MASTER
    # ----------------------------------------------------------------

    master = pd.read_parquet(
        input_path
    ).copy()

    original_rows = len(master)

    if "imdb_id" not in master.columns:
        raise KeyError(
            "Master parquet does not contain imdb_id."
        )

    master["imdb_id"] = (
        master["imdb_id"]
        .map(normalize_imdb_id)
    )

    if master["imdb_id"].isna().any():
        raise RuntimeError(
            f"{master['imdb_id'].isna().sum():,} "
            "master rows have unusable IMDb IDs."
        )

    if master["imdb_id"].duplicated().any():
        raise RuntimeError(
            "Master IMDb IDs are not unique."
        )

    print(
        f"Master rows: {len(master):,}"
    )

    # ----------------------------------------------------------------
    # LOAD FULL PHASE 0B RELEASE EVIDENCE
    # ----------------------------------------------------------------

    evidence = pd.read_csv(
        EVIDENCE_PATH,
        low_memory=False,
    )

    imdb_col = find_imdb_column(
        evidence
    )

    tmdb_col = find_tmdb_id_column(
        evidence
    )

    print(
        f"Phase 0B evidence rows: "
        f"{len(evidence):,}"
    )

    print(
        f"IMDb column detected: "
        f"{imdb_col}"
    )

    if tmdb_col:
        print(
            f"TMDB-ID column detected: "
            f"{tmdb_col}"
        )

    evidence["_imdb_id"] = (
        evidence[imdb_col]
        .map(normalize_imdb_id)
    )

    # ----------------------------------------------------------------
    # EXTRACT RELEASE RECORDS FROM FULL EVIDENCE FILE
    # ----------------------------------------------------------------

    records_by_imdb = {}

    tmdb_by_imdb = {}

    for _, row in evidence.iterrows():

        imdb_id = row["_imdb_id"]

        if imdb_id is None:
            continue

        extracted = extract_row_records(
            row
        )

        if extracted:
            records_by_imdb.setdefault(
                imdb_id,
                []
            ).extend(
                extracted
            )

        if tmdb_col is not None:

            value = row.get(tmdb_col)

            if pd.notna(value):

                try:
                    tmdb_by_imdb[
                        imdb_id
                    ] = int(float(value))
                except Exception:
                    pass

    # Deduplicate.
    for imdb_id in list(
        records_by_imdb
    ):

        records_by_imdb[
            imdb_id
        ] = sorted(
            set(
                records_by_imdb[
                    imdb_id
                ]
            ),
            key=lambda x: (
                x[0],
                x[1],
            ),
        )

    print(
        "IMDb IDs with dates recovered directly "
        f"from Phase 0B CSV: "
        f"{len(records_by_imdb):,}"
    )

    # ----------------------------------------------------------------
    # CACHE FALLBACK IF NECESSARY
    # ----------------------------------------------------------------

    master_ids = set(
        master["imdb_id"]
    )

    missing_before_cache = (
        master_ids
        - set(records_by_imdb)
    )

    if missing_before_cache:

        print(
            f"{len(missing_before_cache):,} master IMDb IDs "
            "still lack date records; checking original "
            "Phase 0B TMDB cache."
        )

        cache_imdb_to_tmdb, (
            cache_tmdb_to_records
        ) = scan_tmdb_cache()

        # Combine TMDB-ID mappings.
        for imdb_id, tmdb_id in (
            cache_imdb_to_tmdb.items()
        ):
            tmdb_by_imdb.setdefault(
                imdb_id,
                tmdb_id,
            )

        # Recover dates using TMDB ID.
        for imdb_id in (
            missing_before_cache
        ):

            tmdb_id = tmdb_by_imdb.get(
                imdb_id
            )

            if tmdb_id is None:
                continue

            cache_records = (
                cache_tmdb_to_records.get(
                    tmdb_id,
                    [],
                )
            )

            if cache_records:
                records_by_imdb[
                    imdb_id
                ] = cache_records

    # ----------------------------------------------------------------
    # SELECT DATE ACCORDING TO USER RULE
    # ----------------------------------------------------------------

    release_rows = []

    for imdb_id in master["imdb_id"]:

        records = records_by_imdb.get(
            imdb_id,
            [],
        )

        type3 = sorted(
            {
                date
                for rtype, date in records
                if rtype == 3
            }
        )

        type2 = sorted(
            {
                date
                for rtype, date in records
                if rtype == 2
            }
        )

        # CRITICAL RULE:
        # A type-3 theatrical date always takes priority,
        # even when a type-2 limited release happened earlier.
        if type3:

            chosen = type3[0]

            basis = (
                "tmdb_us_type3_theatrical"
            )

        elif type2:

            chosen = type2[0]

            basis = (
                "tmdb_us_type2_limited_fallback"
            )

        else:

            chosen = pd.NaT
            basis = None

        release_rows.append(
            {
                "imdb_id": imdb_id,

                "release_date_us_preferred":
                    chosen,

                "release_date_basis":
                    basis,

                "tmdb_type3_date_count":
                    len(type3),

                "tmdb_type2_date_count":
                    len(type2),

                "tmdb_first_type3_date":
                    (
                        type3[0]
                        if type3
                        else pd.NaT
                    ),

                "tmdb_first_type2_date":
                    (
                        type2[0]
                        if type2
                        else pd.NaT
                    ),
            }
        )

    release_df = pd.DataFrame(
        release_rows
    )

    # ----------------------------------------------------------------
    # VERIFY COVERAGE BEFORE MODIFYING MASTER
    # ----------------------------------------------------------------

    missing_dates = (
        release_df[
            "release_date_us_preferred"
        ].isna()
    )

    if missing_dates.any():

        missing_ids = set(
            release_df.loc[
                missing_dates,
                "imdb_id",
            ]
        )

        missing_report = (
            master[
                master["imdb_id"].isin(
                    missing_ids
                )
            ]
            .copy()
        )

        keep = [
            c
            for c in [
                "film_id",
                "imdb_id",
                "title",
                "release_year",
            ]
            if c in missing_report.columns
        ]

        missing_path = (
            REPORT_DIR
            / "release_timing_v02_missing_dates.csv"
        )

        missing_report[
            keep
        ].to_csv(
            missing_path,
            index=False,
        )

        raise RuntimeError(
            "\nRelease-date recovery is incomplete.\n"
            f"Master rows without type-3 or type-2 "
            f"U.S. theatrical dates: "
            f"{int(missing_dates.sum()):,}\n\n"
            f"Audit written to:\n  "
            f"{missing_path}\n\n"
            "No new master parquet was written."
        )

    # ----------------------------------------------------------------
    # MERGE
    # ----------------------------------------------------------------

    out = master.merge(
        release_df,
        on="imdb_id",
        how="left",
        validate="one_to_one",
    )

    if len(out) != original_rows:
        raise RuntimeError(
            "Row count changed during merge."
        )

    # ----------------------------------------------------------------
    # PRESERVE EXISTING PROJECT CHRONOLOGY
    # ----------------------------------------------------------------

    if "release_year" in out.columns:

        if (
            "release_year_prior_rt_chronology"
            not in out.columns
        ):

            out[
                "release_year_prior_rt_chronology"
            ] = pd.to_numeric(
                out["release_year"],
                errors="coerce",
            ).astype("Int64")

    # ----------------------------------------------------------------
    # CREATE REQUESTED FEATURES
    # ----------------------------------------------------------------

    dates = pd.to_datetime(
        out[
            "release_date_us_preferred"
        ],
        errors="raise",
    )

    # Requested feature 1
    out["release_year"] = (
        dates.dt.year.astype("Int64")
    )

    # Requested feature 2
    out["release_month"] = (
        dates.dt.month.astype("Int64")
    )

    day_of_year = (
        dates.dt.dayofyear.astype(float)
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

    # Requested feature 3
    out[
        "release_day_of_year_sin"
    ] = np.sin(angle)

    # Requested feature 4
    out[
        "release_day_of_year_cos"
    ] = np.cos(angle)

    # ----------------------------------------------------------------
    # VALIDATION
    # ----------------------------------------------------------------

    requested = [
        "release_year",
        "release_month",
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]

    for col in requested:

        n_missing = int(
            out[col].isna().sum()
        )

        if n_missing:
            raise RuntimeError(
                f"{col} contains "
                f"{n_missing:,} missing values."
            )

    if not (
        out["release_month"]
        .between(1, 12)
        .all()
    ):
        raise RuntimeError(
            "Invalid release_month detected."
        )

    if out["imdb_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate IMDb ID introduced."
        )

    if len(out) != original_rows:
        raise RuntimeError(
            "Row count changed."
        )

    # ----------------------------------------------------------------
    # YEAR-DIFFERENCE AUDIT
    # ----------------------------------------------------------------

    old_year = out[
        "release_year_prior_rt_chronology"
    ]

    new_year = out[
        "release_year"
    ]

    changed = (
        old_year.notna()
        & new_year.notna()
        & old_year.ne(new_year)
    )

    audit_cols = [
        c
        for c in [
            "film_id",
            "imdb_id",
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

    all_dates_path = (
        REPORT_DIR
        / "release_timing_v02_selected_dates.csv"
    )

    year_diff_path = (
        REPORT_DIR
        / "release_timing_v02_year_differences.csv"
    )

    out[
        audit_cols
    ].to_csv(
        all_dates_path,
        index=False,
    )

    out.loc[
        changed,
        audit_cols,
    ].to_csv(
        year_diff_path,
        index=False,
    )

    # ----------------------------------------------------------------
    # WRITE NEW PARQUET
    # ----------------------------------------------------------------

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"\nOutput already exists:\n"
            f"  {OUTPUT_PATH}\n\n"
            "Delete it manually if you intentionally "
            "want to rebuild it."
        )

    temp_path = (
        OUTPUT_PATH.with_suffix(
            ".tmp.parquet"
        )
    )

    if temp_path.exists():
        temp_path.unlink()

    out.to_parquet(
        temp_path,
        index=False,
    )

    temp_path.replace(
        OUTPUT_PATH
    )

    # ----------------------------------------------------------------
    # SUMMARY
    # ----------------------------------------------------------------

    basis_counts = (
        out["release_date_basis"]
        .value_counts()
        .to_dict()
    )

    summary = {
        "version":
            "release_timing_v0.2",

        "input_master":
            str(input_path),

        "input_master_sha256":
            sha256_file(input_path),

        "phase0b_release_evidence":
            str(EVIDENCE_PATH),

        "phase0b_release_evidence_sha256":
            sha256_file(EVIDENCE_PATH),

        "output_master":
            str(OUTPUT_PATH),

        "output_master_sha256":
            sha256_file(OUTPUT_PATH),

        "rows":
            int(len(out)),

        "selection_rule": (
            "Use earliest U.S. TMDB type-3 "
            "theatrical date whenever any type-3 "
            "date exists. If no type-3 date exists, "
            "use earliest U.S. TMDB type-2 limited "
            "theatrical date."
        ),

        "type3_theatrical_selected":
            int(
                basis_counts.get(
                    "tmdb_us_type3_theatrical",
                    0,
                )
            ),

        "type2_limited_fallback_selected":
            int(
                basis_counts.get(
                    "tmdb_us_type2_limited_fallback",
                    0,
                )
            ),

        "prior_rt_release_year_changed":
            int(changed.sum()),

        "features_added": requested,

        "provenance_columns": [
            "release_date_us_preferred",
            "release_date_basis",
            "tmdb_first_type2_date",
            "tmdb_first_type3_date",
            "tmdb_type2_date_count",
            "tmdb_type3_date_count",
            "release_year_prior_rt_chronology",
        ],
    }

    summary_path = (
        REPORT_DIR
        / "release_timing_v02_summary.json"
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
        "PASS — RELEASE TIMING "
        "ENRICHMENT v0.2 COMPLETE"
    )
    print("=" * 78)

    print(
        f"Rows preserved: "
        f"{len(out):,}"
    )

    print(
        "Type-3 theatrical dates selected: "
        f"{summary['type3_theatrical_selected']:,}"
    )

    print(
        "Type-2 limited fallbacks selected: "
        f"{summary['type2_limited_fallback_selected']:,}"
    )

    print(
        "Release year differs from prior "
        "RT chronology: "
        f"{int(changed.sum()):,}"
    )

    print()
    print("Requested columns:")

    for col in requested:
        print(f"  {col}")

    print()

    print(
        f"Output parquet:\n  "
        f"{OUTPUT_PATH}"
    )

    print(
        f"\nSelected-date audit:\n  "
        f"{all_dates_path}"
    )

    print(
        f"\nYear-difference audit:\n  "
        f"{year_diff_path}"
    )

    print(
        f"\nSummary:\n  "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()
