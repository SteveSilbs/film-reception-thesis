from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

INPUT = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet"
)

EVIDENCE = (
    ROOT
    / "reports/phase0b/"
      "phase0b_tmdb_us_release_evidence_v07.csv"
)

CACHE = (
    ROOT
    / "data/raw/tmdb/"
      "phase0b_tmdb_us_release_cache_v07.jsonl"
)

OUTPUT = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v04_release_timing.parquet"
)

REPORT_DIR = ROOT / "reports/release_timing"


def parse_date(value):
    if value is None:
        return None

    ts = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(ts):
        return None

    return ts.tz_convert(None).normalize()


def find_release_records(obj):
    """
    Recursively locate TMDB U.S. release-date blocks.

    Returns:
        [(release_type, date), ...]
    """

    found = []

    if isinstance(obj, list):

        for item in obj:
            found.extend(
                find_release_records(item)
            )

        return found

    if not isinstance(obj, dict):
        return found

    # Standard TMDB /release_dates country block.
    if (
        obj.get("iso_3166_1") == "US"
        and isinstance(
            obj.get("release_dates"),
            list,
        )
    ):

        for record in obj["release_dates"]:

            if not isinstance(record, dict):
                continue

            try:
                release_type = int(
                    record.get("type")
                )
            except Exception:
                continue

            if release_type not in {2, 3}:
                continue

            date = parse_date(
                record.get("release_date")
            )

            if date is not None:
                found.append(
                    (
                        release_type,
                        date,
                    )
                )

    for value in obj.values():

        if isinstance(
            value,
            (dict, list),
        ):
            found.extend(
                find_release_records(value)
            )

    return found


def get_tmdb_id(record):
    """
    Recover TMDB movie ID from the cached /find payload.
    """

    find_payload = record.get(
        "find_payload"
    )

    if isinstance(find_payload, dict):

        movie_results = (
            find_payload.get(
                "movie_results",
                []
            )
        )

        if (
            isinstance(movie_results, list)
            and len(movie_results) >= 1
            and isinstance(
                movie_results[0],
                dict,
            )
        ):

            value = movie_results[0].get(
                "id"
            )

            if value is not None:

                try:
                    return int(value)
                except Exception:
                    pass

    # Fallback direct keys.
    for key in [
        "tmdb_movie_id",
        "tmdb_id",
    ]:

        value = record.get(key)

        if value is not None:

            try:
                return int(value)
            except Exception:
                pass

    return None


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print(
        "DMC RELEASE TIMING ENRICHMENT v0.4"
    )
    print("=" * 78)

    print(f"Master : {INPUT}")
    print(f"Map    : {EVIDENCE}")
    print(f"Cache  : {CACHE}")
    print(f"Output : {OUTPUT}")
    print()

    for path in [
        INPUT,
        EVIDENCE,
        CACHE,
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    # =================================================================
    # MASTER
    # =================================================================

    master = pd.read_parquet(
        INPUT
    ).copy()

    n_master = len(master)

    if n_master != 13180:

        print(
            "WARNING: expected 13,180 master rows, "
            f"found {n_master:,}"
        )

    if "imdb_id" not in master.columns:
        raise KeyError(
            "Master has no imdb_id column."
        )

    master["imdb_id"] = (
        master["imdb_id"]
        .astype(str)
        .str.strip()
    )

    if master["imdb_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate imdb_id values in master."
        )

    # =================================================================
    # PHASE 0B IMDb -> TMDB MAP
    # =================================================================

    evidence = pd.read_csv(
        EVIDENCE,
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
            f"Evidence missing columns: "
            f"{sorted(missing)}"
        )

    evidence = evidence[
        [
            "imdb_id",
            "tmdb_movie_id",
        ]
    ].copy()

    evidence["imdb_id"] = (
        evidence["imdb_id"]
        .astype(str)
        .str.strip()
    )

    evidence["tmdb_movie_id"] = (
        pd.to_numeric(
            evidence["tmdb_movie_id"],
            errors="coerce",
        )
    )

    evidence = evidence.dropna(
        subset=[
            "imdb_id",
            "tmdb_movie_id",
        ]
    )

    evidence["tmdb_movie_id"] = (
        evidence["tmdb_movie_id"]
        .astype(int)
    )

    # Require one TMDB ID per IMDb ID.
    conflicts = (
        evidence
        .groupby("imdb_id")[
            "tmdb_movie_id"
        ]
        .nunique()
    )

    conflicts = conflicts[
        conflicts > 1
    ]

    if len(conflicts):

        raise RuntimeError(
            f"{len(conflicts):,} IMDb IDs "
            "map to multiple TMDB IDs."
        )

    imdb_to_tmdb = (
        evidence
        .drop_duplicates(
            subset="imdb_id"
        )
        .set_index("imdb_id")[
            "tmdb_movie_id"
        ]
        .to_dict()
    )

    print(
        "IMDb -> TMDB mappings: "
        f"{len(imdb_to_tmdb):,}"
    )

    missing_map = (
        set(master["imdb_id"])
        - set(imdb_to_tmdb)
    )

    if missing_map:

        raise RuntimeError(
            f"{len(missing_map):,} master IMDb IDs "
            "lack TMDB mappings."
        )

    # =================================================================
    # READ THE ACTUAL PHASE 0B JSONL CACHE
    # =================================================================

    records_by_tmdb = {}

    line_count = 0
    usable_records = 0
    cache_tmdb_ids = set()

    print()
    print("Reading Phase 0B JSONL cache...")

    with CACHE.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line_count, line in enumerate(
            f,
            start=1,
        ):

            if (
                line_count == 1
                or line_count % 1000 == 0
            ):
                print(
                    f"  processed "
                    f"{line_count:,} cache rows"
                )

            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)

            except json.JSONDecodeError as exc:

                raise RuntimeError(
                    f"Invalid JSON on JSONL line "
                    f"{line_count:,}: {exc}"
                )

            tmdb_id = get_tmdb_id(
                obj
            )

            if tmdb_id is None:
                continue

            cache_tmdb_ids.add(
                tmdb_id
            )

            release_records = (
                find_release_records(obj)
            )

            if not release_records:
                continue

            usable_records += 1

            bucket = records_by_tmdb.setdefault(
                tmdb_id,
                set(),
            )

            for item in release_records:
                bucket.add(item)

    print()
    print(
        f"JSONL rows read: "
        f"{line_count:,}"
    )

    print(
        f"Unique TMDB IDs in cache: "
        f"{len(cache_tmdb_ids):,}"
    )

    print(
        "Cache rows containing qualifying "
        f"U.S. type-2/type-3 records: "
        f"{usable_records:,}"
    )

    print(
        "TMDB movies with qualifying "
        f"release records: "
        f"{len(records_by_tmdb):,}"
    )

    # =================================================================
    # SELECT RELEASE DATE
    # =================================================================

    selected_rows = []

    for imdb_id in master[
        "imdb_id"
    ]:

        tmdb_id = int(
            imdb_to_tmdb[imdb_id]
        )

        records = (
            records_by_tmdb.get(
                tmdb_id,
                set(),
            )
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

        # =============================================================
        # USER-SPECIFIED RELEASE RULE
        #
        # If ANY wide/theatrical (type 3) date exists:
        #     use earliest type 3
        #
        # Else:
        #     use earliest limited theatrical (type 2)
        # =============================================================

        if type3_dates:

            chosen = type3_dates[0]

            basis = (
                "tmdb_us_type3_theatrical"
            )

        elif type2_dates:

            chosen = type2_dates[0]

            basis = (
                "tmdb_us_type2_limited_fallback"
            )

        else:

            chosen = pd.NaT
            basis = None

        selected_rows.append(
            {
                "imdb_id":
                    imdb_id,

                "tmdb_movie_id_release":
                    tmdb_id,

                "release_date_us_preferred":
                    chosen,

                "release_date_basis":
                    basis,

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

                "tmdb_type3_date_count":
                    len(type3_dates),

                "tmdb_type2_date_count":
                    len(type2_dates),
            }
        )

    selected = pd.DataFrame(
        selected_rows
    )

    # =================================================================
    # COVERAGE CHECK
    # =================================================================

    missing_mask = (
        selected[
            "release_date_us_preferred"
        ].isna()
    )

    missing_n = int(
        missing_mask.sum()
    )

    if missing_n:

        missing_ids = set(
            selected.loc[
                missing_mask,
                "imdb_id",
            ]
        )

        audit = master[
            master["imdb_id"].isin(
                missing_ids
            )
        ].copy()

        audit = audit.merge(
            selected,
            on="imdb_id",
            how="left",
            validate="one_to_one",
        )

        path = (
            REPORT_DIR
            / "release_timing_v04_missing_dates.csv"
        )

        cols = [
            c
            for c in [
                "film_id",
                "imdb_id",
                "title",
                "release_year",
                "tmdb_movie_id_release",
                "tmdb_type3_date_count",
                "tmdb_type2_date_count",
            ]
            if c in audit.columns
        ]

        audit[
            cols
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
            f"Missing preferred theatrical "
            f"dates: {missing_n:,}"
        )

        print(
            f"Audit: {path}"
        )

        raise RuntimeError(
            "Some master films still lack a "
            "type-3/type-2 U.S. theatrical date."
        )

    # =================================================================
    # JOIN TO MASTER
    # =================================================================

    out = master.merge(
        selected,
        on="imdb_id",
        how="left",
        validate="one_to_one",
    )

    if len(out) != n_master:
        raise RuntimeError(
            "Row count changed during merge."
        )

    # =================================================================
    # PRESERVE OLD RELEASE YEAR
    # =================================================================

    if "release_year" in out.columns:

        out[
            "release_year_prior_rt_chronology"
        ] = (
            pd.to_numeric(
                out["release_year"],
                errors="coerce",
            )
            .astype("Int64")
        )

    # =================================================================
    # FOUR REQUESTED FEATURES
    # =================================================================

    dates = pd.to_datetime(
        out[
            "release_date_us_preferred"
        ],
        errors="raise",
    )

    # 1
    out["release_year"] = (
        dates.dt.year
        .astype("Int64")
    )

    # 2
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

    radians = (
        2.0
        * np.pi
        * (
            (day_of_year - 1.0)
            / days_in_year
        )
    )

    # 3
    out[
        "release_day_of_year_sin"
    ] = np.sin(radians)

    # 4
    out[
        "release_day_of_year_cos"
    ] = np.cos(radians)

    # =================================================================
    # FINAL VALIDATION
    # =================================================================

    features = [
        "release_year",
        "release_month",
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]

    for col in features:

        if out[col].isna().any():

            raise RuntimeError(
                f"{col} contains missing values."
            )

    if not (
        out["release_month"]
        .between(1, 12)
        .all()
    ):

        raise RuntimeError(
            "Invalid month detected."
        )

    if out["imdb_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate IMDb IDs introduced."
        )

    # =================================================================
    # AUDIT YEAR CHANGES
    # =================================================================

    changed = (
        out[
            "release_year_prior_rt_chronology"
        ]
        .notna()
        &
        out["release_year"]
        .notna()
        &
        out[
            "release_year_prior_rt_chronology"
        ]
        .ne(
            out["release_year"]
        )
    )

    audit_cols = [
        c
        for c in [
            "film_id",
            "imdb_id",
            "title",
            "tmdb_movie_id_release",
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
        / "release_timing_v04_selected_dates.csv"
    )

    changed_path = (
        REPORT_DIR
        / "release_timing_v04_year_differences.csv"
    )

    out[
        audit_cols
    ].to_csv(
        selected_path,
        index=False,
    )

    out.loc[
        changed,
        audit_cols,
    ].to_csv(
        changed_path,
        index=False,
    )

    # =================================================================
    # WRITE PARQUET
    # =================================================================

    if OUTPUT.exists():

        raise FileExistsError(
            f"Output already exists:\n"
            f"{OUTPUT}\n\n"
            "Delete it manually before rebuilding."
        )

    temp = OUTPUT.with_suffix(
        ".tmp.parquet"
    )

    if temp.exists():
        temp.unlink()

    out.to_parquet(
        temp,
        index=False,
    )

    temp.replace(
        OUTPUT
    )

    # =================================================================
    # CLOSEOUT
    # =================================================================

    counts = (
        out["release_date_basis"]
        .value_counts()
        .to_dict()
    )

    type3_n = int(
        counts.get(
            "tmdb_us_type3_theatrical",
            0,
        )
    )

    type2_n = int(
        counts.get(
            "tmdb_us_type2_limited_fallback",
            0,
        )
    )

    print()
    print("=" * 78)
    print(
        "PASS — RELEASE TIMING ENRICHMENT v0.4 COMPLETE"
    )
    print("=" * 78)

    print(
        f"Rows preserved: "
        f"{len(out):,}"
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

    print(
        "Features added/defined:"
    )

    for col in features:
        print(f"  {col}")

    print()

    print(
        f"Output:\n  {OUTPUT}"
    )

    print(
        f"\nSelected-date audit:\n  "
        f"{selected_path}"
    )

    print(
        f"\nYear-difference audit:\n  "
        f"{changed_path}"
    )


if __name__ == "__main__":
    main()
