from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path(".").resolve()

INPUT_MASTER = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet"
)

RT_SOURCE_CANDIDATES = [
    ROOT / "data/processed/phase0_rt_candidate_cohort.parquet",
    ROOT / "data/processed/phase0_rt_candidate_cohort.csv.gz",
    ROOT / "data/processed/phase0_rt_candidate_cohort.csv",
]

PHASE0B_EVIDENCE = (
    ROOT
    / "reports/phase0b/"
      "phase0b_tmdb_us_release_evidence_v07.csv"
)

PHASE0B_CACHE = (
    ROOT
    / "data/raw/tmdb/"
      "phase0b_tmdb_us_release_cache_v07.jsonl"
)

OUTPUT = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)

REPORT_DIR = (
    ROOT
    / "reports/release_timing"
)

SNAPSHOT_DATE = pd.Timestamp("2023-04-12")

# A TMDB theatrical record more than one year from the RT theatrical
# anchor is treated as a different release/rerelease event rather than
# part of the film's initial relevant theatrical run.
PLAUSIBLE_WINDOW_DAYS = 90


# =============================================================================
# HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def parse_date(value):
    if value is None:
        return pd.NaT

    ts = pd.to_datetime(
        value,
        errors="coerce",
        utc=True,
    )

    if pd.isna(ts):
        return pd.NaT

    return (
        ts.tz_convert(None)
        .normalize()
    )


def read_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()

    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)

    return pd.read_csv(
        path,
        low_memory=False,
    )


def choose_column(
    df: pd.DataFrame,
    candidates: list[str],
):
    lower = {
        str(c).lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]

    return None


# =============================================================================
# RECOVER EXACT RT THEATRICAL-DATE ANCHOR
# =============================================================================

def recover_rt_anchor(
    master: pd.DataFrame,
):
    """
    Recover exact Rotten Tomatoes releaseDateTheaters without changing
    the frozen master chronology.

    Prefer a date already present in the master. Otherwise recover it
    from the original Phase 0 candidate cohort.
    """

    date_candidates = [
        "release_date_theaters",
        "releaseDateTheaters",
        "rt_release_date_theaters",
    ]

    # -----------------------------------------------------------------
    # Case 1: master already contains exact RT theatrical date.
    # -----------------------------------------------------------------

    date_col = choose_column(
        master,
        date_candidates,
    )

    if date_col is not None:

        dates = pd.to_datetime(
            master[date_col],
            errors="coerce",
        ).dt.normalize()

        if dates.notna().all():
            return (
                dates,
                f"master:{date_col}",
            )

    # -----------------------------------------------------------------
    # Case 2: recover from Phase 0 source.
    # -----------------------------------------------------------------

    source = next(
        (
            p
            for p in RT_SOURCE_CANDIDATES
            if p.exists()
        ),
        None,
    )

    if source is None:
        raise FileNotFoundError(
            "Could not locate the Phase 0 RT candidate cohort.\n"
            "Checked:\n"
            + "\n".join(
                f"  {p}"
                for p in RT_SOURCE_CANDIDATES
            )
        )

    rt = read_table(
        source
    ).copy()

    date_col = choose_column(
        rt,
        date_candidates,
    )

    if date_col is None:
        raise RuntimeError(
            "Phase 0 cohort does not contain a recognized "
            "RT theatrical-date field.\n\n"
            f"Columns:\n{list(rt.columns)}"
        )

    join_candidates = [
        "film_id",
        "rt_id",
        "rotten_tomatoes_id",
        "rotten_tomatoes_link",
    ]

    viable = []

    for key in join_candidates:

        if (
            key not in master.columns
            or key not in rt.columns
        ):
            continue

        left = master[
            [key]
        ].copy()

        right = rt[
            [
                key,
                date_col,
            ]
        ].copy()

        right = right.dropna(
            subset=[key]
        )

        # Phase 0 should be unique on the RT identity key.
        if right[key].duplicated().any():
            continue

        trial = left.merge(
            right,
            on=key,
            how="left",
            validate="one_to_one",
        )

        coverage = int(
            pd.to_datetime(
                trial[date_col],
                errors="coerce",
            )
            .notna()
            .sum()
        )

        viable.append(
            (
                coverage,
                key,
                trial,
            )
        )

    if not viable:
        raise RuntimeError(
            "Could not identify a common unique key between "
            "the master and Phase 0 RT cohort.\n\n"
            f"Master columns:\n{list(master.columns)}\n\n"
            f"Phase 0 columns:\n{list(rt.columns)}"
        )

    viable.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    coverage, join_key, trial = viable[0]

    if coverage != len(master):

        raise RuntimeError(
            "RT theatrical-date recovery was incomplete.\n"
            f"Join key: {join_key}\n"
            f"Recovered: {coverage:,}/{len(master):,}"
        )

    dates = pd.to_datetime(
        trial[date_col],
        errors="raise",
    ).dt.normalize()

    return (
        dates,
        f"{source}:{date_col} via {join_key}",
    )


# =============================================================================
# TMDB CACHE EXTRACTION
# =============================================================================

def get_tmdb_id(record):
    find_payload = record.get(
        "find_payload"
    )

    if isinstance(
        find_payload,
        dict,
    ):
        results = find_payload.get(
            "movie_results",
            [],
        )

        if (
            isinstance(results, list)
            and results
            and isinstance(
                results[0],
                dict,
            )
        ):
            try:
                return int(
                    results[0]["id"]
                )
            except Exception:
                pass

    for key in [
        "tmdb_movie_id",
        "tmdb_id",
    ]:
        try:
            if record.get(key) is not None:
                return int(
                    record[key]
                )
        except Exception:
            pass

    return None


def find_us_theatrical_records(obj):
    """
    Recursively find U.S. TMDB release types 2 and 3.
    """

    found = []

    if isinstance(obj, list):

        for item in obj:
            found.extend(
                find_us_theatrical_records(
                    item
                )
            )

        return found

    if not isinstance(obj, dict):
        return found

    if (
        obj.get("iso_3166_1") == "US"
        and isinstance(
            obj.get("release_dates"),
            list,
        )
    ):

        for record in obj[
            "release_dates"
        ]:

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

            if pd.isna(
                release_date
            ):
                continue

            found.append(
                (
                    release_type,
                    release_date,
                )
            )

    for value in obj.values():

        if isinstance(
            value,
            (dict, list),
        ):
            found.extend(
                find_us_theatrical_records(
                    value
                )
            )

    return found


def load_tmdb_cache():
    records_by_tmdb = {}

    cache_rows = 0
    cache_tmdb_ids = set()

    with PHASE0B_CACHE.open(
        "r",
        encoding="utf-8",
    ) as f:

        for cache_rows, line in enumerate(
            f,
            start=1,
        ):

            if (
                cache_rows == 1
                or cache_rows % 1000 == 0
            ):
                print(
                    f"  processed "
                    f"{cache_rows:,} cache rows"
                )

            line = line.strip()

            if not line:
                continue

            obj = json.loads(
                line
            )

            tmdb_id = get_tmdb_id(
                obj
            )

            if tmdb_id is None:
                continue

            cache_tmdb_ids.add(
                tmdb_id
            )

            values = (
                find_us_theatrical_records(
                    obj
                )
            )

            if not values:
                continue

            bucket = records_by_tmdb.setdefault(
                tmdb_id,
                set(),
            )

            bucket.update(
                values
            )

    return (
        records_by_tmdb,
        cache_rows,
        cache_tmdb_ids,
    )


# =============================================================================
# DATE SELECTION
# =============================================================================

def nearest_date(
    dates,
    anchor,
):
    """
    Choose date closest to RT anchor.
    Ties go to the earlier date.
    """

    return min(
        dates,
        key=lambda d: (
            abs(
                (d - anchor).days
            ),
            d,
        ),
    )


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_files = [
        INPUT_MASTER,
        PHASE0B_EVIDENCE,
        PHASE0B_CACHE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    print("=" * 78)
    print(
        "DMC RELEASE TIMING ENRICHMENT v0.5.1"
    )
    print("=" * 78)

    print(
        f"Master : {INPUT_MASTER}"
    )
    print(
        f"TMDB map: {PHASE0B_EVIDENCE}"
    )
    print(
        f"Cache  : {PHASE0B_CACHE}"
    )
    print(
        f"Output : {OUTPUT}"
    )
    print()

    # =================================================================
    # LOAD FROZEN MASTER
    # =================================================================

    master = pd.read_parquet(
        INPUT_MASTER
    ).copy()

    original_columns = list(
        master.columns
    )

    if len(master) != 13180:
        raise RuntimeError(
            "Expected 13,180 rows; "
            f"found {len(master):,}."
        )

    if "release_year" not in master.columns:
        raise KeyError(
            "Frozen master lacks release_year."
        )

    if "imdb_id" not in master.columns:
        raise KeyError(
            "Frozen master lacks imdb_id."
        )

    canonical_release_year = (
        pd.to_numeric(
            master["release_year"],
            errors="raise",
        )
        .astype("Int64")
        .copy()
    )

    master["imdb_id"] = (
        master["imdb_id"]
        .astype(str)
        .str.strip()
    )

    if master[
        "imdb_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate IMDb IDs in master."
        )

    # =================================================================
    # RECOVER EXACT RT DATE
    # =================================================================

    (
        rt_dates,
        rt_anchor_source,
    ) = recover_rt_anchor(
        master
    )

    master[
        "rt_release_date_theaters_anchor"
    ] = rt_dates.values

    if master[
        "rt_release_date_theaters_anchor"
    ].isna().any():
        raise RuntimeError(
            "RT anchor contains missing dates."
        )

    if (
        master[
            "rt_release_date_theaters_anchor"
        ].max()
        > SNAPSHOT_DATE
    ):
        raise RuntimeError(
            "RT anchor contains a date after "
            "2023-04-12."
        )

    # The frozen release year must correspond to the frozen chronology.
    # We audit disagreement but do not modify it.
    rt_anchor_year = (
        master[
            "rt_release_date_theaters_anchor"
        ]
        .dt.year
        .astype("Int64")
    )

    rt_year_disagreement = (
        canonical_release_year
        .ne(rt_anchor_year)
    )

    print(
        "RT anchor source: "
        f"{rt_anchor_source}"
    )

    print(
        "Frozen release_year vs exact RT "
        "release-date year differences: "
        f"{int(rt_year_disagreement.sum()):,}"
    )

    # =================================================================
    # IMDb -> TMDB MAP
    # =================================================================

    evidence = pd.read_csv(
        PHASE0B_EVIDENCE,
        low_memory=False,
    )

    for col in [
        "imdb_id",
        "tmdb_movie_id",
    ]:
        if col not in evidence.columns:
            raise KeyError(
                f"Missing {col} in "
                "Phase 0B evidence."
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
            evidence[
                "tmdb_movie_id"
            ],
            errors="coerce",
        )
    )

    evidence = evidence.dropna(
        subset=[
            "imdb_id",
            "tmdb_movie_id",
        ]
    )

    evidence[
        "tmdb_movie_id"
    ] = (
        evidence[
            "tmdb_movie_id"
        ]
        .astype(int)
    )

    conflicts = (
        evidence
        .groupby("imdb_id")[
            "tmdb_movie_id"
        ]
        .nunique()
    )

    if (
        conflicts > 1
    ).any():
        raise RuntimeError(
            "Conflicting IMDb -> TMDB "
            "mappings detected."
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

    missing_mapping = (
        set(master["imdb_id"])
        - set(imdb_to_tmdb)
    )

    if missing_mapping:
        raise RuntimeError(
            f"{len(missing_mapping):,} "
            "master IMDb IDs lack TMDB mapping."
        )

    # =================================================================
    # LOAD COMPLETE PHASE 0B CACHE
    # =================================================================

    print()
    print(
        "Reading Phase 0B TMDB JSONL cache..."
    )

    (
        records_by_tmdb,
        cache_rows,
        cache_tmdb_ids,
    ) = load_tmdb_cache()

    print()
    print(
        f"JSONL rows read: "
        f"{cache_rows:,}"
    )

    print(
        f"Unique TMDB IDs: "
        f"{len(cache_tmdb_ids):,}"
    )

    # =================================================================
    # SELECT HISTORICALLY PLAUSIBLE RELEASE TIMING
    # =================================================================

    selected_rows = []

    post_snapshot_records_rejected = 0
    distant_records_rejected = 0

    for row in master[
        [
            "imdb_id",
            "rt_release_date_theaters_anchor",
        ]
    ].itertuples(
        index=False
    ):

        imdb_id = row.imdb_id

        anchor = (
            row.rt_release_date_theaters_anchor
        )

        tmdb_id = int(
            imdb_to_tmdb[
                imdb_id
            ]
        )

        raw_records = (
            records_by_tmdb.get(
                tmdb_id,
                set(),
            )
        )

        pre_snapshot = []

        post_snapshot = []

        for (
            release_type,
            release_date,
        ) in raw_records:

            if (
                release_date
                <= SNAPSHOT_DATE
            ):
                pre_snapshot.append(
                    (
                        release_type,
                        release_date,
                    )
                )
            else:
                post_snapshot.append(
                    (
                        release_type,
                        release_date,
                    )
                )

        post_snapshot_records_rejected += (
            len(post_snapshot)
        )

        plausible = []

        distant = []

        for (
            release_type,
            release_date,
        ) in pre_snapshot:

            delta_days = (
                release_date
                - anchor
            ).days

            if (
                abs(delta_days)
                <= PLAUSIBLE_WINDOW_DAYS
            ):
                plausible.append(
                    (
                        release_type,
                        release_date,
                    )
                )
            else:
                distant.append(
                    (
                        release_type,
                        release_date,
                    )
                )

        distant_records_rejected += (
            len(distant)
        )

        plausible_type3 = sorted(
            {
                d
                for t, d
                in plausible
                if t == 3
            }
        )

        plausible_type2 = sorted(
            {
                d
                for t, d
                in plausible
                if t == 2
            }
        )

        all_pre_type3 = sorted(
            {
                d
                for t, d
                in pre_snapshot
                if t == 3
            }
        )

        all_pre_type2 = sorted(
            {
                d
                for t, d
                in pre_snapshot
                if t == 2
            }
        )

        if plausible_type3:

            selected_date = (
                nearest_date(
                    plausible_type3,
                    anchor,
                )
            )

            basis = (
                "tmdb_us_type3_near_rt_anchor"
            )

            selected_type = 3

        elif plausible_type2:

            selected_date = (
                nearest_date(
                    plausible_type2,
                    anchor,
                )
            )

            basis = (
                "tmdb_us_type2_limited_near_rt_anchor"
            )

            selected_type = 2

        else:

            # Crucial v0.5 safeguard:
            # use the original RT theatrical date rather than
            # allowing a distant TMDB rerelease to redefine timing.
            selected_date = anchor

            basis = (
                "rt_release_date_theaters_fallback"
            )

            selected_type = pd.NA

        offset_days = int(
            (
                selected_date
                - anchor
            ).days
        )

        selected_rows.append(
            {
                "imdb_id":
                    imdb_id,

                "tmdb_movie_id_release":
                    tmdb_id,

                "us_theatrical_release_date":
                    selected_date,

                "us_theatrical_release_basis":
                    basis,

                "us_theatrical_tmdb_type":
                    selected_type,

                "us_theatrical_date_offset_days_from_rt":
                    offset_days,

                "tmdb_type3_pre_snapshot_count":
                    len(
                        all_pre_type3
                    ),

                "tmdb_type2_pre_snapshot_count":
                    len(
                        all_pre_type2
                    ),

                "tmdb_type3_plausible_count":
                    len(
                        plausible_type3
                    ),

                "tmdb_type2_plausible_count":
                    len(
                        plausible_type2
                    ),

                "tmdb_first_type3_pre_snapshot_date":
                    (
                        all_pre_type3[0]
                        if all_pre_type3
                        else pd.NaT
                    ),

                "tmdb_first_type2_pre_snapshot_date":
                    (
                        all_pre_type2[0]
                        if all_pre_type2
                        else pd.NaT
                    ),

                "tmdb_post_snapshot_record_count":
                    len(
                        post_snapshot
                    ),

                "tmdb_distant_pre_snapshot_record_count":
                    len(
                        distant
                    ),
            }
        )

    selected = pd.DataFrame(
        selected_rows
    )

    # =================================================================
    # MERGE
    # =================================================================

    out = master.merge(
        selected,
        on="imdb_id",
        how="left",
        validate="one_to_one",
    )

    if len(out) != len(master):
        raise RuntimeError(
            "Row count changed."
        )

    # =================================================================
    # DEFINE NEW FEATURE FAMILY
    # =================================================================

    timing_date = pd.to_datetime(
        out[
            "us_theatrical_release_date"
        ],
        errors="raise",
    )

    out[
        "us_theatrical_release_year"
    ] = (
        timing_date.dt.year
        .astype("Int64")
    )

    out[
        "us_theatrical_release_month"
    ] = (
        timing_date.dt.month
        .astype("Int64")
    )

    day_of_year = (
        timing_date.dt.dayofyear
        .astype(float)
    )

    days_in_year = np.where(
        timing_date.dt.is_leap_year,
        366.0,
        365.0,
    )

    angle = (
        2.0
        * np.pi
        * (
            (
                day_of_year
                - 1.0
            )
            / days_in_year
        )
    )

    out[
        "us_theatrical_release_day_of_year_sin"
    ] = np.sin(
        angle
    )

    out[
        "us_theatrical_release_day_of_year_cos"
    ] = np.cos(
        angle
    )

    # =================================================================
    # HARD SAFETY CHECK:
    # FROZEN RELEASE YEAR MUST NOT CHANGE
    # =================================================================

    current_release_year = (
        pd.to_numeric(
            out[
                "release_year"
            ],
            errors="raise",
        )
        .astype("Int64")
    )

    if not current_release_year.equals(
        canonical_release_year
    ):
        raise RuntimeError(
            "FATAL: v0.5 changed canonical release_year."
        )

    # =================================================================
    # VALIDATION
    # =================================================================

    new_features = [
        "us_theatrical_release_year",
        "us_theatrical_release_month",
        "us_theatrical_release_day_of_year_sin",
        "us_theatrical_release_day_of_year_cos",
    ]

    for col in new_features:

        if out[
            col
        ].isna().any():

            raise RuntimeError(
                f"{col} contains missing values."
            )

    if not (
        out[
            "us_theatrical_release_month"
        ]
        .between(
            1,
            12,
        )
        .all()
    ):
        raise RuntimeError(
            "Invalid release month."
        )

    if (
        timing_date
        > SNAPSHOT_DATE
    ).any():
        raise RuntimeError(
            "Selected timing date exceeds "
            "2023-04-12 snapshot."
        )

    # =================================================================
    # AUDITS
    # =================================================================

    basis_counts = (
        out[
            "us_theatrical_release_basis"
        ]
        .value_counts()
    )

    year_delta = (
        out[
            "us_theatrical_release_year"
        ]
        - out[
            "release_year"
        ]
    )

    out[
        "us_theatrical_year_delta_vs_canonical"
    ] = year_delta

    selected_audit_cols = [
        c
        for c in [
            "film_id",
            "imdb_id",
            "title",
            "release_year",
            "rt_release_date_theaters_anchor",
            "us_theatrical_release_date",
            "us_theatrical_release_year",
            "us_theatrical_release_month",
            "us_theatrical_release_basis",
            "us_theatrical_tmdb_type",
            "us_theatrical_date_offset_days_from_rt",
            "us_theatrical_year_delta_vs_canonical",
            "tmdb_type3_pre_snapshot_count",
            "tmdb_type2_pre_snapshot_count",
            "tmdb_type3_plausible_count",
            "tmdb_type2_plausible_count",
            "tmdb_first_type3_pre_snapshot_date",
            "tmdb_first_type2_pre_snapshot_date",
            "tmdb_post_snapshot_record_count",
            "tmdb_distant_pre_snapshot_record_count",
            "us_theatrical_release_day_of_year_sin",
            "us_theatrical_release_day_of_year_cos",
        ]
        if c in out.columns
    ]

    selected_audit = (
        REPORT_DIR
        / "release_timing_v051_selected_dates.csv"
    )

    fallback_audit = (
        REPORT_DIR
        / "release_timing_v051_rt_fallbacks.csv"
    )

    year_difference_audit = (
        REPORT_DIR
        / "release_timing_v051_year_differences.csv"
    )

    post_snapshot_audit = (
        REPORT_DIR
        / "release_timing_v051_post_snapshot_tmdb_cases.csv"
    )

    out[
        selected_audit_cols
    ].to_csv(
        selected_audit,
        index=False,
    )

    out.loc[
        out[
            "us_theatrical_release_basis"
        ].eq(
            "rt_release_date_theaters_fallback"
        ),
        selected_audit_cols,
    ].to_csv(
        fallback_audit,
        index=False,
    )

    out.loc[
        out[
            "us_theatrical_year_delta_vs_canonical"
        ].ne(0),
        selected_audit_cols,
    ].to_csv(
        year_difference_audit,
        index=False,
    )

    out.loc[
        out[
            "tmdb_post_snapshot_record_count"
        ].gt(0),
        selected_audit_cols,
    ].to_csv(
        post_snapshot_audit,
        index=False,
    )

    # =================================================================
    # WRITE OUTPUT
    # =================================================================

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists:\n"
            f"  {OUTPUT}\n\n"
            "Delete it manually if you intend "
            "to rebuild v0.5.1."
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
    # SUMMARY
    # =================================================================

    summary = {
        "version":
            "release_timing_v0.5.1",

        "input_master":
            str(INPUT_MASTER),

        "input_master_sha256":
            sha256_file(
                INPUT_MASTER
            ),

        "output_master":
            str(OUTPUT),

        "output_master_sha256":
            sha256_file(
                OUTPUT
            ),

        "rows":
            int(
                len(out)
            ),

        "snapshot_date":
            "2023-04-12",

        "plausible_window_days":
            PLAUSIBLE_WINDOW_DAYS,

        "canonical_release_year_preserved":
            True,

        "rt_anchor_source":
            rt_anchor_source,

        "selection_basis_counts": {
            str(k): int(v)
            for k, v
            in basis_counts.items()
        },

        "post_snapshot_tmdb_records_rejected":
            int(
                post_snapshot_records_rejected
            ),

        "distant_pre_snapshot_tmdb_records_rejected":
            int(
                distant_records_rejected
            ),

        "rows_with_post_snapshot_tmdb_records":
            int(
                out[
                    "tmdb_post_snapshot_record_count"
                ]
                .gt(0)
                .sum()
            ),

        "rows_using_rt_fallback":
            int(
                out[
                    "us_theatrical_release_basis"
                ]
                .eq(
                    "rt_release_date_theaters_fallback"
                )
                .sum()
            ),

        "us_timing_year_differs_from_canonical":
            int(
                out[
                    "us_theatrical_year_delta_vs_canonical"
                ]
                .ne(0)
                .sum()
            ),

        "features_added": (
            new_features
        ),
    }

    summary_path = (
        REPORT_DIR
        / "release_timing_v051_summary.json"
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
        "PASS — RELEASE TIMING ENRICHMENT v0.5.1 COMPLETE"
    )
    print("=" * 78)

    print(
        f"Rows preserved: "
        f"{len(out):,}"
    )

    print(
        "Canonical release_year changed: 0"
    )

    print()
    print("Selection basis:")

    for key, value in (
        basis_counts.items()
    ):
        print(
            f"  {key}: "
            f"{int(value):,}"
        )

    print()

    print(
        "Post-snapshot TMDB records rejected: "
        f"{post_snapshot_records_rejected:,}"
    )

    print(
        "Distant pre-snapshot TMDB records rejected: "
        f"{distant_records_rejected:,}"
    )

    print(
        "Rows with U.S. timing year != "
        "canonical release_year: "
        f"{int((year_delta != 0).sum()):,}"
    )

    print()
    print("New analytical features:")

    for col in new_features:
        print(
            f"  {col}"
        )

    print()
    print(
        f"Output:\n  {OUTPUT}"
    )

    print(
        f"\nSelected-date audit:\n  "
        f"{selected_audit}"
    )

    print(
        f"\nRT fallback audit:\n  "
        f"{fallback_audit}"
    )

    print(
        f"\nYear-difference audit:\n  "
        f"{year_difference_audit}"
    )

    print(
        f"\nPost-snapshot audit:\n  "
        f"{post_snapshot_audit}"
    )

    print(
        f"\nSummary:\n  "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()

