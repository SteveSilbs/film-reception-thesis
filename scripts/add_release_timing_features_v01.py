from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

# Prefer the newest existing master automatically.
DEFAULT_INPUT_CANDIDATES = [
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet",
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v02_mpa_enriched.parquet",
    ROOT / "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet",
]

DEFAULT_LEDGER = (
    ROOT
    / "reports/mpa_enrichment/mpa_enrichment_v01_resolution_ledger.csv"
)

DEFAULT_OUTPUT = (
    ROOT
    / "data/processed/"
      "dmc_us_theatrical_master_1970_2023-04-12_v04_release_timing.parquet"
)

DEFAULT_REPORT_DIR = ROOT / "reports/release_timing"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def resolve_input(user_input: str | None) -> Path:
    if user_input:
        path = Path(user_input)

        if not path.is_absolute():
            path = ROOT / path

        if not path.exists():
            raise FileNotFoundError(
                f"Input master not found: {path}"
            )

        return path

    for path in DEFAULT_INPUT_CANDIDATES:
        if path.exists():
            return path

    raise FileNotFoundError(
        "No canonical master parquet found.\nChecked:\n  "
        + "\n  ".join(str(p) for p in DEFAULT_INPUT_CANDIDATES)
    )


def parse_tmdb_date(value):
    """
    Convert a TMDB ISO release timestamp/date to a timezone-free
    normalized pandas Timestamp.
    """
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


def select_preferred_release(records_json):
    """
    U.S. theatrical release-date rule:

    1. If >=1 TMDB type-3 theatrical dates exist:
         choose earliest type-3 date.
         Ignore type-2 dates.

    2. Otherwise, if >=1 TMDB type-2 limited theatrical
       dates exist:
         choose earliest type-2 date.

    3. Otherwise:
         return missing.

    tmdb_release_records_json in the MPA enrichment ledger
    already contains the U.S. TMDB release records.
    """

    if records_json is None:
        records = []
    elif isinstance(records_json, float) and pd.isna(records_json):
        records = []
    else:
        try:
            records = json.loads(str(records_json))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid tmdb_release_records_json: {exc}"
            ) from exc

    type3_dates = []
    type2_dates = []

    for record in records:

        if not isinstance(record, dict):
            continue

        try:
            release_type = int(record.get("release_type"))
        except (TypeError, ValueError):
            continue

        date = parse_tmdb_date(
            record.get("release_date")
        )

        if date is None:
            continue

        # TMDB:
        # 2 = Theatrical (limited)
        # 3 = Theatrical
        if release_type == 3:
            type3_dates.append(date)

        elif release_type == 2:
            type2_dates.append(date)

    # IMPORTANT:
    # Wide/type-3 takes priority even when a limited date is earlier.
    if type3_dates:
        selected = min(type3_dates)
        basis = "tmdb_us_type3_theatrical"

    elif type2_dates:
        selected = min(type2_dates)
        basis = "tmdb_us_type2_limited"

    else:
        selected = pd.NaT
        basis = None

    return pd.Series(
        {
            "release_date_us_preferred": selected,
            "release_date_basis": basis,
            "tmdb_type3_date_count": len(type3_dates),
            "tmdb_type2_date_count": len(type2_dates),
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Add preferred U.S. theatrical release timing features "
            "to the DMC master parquet."
        )
    )

    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Input master parquet. If omitted, the newest known "
            "master is selected automatically."
        ),
    )

    parser.add_argument(
        "--ledger",
        default=str(DEFAULT_LEDGER),
        help=(
            "MPA enrichment ledger containing "
            "tmdb_release_records_json."
        ),
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="New enriched master parquet.",
    )

    parser.add_argument(
        "--report-dir",
        default=str(DEFAULT_REPORT_DIR),
        help="Directory for audit outputs.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow an existing output parquet to be replaced.",
    )

    args = parser.parse_args()

    input_path = resolve_input(args.input)

    ledger_path = Path(args.ledger)
    if not ledger_path.is_absolute():
        ledger_path = ROOT / ledger_path

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    report_dir = Path(args.report_dir)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir

    if not ledger_path.exists():
        raise FileNotFoundError(
            "\nTMDB release ledger not found:\n"
            f"  {ledger_path}\n\n"
            "Expected:\n"
            "  reports/mpa_enrichment/"
            "mpa_enrichment_v01_resolution_ledger.csv"
        )

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"\nOutput already exists:\n  {output_path}\n\n"
            "Use --overwrite only if replacement is intentional."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("DMC RELEASE TIMING ENRICHMENT v0.1")
    print("=" * 78)
    print(f"Input master : {input_path}")
    print(f"TMDB ledger : {ledger_path}")
    print(f"Output       : {output_path}")
    print()

    # ------------------------------------------------------------------
    # LOAD
    # ------------------------------------------------------------------

    master = pd.read_parquet(input_path)

    ledger = pd.read_csv(
        ledger_path,
        low_memory=False,
    )

    required_master = {
        "imdb_id",
    }

    required_ledger = {
        "imdb_id",
        "tmdb_release_records_json",
    }

    missing_master = (
        required_master
        - set(master.columns)
    )

    missing_ledger = (
        required_ledger
        - set(ledger.columns)
    )

    if missing_master:
        raise KeyError(
            "Master missing required columns: "
            f"{sorted(missing_master)}"
        )

    if missing_ledger:
        raise KeyError(
            "Ledger missing required columns: "
            f"{sorted(missing_ledger)}"
        )

    original_rows = len(master)
    original_column_count = len(master.columns)

    master = master.copy()
    ledger = ledger.copy()

    # ------------------------------------------------------------------
    # NORMALIZE EXACT JOIN KEY
    # ------------------------------------------------------------------

    master["imdb_id"] = (
        master["imdb_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    ledger["imdb_id"] = (
        ledger["imdb_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if master["imdb_id"].eq("").any():
        raise ValueError(
            "Master contains blank imdb_id values."
        )

    if master["imdb_id"].duplicated().any():

        dupes = (
            master.loc[
                master["imdb_id"].duplicated(False),
                "imdb_id",
            ]
            .head(20)
            .tolist()
        )

        raise ValueError(
            "Master imdb_id is not unique. "
            f"Examples: {dupes}"
        )

    if ledger["imdb_id"].duplicated().any():

        dupes = (
            ledger.loc[
                ledger["imdb_id"].duplicated(False),
                "imdb_id",
            ]
            .head(20)
            .tolist()
        )

        raise ValueError(
            "Ledger imdb_id is not unique. "
            f"Examples: {dupes}"
        )

    # ------------------------------------------------------------------
    # SELECT PREFERRED RELEASE DATE
    # ------------------------------------------------------------------

    release = ledger[
        [
            "imdb_id",
            "tmdb_release_records_json",
        ]
    ].copy()

    selected = (
        release["tmdb_release_records_json"]
        .apply(select_preferred_release)
    )

    release = pd.concat(
        [
            release[["imdb_id"]],
            selected,
        ],
        axis=1,
    )

    # ------------------------------------------------------------------
    # JOIN EXACTLY ONE-TO-ONE
    # ------------------------------------------------------------------

    master = master.merge(
        release,
        on="imdb_id",
        how="left",
        validate="one_to_one",
        indicator="_release_join",
    )

    if len(master) != original_rows:
        raise RuntimeError(
            "Row count changed during release-date join: "
            f"{original_rows:,} -> {len(master):,}"
        )

    unmatched = master["_release_join"].ne("both")

    if unmatched.any():

        unmatched_cols = [
            c
            for c in [
                "imdb_id",
                "title",
            ]
            if c in master.columns
        ]

        unmatched_path = (
            report_dir
            / "release_timing_v01_unmatched_master_rows.csv"
        )

        master.loc[
            unmatched,
            unmatched_cols,
        ].to_csv(
            unmatched_path,
            index=False,
        )

        raise RuntimeError(
            f"{int(unmatched.sum()):,} master rows did not "
            "match the TMDB ledger.\n"
            f"See: {unmatched_path}"
        )

    master = master.drop(
        columns="_release_join"
    )

    # ------------------------------------------------------------------
    # REQUIRE ONE QUALIFYING RELEASE DATE PER MASTER FILM
    # ------------------------------------------------------------------

    missing_date = (
        master["release_date_us_preferred"]
        .isna()
    )

    if missing_date.any():

        missing_cols = [
            c
            for c in [
                "imdb_id",
                "title",
                "tmdb_type3_date_count",
                "tmdb_type2_date_count",
            ]
            if c in master.columns
        ]

        missing_path = (
            report_dir
            / "release_timing_v01_missing_selected_dates.csv"
        )

        master.loc[
            missing_date,
            missing_cols,
        ].to_csv(
            missing_path,
            index=False,
        )

        raise RuntimeError(
            f"{int(missing_date.sum()):,} master rows have "
            "no usable U.S. TMDB type-3/type-2 theatrical date.\n"
            f"See: {missing_path}"
        )

    # ------------------------------------------------------------------
    # PRESERVE CURRENT RELEASE_YEAR BEFORE REDEFINING IT
    # ------------------------------------------------------------------

    if "release_year" in master.columns:

        if "release_year_prior" in master.columns:
            raise RuntimeError(
                "release_year_prior already exists. "
                "The release-timing patch may already have been applied."
            )

        position = (
            master.columns.get_loc("release_year")
            + 1
        )

        master.insert(
            position,
            "release_year_prior",
            pd.to_numeric(
                master["release_year"],
                errors="coerce",
            ).astype("Int64"),
        )

    # ------------------------------------------------------------------
    # BUILD REQUESTED FEATURES
    # ------------------------------------------------------------------

    dates = pd.to_datetime(
        master["release_date_us_preferred"],
        errors="raise",
    )

    # 1. Release year
    master["release_year"] = (
        dates.dt.year
        .astype("Int64")
    )

    # 2. Release month
    master["release_month"] = (
        dates.dt.month
        .astype("Int64")
    )

    # Position within calendar year.
    day_of_year = (
        dates.dt.dayofyear
        .astype(float)
    )

    # Correctly account for leap years.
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

    # 3. Cyclical sine representation
    master["release_day_of_year_sin"] = (
        np.sin(angle)
    )

    # 4. Cyclical cosine representation
    master["release_day_of_year_cos"] = (
        np.cos(angle)
    )

    # ------------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------------

    if len(master) != original_rows:
        raise RuntimeError(
            "Final row count changed unexpectedly."
        )

    if (
        master["imdb_id"].nunique()
        != original_rows
    ):
        raise RuntimeError(
            "Final master no longer has one "
            "unique IMDb ID per row."
        )

    requested_features = [
        "release_year",
        "release_month",
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]

    for col in requested_features:

        if master[col].isna().any():
            raise RuntimeError(
                f"Unexpected missing values in {col}."
            )

    if not (
        master["release_month"]
        .between(1, 12)
        .all()
    ):
        raise RuntimeError(
            "release_month contains values "
            "outside 1 through 12."
        )

    for col in [
        "release_day_of_year_sin",
        "release_day_of_year_cos",
    ]:

        if not (
            master[col]
            .between(
                -1.0000001,
                1.0000001,
            )
            .all()
        ):
            raise RuntimeError(
                f"{col} contains values outside [-1, 1]."
            )

    # ------------------------------------------------------------------
    # AUDIT DIFFERENCES FROM PREVIOUS RELEASE YEAR
    # ------------------------------------------------------------------

    if "release_year_prior" in master.columns:

        prior = master["release_year_prior"]
        selected_year = master["release_year"]

        year_changed = (
            prior.notna()
            & selected_year.notna()
            & prior.ne(selected_year)
        )

    else:

        year_changed = pd.Series(
            False,
            index=master.index,
        )

    audit_cols = [
        c
        for c in [
            "imdb_id",
            "title",
            "release_year_prior",
            "release_year",
            "release_month",
            "release_date_us_preferred",
            "release_date_basis",
            "tmdb_type3_date_count",
            "tmdb_type2_date_count",
            "release_day_of_year_sin",
            "release_day_of_year_cos",
        ]
        if c in master.columns
    ]

    differences_path = (
        report_dir
        / "release_timing_v01_year_differences.csv"
    )

    master.loc[
        year_changed,
        audit_cols,
    ].to_csv(
        differences_path,
        index=False,
    )

    selected_dates_path = (
        report_dir
        / "release_timing_v01_selected_dates.csv"
    )

    master[
        audit_cols
    ].to_csv(
        selected_dates_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # WRITE NEW PARQUET — NEVER MODIFY SOURCE IN PLACE
    # ------------------------------------------------------------------

    temp_path = output_path.with_suffix(
        ".tmp.parquet"
    )

    if temp_path.exists():
        temp_path.unlink()

    master.to_parquet(
        temp_path,
        index=False,
    )

    temp_path.replace(
        output_path
    )

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------

    basis_counts = {
        str(k): int(v)
        for k, v in (
            master["release_date_basis"]
            .value_counts(dropna=False)
            .items()
        )
    }

    summary = {
        "version": "release_timing_v0.1",

        "input_master": str(input_path),
        "input_master_sha256": sha256_file(
            input_path
        ),

        "tmdb_release_ledger": str(
            ledger_path
        ),

        "tmdb_release_ledger_sha256": sha256_file(
            ledger_path
        ),

        "output_master": str(
            output_path
        ),

        "output_master_sha256": sha256_file(
            output_path
        ),

        "rows": int(
            len(master)
        ),

        "columns_before": int(
            original_column_count
        ),

        "columns_after": int(
            len(master.columns)
        ),

        "selection_rule": (
            "Earliest U.S. TMDB type-3 theatrical "
            "date if any type-3 date exists; otherwise "
            "earliest U.S. TMDB type-2 limited theatrical date."
        ),

        "release_date_basis_counts": (
            basis_counts
        ),

        "release_year_changed_vs_prior_count": int(
            year_changed.sum()
        ),

        "requested_features": (
            requested_features
        ),

        "provenance_columns_added": [
            "release_date_us_preferred",
            "release_date_basis",
            "tmdb_type3_date_count",
            "tmdb_type2_date_count",
        ],

        "prior_release_year_preserved_as": (
            "release_year_prior"
            if "release_year_prior" in master.columns
            else None
        ),
    }

    summary_path = (
        report_dir
        / "release_timing_v01_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # CONSOLE CLOSEOUT
    # ------------------------------------------------------------------

    type3_n = basis_counts.get(
        "tmdb_us_type3_theatrical",
        0,
    )

    type2_n = basis_counts.get(
        "tmdb_us_type2_limited",
        0,
    )

    print()
    print("=" * 78)
    print("PASS — RELEASE TIMING ENRICHMENT COMPLETE")
    print("=" * 78)

    print(
        f"Rows preserved: {len(master):,}"
    )

    print(
        "Type-3 theatrical date selected: "
        f"{type3_n:,}"
    )

    print(
        "Type-2 limited fallback selected: "
        f"{type2_n:,}"
    )

    print(
        "release_year changed versus prior master: "
        f"{int(year_changed.sum()):,}"
    )

    print()

    print("Requested features present:")
    for col in requested_features:
        print(f"  {col}")

    print()

    print(
        f"Output parquet:\n  {output_path}"
    )

    print(
        f"Selected-date audit:\n  {selected_dates_path}"
    )

    print(
        f"Year-difference audit:\n  {differences_path}"
    )

    print(
        f"Summary:\n  {summary_path}"
    )


if __name__ == "__main__":
    main()
