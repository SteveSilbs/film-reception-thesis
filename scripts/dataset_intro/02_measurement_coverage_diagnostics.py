from __future__ import annotations

import argparse
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULT_INPUT = Path("data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet")
DEFAULT_YEAR_MIN = 1970
DEFAULT_YEAR_MAX = 2023
PARTIAL_YEAR = 2023
PARTIAL_YEAR_NOTE = "2023 is partial (canonical snapshot through 2023-04-12)"

def parse_common_args(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--year-min", type=int, default=DEFAULT_YEAR_MIN)
    p.add_argument("--year-max", type=int, default=DEFAULT_YEAR_MAX)
    p.add_argument("--dpi", type=int, default=240)
    return p.parse_args()

def ensure_input(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input parquet not found: {path.resolve()}")

def find_col(columns, candidates, *, required=True):
    lookup = {str(c).casefold(): c for c in columns}
    for cand in candidates:
        if cand.casefold() in lookup:
            return lookup[cand.casefold()]
    if required:
        raise KeyError("Could not find any of: " + ", ".join(candidates))
    return None

def clean_year(df: pd.DataFrame, year_col: str, year_min: int, year_max: int) -> pd.DataFrame:
    out = df.copy()
    out[year_col] = pd.to_numeric(out[year_col], errors="coerce")
    out = out[out[year_col].between(year_min, year_max, inclusive="both")].copy()
    if out.empty:
        raise ValueError(f"No rows remain for years {year_min}-{year_max}.")
    out[year_col] = out[year_col].astype(int)
    return out

def numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def mark_partial_year(ax, year_min: int, year_max: int) -> None:
    if year_min <= PARTIAL_YEAR <= year_max:
        ax.axvline(PARTIAL_YEAR, linestyle="--", linewidth=1)
        ax.text(
            0.995, 0.02, PARTIAL_YEAR_NOTE,
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8
        )

def savefig(fig, outdir: Path, name: str, dpi: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def centered_roll(s: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return s
    return s.rolling(window, center=True, min_periods=max(2, math.ceil(window / 2))).mean()

def decade_label(year: int) -> str:
    d = (int(year) // 10) * 10
    return f"{d}s"

"""
Item 2 — Measurement-coverage diagnostics.

Produces:
- per-variable overall nonmissingness
- annual coverage for important analytic variables
- annual coverage line plot
- overall missingness horizontal bar plot

The script distinguishes generic nonmissingness from "usable MPA rating" coverage,
because legacy values such as 'unrated_or_missing' are not substantive ratings.
"""

CORE_CANDIDATES = {
    "critic_score": ["critic_score", "tomatometer_rating", "critic_rating"],
    "audience_score": ["audience_score", "audience_rating"],
    "runtime": ["runtime_minutes", "runtime", "runtime_mins"],
    "mpa_rating": [
        "mpa_rating_raw_enriched",
        "mpa_rating_harmonized",
        "mpa_rating",
        "mpaa_rating",
    ],
    "mpa_rating_group": [
        "mpa_rating_group_enriched",
        "mpa_rating_group",
        "mpaa_rating_group",
    ],
    "language": ["language", "original_language", "primary_language"],
    "distributor": ["distributor", "distributor_name", "studio"],
    "production_company_count": ["production_company_count", "production_companies_count"],
    "director_count": ["director_count", "num_directors"],
    "writer_count": ["writer_count", "num_writers"],
    "principal_cast_count": ["principal_cast_count", "cast_count", "num_principal_cast"],
}

MISSINGISH_MPA = {
    "", "missing", "unknown", "na", "n/a", "none", "null",
    "unrated_or_missing", "unrated or missing", "not available"
}

def valid_generic(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.notna()
    cleaned = s.astype("string").str.strip().str.casefold()
    return s.notna() & ~cleaned.isin({"", "nan", "none", "null", "n/a", "na", "unknown"})

def valid_mpa_raw(s: pd.Series) -> pd.Series:
    vals = s.astype("string").str.strip().str.upper()
    accepted = {"G", "M", "GP", "PG", "PG-13", "R", "X", "NC-17", "NR", "UNRATED", "NOT RATED"}
    return vals.isin(accepted)

def main():
    args = parse_common_args("DMC dataset introduction: measurement-coverage diagnostics")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/02_measurement_coverage")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    df = clean_year(df, year_col, args.year_min, args.year_max)

    located = {}
    for label, candidates in CORE_CANDIDATES.items():
        c = find_col(df.columns, candidates, required=False)
        if c is not None:
            located[label] = c

    # Genre coverage is "at least one known genre flag is positive".
    genre_cols = [c for c in df.columns if str(c).startswith("genre_")
                  and c not in {"genre_count", "genre_primary", "genre_group"}]
    coverage_flags = {}

    for label, col in located.items():
        if label == "mpa_rating":
            coverage_flags[label] = valid_mpa_raw(df[col])
        elif label == "mpa_rating_group" and "mpa_rating" not in located:
            cleaned = df[col].astype("string").str.strip().str.casefold()
            coverage_flags["mpa_rating"] = df[col].notna() & ~cleaned.isin(MISSINGISH_MPA)
        elif label != "mpa_rating_group":
            coverage_flags[label] = valid_generic(df[col])

    if "critic_score" in located and "audience_score" in located:
        coverage_flags["both_scores"] = (
            numeric(df[located["critic_score"]]).notna()
            & numeric(df[located["audience_score"]]).notna()
        )

    if genre_cols:
        genre_numeric = df[genre_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        coverage_flags["any_genre"] = genre_numeric.gt(0).any(axis=1)

    if not coverage_flags:
        raise RuntimeError("No supported analytic variables were found.")

    flags = pd.DataFrame({"release_year": df[year_col].astype(int)})
    for label, flag in coverage_flags.items():
        flags[label] = flag.astype(bool)

    overall_rows = []
    for label in [c for c in flags.columns if c != "release_year"]:
        n = int(flags[label].sum())
        overall_rows.append({
            "variable": label,
            "observed_n": n,
            "missing_n": int(len(flags) - n),
            "coverage_pct": 100.0 * n / len(flags),
            "missing_pct": 100.0 * (len(flags) - n) / len(flags),
        })
    overall = pd.DataFrame(overall_rows).sort_values("coverage_pct", ascending=False)

    annual = (
        flags.groupby("release_year", observed=True)
             .mean(numeric_only=True)
             .mul(100.0)
             .reset_index()
    )

    overall.to_csv(outdir / "overall_measurement_coverage.csv", index=False)
    annual.to_csv(outdir / "annual_measurement_coverage.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 7))
    for col in [c for c in annual.columns if c != "release_year"]:
        ax.plot(annual["release_year"], annual[col], linewidth=1.5, label=col)
    ax.set_title("Measurement coverage by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films with usable value (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "annual_measurement_coverage.png", args.dpi)

    plot_df = overall.sort_values("missing_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * len(plot_df))))
    ax.barh(plot_df["variable"], plot_df["missing_pct"])
    ax.set_title("Overall missingness of introductory analytic variables")
    ax.set_xlabel("Missing / unusable (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.2)
    savefig(fig, outdir, "overall_missingness.png", args.dpi)

    print("PASS — measurement coverage diagnostics complete.")
    print(overall.to_string(index=False))
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
