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
Item 1 — Corpus size and temporal coverage.

Produces:
- annual film counts
- decade counts
- descriptive corpus summary
- annual-count line plot
- decade-count bar plot

Descriptive only. 2023 is flagged as partial.
"""

def main():
    args = parse_common_args("DMC dataset introduction: corpus size and temporal coverage")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/01_corpus_size_temporal_coverage")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    imdb_col = find_col(df.columns, ["imdb_id", "tconst", "imdb_title_id"], required=False)
    df = clean_year(df, year_col, args.year_min, args.year_max)

    annual = (
        df.groupby(year_col, observed=True)
          .size()
          .rename("film_count")
          .reset_index()
          .rename(columns={year_col: "release_year"})
          .sort_values("release_year")
    )
    all_years = pd.DataFrame({"release_year": range(args.year_min, args.year_max + 1)})
    annual = all_years.merge(annual, on="release_year", how="left")
    annual["film_count"] = annual["film_count"].fillna(0).astype(int)
    annual["is_partial_year"] = annual["release_year"].eq(PARTIAL_YEAR)

    df["_decade"] = (df[year_col] // 10 * 10).astype(int)
    decade = (
        df.groupby("_decade", observed=True)
          .size()
          .rename("film_count")
          .reset_index()
          .rename(columns={"_decade": "decade_start"})
    )
    decade["decade"] = decade["decade_start"].map(lambda x: f"{x}s")
    decade["share_of_corpus_pct"] = 100.0 * decade["film_count"] / len(df)

    unique_ids = int(df[imdb_col].nunique(dropna=True)) if imdb_col else None
    complete_years = annual.loc[~annual["is_partial_year"], "film_count"]
    summary = pd.DataFrame([{
        "input_file": str(args.input),
        "rows_in_period": int(len(df)),
        "unique_imdb_ids": unique_ids,
        "first_release_year": int(df[year_col].min()),
        "last_release_year": int(df[year_col].max()),
        "number_of_release_years_observed": int(df[year_col].nunique()),
        "median_films_per_complete_year": float(complete_years.median()),
        "mean_films_per_complete_year": float(complete_years.mean()),
        "min_films_complete_year": int(complete_years.min()),
        "max_films_complete_year": int(complete_years.max()),
        "partial_year_flag": PARTIAL_YEAR_NOTE,
    }])

    annual.to_csv(outdir / "annual_film_counts.csv", index=False)
    decade.to_csv(outdir / "decade_film_counts.csv", index=False)
    summary.to_csv(outdir / "corpus_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["film_count"], linewidth=1.8)
    ax.set_title("Qualifying U.S.-theatrical films by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Film count")
    ax.grid(alpha=0.25)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "annual_film_counts.png", args.dpi)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(decade["decade"], decade["film_count"])
    ax.set_title("Corpus composition by decade")
    ax.set_xlabel("Release decade")
    ax.set_ylabel("Film count")
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, outdir, "decade_film_counts.png", args.dpi)

    print("PASS — corpus size / temporal coverage complete.")
    print(summary.to_string(index=False))
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
