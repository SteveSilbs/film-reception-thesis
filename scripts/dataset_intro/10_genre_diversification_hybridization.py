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
Item 10 — Genre diversification / hybridization over time.

Operationalizes hybridization descriptively as the number of genre labels
attached to each film.

Produces:
- annual mean, median, quartiles of genre-label count
- annual percentages with 0, 1, 2, 3, and 4+ labels
- mean/median trend plot
- 100% stacked category plot
- decade summary
- annual multi-label prevalence (>1 label) plot

This measures taxonomy breadth/hybridization in the source data; it should not
be interpreted automatically as an intrinsic artistic property of the films.
"""

EXCLUDE_GENRE_FIELDS = {"genre_count", "genre_primary", "genre_group"}

def genre_cols_from(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("genre_") and c not in EXCLUDE_GENRE_FIELDS]
    valid = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        vals = set(x.dropna().unique().tolist())
        if vals.issubset({0,1,0.0,1.0}):
            valid.append(c)
    return valid

def category(n: int) -> str:
    if n <= 0: return "0 labels"
    if n == 1: return "1 label"
    if n == 2: return "2 labels"
    if n == 3: return "3 labels"
    return "4+ labels"

def main():
    args = parse_common_args("DMC dataset introduction: genre diversification / hybridization over time")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/10_genre_hybridization")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    gcols = genre_cols_from(df)
    if not gcols:
        raise KeyError("No binary genre_* indicators were detected.")

    g = df[gcols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    work = pd.DataFrame({
        "release_year": df[year_col].astype(int),
        "genre_label_count": g.sum(axis=1).astype(int),
    })
    work["label_count_category"] = work["genre_label_count"].map(category)
    work["multi_label"] = work["genre_label_count"].gt(1)

    rows = []
    for year, gy in work.groupby("release_year", observed=True):
        s = gy["genre_label_count"]
        vc = gy["label_count_category"].value_counts()
        n = len(gy)
        rows.append({
            "release_year": year,
            "film_count": n,
            "mean_genre_labels": s.mean(),
            "median_genre_labels": s.median(),
            "p25_genre_labels": s.quantile(.25),
            "p75_genre_labels": s.quantile(.75),
            "pct_zero_labels": 100.0 * vc.get("0 labels", 0) / n,
            "pct_one_label": 100.0 * vc.get("1 label", 0) / n,
            "pct_two_labels": 100.0 * vc.get("2 labels", 0) / n,
            "pct_three_labels": 100.0 * vc.get("3 labels", 0) / n,
            "pct_fourplus_labels": 100.0 * vc.get("4+ labels", 0) / n,
            "pct_multilabel": 100.0 * gy["multi_label"].mean(),
        })
    annual = pd.DataFrame(rows).sort_values("release_year")
    annual.to_csv(outdir / "annual_genre_label_count_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["mean_genre_labels"], linewidth=1.8, label="Mean")
    ax.plot(annual["release_year"], annual["median_genre_labels"], linewidth=1.8, label="Median")
    ax.fill_between(annual["release_year"], annual["p25_genre_labels"], annual["p75_genre_labels"], alpha=0.18, label="25th–75th percentile")
    ax.set_title("Number of genre labels per film by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("Genre labels per film")
    ax.set_ylim(bottom=0); ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "genre_labels_per_film_over_time.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["pct_multilabel"], linewidth=1.8)
    ax.set_title("Prevalence of multi-labeled films over time")
    ax.set_xlabel("Release year"); ax.set_ylabel("Films with >1 genre label (%)")
    ax.set_ylim(0, 100); ax.grid(alpha=0.2)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "multilabel_prevalence_over_time.png", args.dpi)

    stack_cols = ["pct_zero_labels","pct_one_label","pct_two_labels","pct_three_labels","pct_fourplus_labels"]
    labels = ["0 labels","1 label","2 labels","3 labels","4+ labels"]
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.stackplot(annual["release_year"], *[annual[c].to_numpy() for c in stack_cols], labels=labels)
    ax.set_title("Distribution of genre-label counts by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("Films in year (%)")
    ax.set_ylim(0,100); ax.legend(bbox_to_anchor=(1.02,1), loc="upper left", frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "genre_label_count_composition.png", args.dpi)

    work["decade_start"] = (work["release_year"] // 10 * 10).astype(int)
    decade = (
        work.groupby("decade_start", observed=True)
            .agg(
                films=("genre_label_count","size"),
                mean_genre_labels=("genre_label_count","mean"),
                median_genre_labels=("genre_label_count","median"),
                pct_multilabel=("multi_label","mean"),
            )
            .reset_index()
    )
    decade["pct_multilabel"] *= 100.0
    decade["decade"] = decade["decade_start"].astype(str) + "s"
    decade.to_csv(outdir / "decade_genre_hybridization_summary.csv", index=False)

    print("PASS — genre diversification / hybridization analysis complete.")
    print(f"Detected genre indicators: {len(gcols)}")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
