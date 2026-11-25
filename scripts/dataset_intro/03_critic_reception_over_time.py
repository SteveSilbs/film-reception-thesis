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
Item 3 — Critic reception through time.

Produces annual N, mean, median, SD, quartiles and selected percentiles, plus:
- mean/median trend plot
- percentile-ribbon plot
- decade-level boxplot
"""

def main():
    args = parse_common_args("DMC dataset introduction: critic reception through time")
    p = argparse.ArgumentParser(add_help=False)
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/03_critic_reception")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    score_col = find_col(df.columns, ["critic_score", "tomatometer_rating", "critic_rating"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    df["_score"] = numeric(df[score_col])

    def q(x, p): return x.quantile(p)
    annual = (
        df.groupby(year_col, observed=True)["_score"]
          .agg(
              n="count", mean="mean", median="median", sd="std",
              p10=lambda x: q(x, .10), p25=lambda x: q(x, .25),
              p75=lambda x: q(x, .75), p90=lambda x: q(x, .90)
          )
          .reset_index()
          .rename(columns={year_col: "release_year"})
    )
    annual.to_csv(outdir / "annual_critic_reception.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["mean"], linewidth=0.9, alpha=0.35, label="Annual mean")
    ax.plot(annual["release_year"], annual["median"], linewidth=0.9, alpha=0.35, label="Annual median")
    ax.plot(annual["release_year"], centered_roll(annual["mean"], 5), linewidth=2.0, label="Mean, 5-year centered MA")
    ax.plot(annual["release_year"], centered_roll(annual["median"], 5), linewidth=2.0, label="Median, 5-year centered MA")
    ax.set_title("Critic reception by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Critic score")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "critic_mean_median_by_year.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(annual["release_year"], annual["p10"], annual["p90"], alpha=0.15, label="10th–90th percentile")
    ax.fill_between(annual["release_year"], annual["p25"], annual["p75"], alpha=0.25, label="25th–75th percentile")
    ax.plot(annual["release_year"], annual["median"], linewidth=1.8, label="Median")
    ax.set_title("Critic-score distribution through time")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Critic score")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "critic_percentile_ribbons.png", args.dpi)

    work = df.dropna(subset=["_score"]).copy()
    work["_decade"] = (work[year_col] // 10 * 10).astype(int)
    decades = sorted(work["_decade"].unique())
    arrays = [work.loc[work["_decade"].eq(d), "_score"].to_numpy() for d in decades]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(arrays, labels=[f"{d}s" for d in decades], showfliers=False)
    ax.set_title("Critic-score distribution by decade")
    ax.set_xlabel("Release decade")
    ax.set_ylabel("Critic score")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.2)
    savefig(fig, outdir, "critic_boxplot_by_decade.png", args.dpi)

    print("PASS — critic reception over time complete.")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
