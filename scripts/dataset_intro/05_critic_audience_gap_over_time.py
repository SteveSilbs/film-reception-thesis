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
Item 5 — Critic versus audience reception and disagreement.

Defines paired-film gap:
    signed_gap = audience_score - critic_score
    absolute_gap = abs(audience_score - critic_score)

Produces:
- annual independent critic/audience means and medians
- paired-film annual signed-gap mean/median
- paired-film annual absolute-gap mean/median
- four descriptive figures
"""

def main():
    args = parse_common_args("DMC dataset introduction: critic-audience reception gap")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/05_critic_audience_gap")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    ccol = find_col(df.columns, ["critic_score", "tomatometer_rating", "critic_rating"])
    acol = find_col(df.columns, ["audience_score", "audience_rating"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    df["_critic"] = numeric(df[ccol])
    df["_audience"] = numeric(df[acol])

    level = (
        df.groupby(year_col, observed=True)
          .agg(
              critic_n=("_critic", "count"),
              critic_mean=("_critic", "mean"),
              critic_median=("_critic", "median"),
              audience_n=("_audience", "count"),
              audience_mean=("_audience", "mean"),
              audience_median=("_audience", "median"),
          )
          .reset_index()
          .rename(columns={year_col: "release_year"})
    )

    paired = df.dropna(subset=["_critic", "_audience"]).copy()
    paired["_signed_gap"] = paired["_audience"] - paired["_critic"]
    paired["_absolute_gap"] = paired["_signed_gap"].abs()

    gap = (
        paired.groupby(year_col, observed=True)
              .agg(
                  paired_n=("_signed_gap", "count"),
                  signed_gap_mean=("_signed_gap", "mean"),
                  signed_gap_median=("_signed_gap", "median"),
                  absolute_gap_mean=("_absolute_gap", "mean"),
                  absolute_gap_median=("_absolute_gap", "median"),
              )
              .reset_index()
              .rename(columns={year_col: "release_year"})
    )
    annual = level.merge(gap, on="release_year", how="outer", validate="one_to_one").sort_values("release_year")
    annual["annual_mean_difference_unpaired"] = annual["audience_mean"] - annual["critic_mean"]
    annual["annual_median_difference_unpaired"] = annual["audience_median"] - annual["critic_median"]
    annual.to_csv(outdir / "annual_critic_audience_gap_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["critic_mean"], label="Critic mean", linewidth=1.8)
    ax.plot(annual["release_year"], annual["audience_mean"], label="Audience mean", linewidth=1.8)
    ax.set_title("Mean critic and audience reception by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("Score"); ax.set_ylim(0, 100)
    ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "critic_audience_means.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["critic_median"], label="Critic median", linewidth=1.8)
    ax.plot(annual["release_year"], annual["audience_median"], label="Audience median", linewidth=1.8)
    ax.set_title("Median critic and audience reception by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("Score"); ax.set_ylim(0, 100)
    ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "critic_audience_medians.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["signed_gap_mean"], label="Annual mean paired gap", linewidth=0.9, alpha=0.35)
    ax.plot(annual["release_year"], annual["signed_gap_median"], label="Annual median paired gap", linewidth=0.9, alpha=0.35)
    ax.plot(annual["release_year"], centered_roll(annual["signed_gap_mean"], 5), label="Mean, 5-year centered MA", linewidth=2.0)
    ax.plot(annual["release_year"], centered_roll(annual["signed_gap_median"], 5), label="Median, 5-year centered MA", linewidth=2.0)
    ax.axhline(0, linewidth=1)
    ax.set_title("Audience-minus-critic signed gap by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("Audience − critic score (points)")
    ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "signed_gap_by_year.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["absolute_gap_mean"], label="Annual mean absolute gap", linewidth=0.9, alpha=0.35)
    ax.plot(annual["release_year"], annual["absolute_gap_median"], label="Annual median absolute gap", linewidth=0.9, alpha=0.35)
    ax.plot(annual["release_year"], centered_roll(annual["absolute_gap_mean"], 5), label="Mean, 5-year centered MA", linewidth=2.0)
    ax.plot(annual["release_year"], centered_roll(annual["absolute_gap_median"], 5), label="Median, 5-year centered MA", linewidth=2.0)
    ax.set_title("Absolute critic-audience disagreement by release year")
    ax.set_xlabel("Release year"); ax.set_ylabel("|Audience − critic| (points)")
    ax.set_ylim(bottom=0); ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "absolute_gap_by_year.png", args.dpi)

    print(f"PASS — critic/audience gap analysis complete; paired films: {len(paired):,}.")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
