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
Item 6 — Critic-audience agreement over historical time.

Produces:
- annual Pearson and Spearman correlations (with minimum-N threshold)
- 5-year-bin correlations
- decade correlations
- full-corpus critic-vs-audience scatter (alpha transparency)
- annual-correlation plot
- 5-year-bin correlation plot

These are descriptive association measures, not tests of causality.
"""

MIN_ANNUAL_N = 30

def corr_safe(g: pd.DataFrame, method: str, min_n: int) -> float:
    if len(g) < min_n:
        return np.nan
    if g["_critic"].nunique() < 2 or g["_audience"].nunique() < 2:
        return np.nan
    if method == "pearson":
        return float(g["_critic"].corr(g["_audience"]))
    if method == "spearman":
        # Spearman correlation is Pearson correlation of within-sample ranks.
        # This avoids an unnecessary SciPy dependency.
        return float(g["_critic"].rank(method="average").corr(
            g["_audience"].rank(method="average")
        ))
    raise ValueError(f"Unsupported correlation method: {method}")

def summarize_groups(df: pd.DataFrame, group_col: str, min_n: int) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_col, observed=True):
        rows.append({
            group_col: key,
            "paired_n": len(g),
            "pearson_r": corr_safe(g, "pearson", min_n),
            "spearman_rho": corr_safe(g, "spearman", min_n),
            "critic_mean": g["_critic"].mean(),
            "audience_mean": g["_audience"].mean(),
        })
    return pd.DataFrame(rows)

def main():
    args = parse_common_args("DMC dataset introduction: critic-audience agreement over time")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/06_critic_audience_agreement")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    ccol = find_col(df.columns, ["critic_score", "tomatometer_rating", "critic_rating"])
    acol = find_col(df.columns, ["audience_score", "audience_rating"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    df["_critic"] = numeric(df[ccol])
    df["_audience"] = numeric(df[acol])
    df = df.dropna(subset=["_critic", "_audience"]).copy()

    df["release_year"] = df[year_col].astype(int)
    df["five_year_bin_start"] = ((df["release_year"] - args.year_min) // 5) * 5 + args.year_min
    df["five_year_bin"] = df["five_year_bin_start"].astype(str) + "–" + (df["five_year_bin_start"] + 4).astype(str)
    df["decade_start"] = (df["release_year"] // 10 * 10).astype(int)
    df["decade"] = df["decade_start"].astype(str) + "s"

    annual = summarize_groups(df, "release_year", MIN_ANNUAL_N).sort_values("release_year")
    five = summarize_groups(df, "five_year_bin_start", 20).sort_values("five_year_bin_start")
    five["five_year_bin"] = five["five_year_bin_start"].astype(str) + "–" + (five["five_year_bin_start"] + 4).astype(str)
    decade = summarize_groups(df, "decade_start", 20).sort_values("decade_start")
    decade["decade"] = decade["decade_start"].astype(str) + "s"

    annual.to_csv(outdir / "annual_critic_audience_correlations.csv", index=False)
    five.to_csv(outdir / "five_year_critic_audience_correlations.csv", index=False)
    decade.to_csv(outdir / "decade_critic_audience_correlations.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["pearson_r"], linewidth=1.6, label="Pearson r")
    ax.plot(annual["release_year"], annual["spearman_rho"], linewidth=1.6, label="Spearman ρ")
    ax.axhline(0, linewidth=1)
    ax.set_title(f"Critic-audience agreement by release year (years with N ≥ {MIN_ANNUAL_N})")
    ax.set_xlabel("Release year"); ax.set_ylabel("Correlation")
    ax.set_ylim(-1, 1); ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "annual_critic_audience_correlation.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(five))
    ax.plot(x, five["pearson_r"], marker="o", linewidth=1.6, label="Pearson r")
    ax.plot(x, five["spearman_rho"], marker="o", linewidth=1.6, label="Spearman ρ")
    ax.set_xticks(x); ax.set_xticklabels(five["five_year_bin"], rotation=45, ha="right")
    ax.axhline(0, linewidth=1)
    ax.set_title("Critic-audience agreement by five-year release cohort")
    ax.set_xlabel("Release cohort"); ax.set_ylabel("Correlation")
    ax.set_ylim(-1, 1); ax.grid(alpha=0.2); ax.legend(frameon=False)
    savefig(fig, outdir, "five_year_critic_audience_correlation.png", args.dpi)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(df["_critic"], df["_audience"], s=9, alpha=0.16)
    ax.plot([0, 100], [0, 100], linestyle="--", linewidth=1)
    ax.set_title("Critic versus audience scores")
    ax.set_xlabel("Critic score"); ax.set_ylabel("Audience score")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=0.15)
    savefig(fig, outdir, "critic_vs_audience_scatter.png", args.dpi)

    print("PASS — critic/audience agreement analysis complete.")
    print(decade.to_string(index=False))
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
