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
Item 7 — Reception distributions beyond central tendency.

For critic and audience scores separately, computes annual:
N, mean, SD, P10, P25, median, P75, P90, IQR.

Produces:
- critic percentile ribbons
- audience percentile ribbons
- annual SD comparison
- annual IQR comparison
- decade-level distribution summary table

This is descriptive distributional analysis.
"""

def summarize_score(df: pd.DataFrame, year_col: str, score_col: str, prefix: str) -> pd.DataFrame:
    work = pd.DataFrame({
        "release_year": df[year_col].astype(int),
        "score": numeric(df[score_col]),
    }).dropna(subset=["score"])
    rows = []
    for year, g in work.groupby("release_year", observed=True):
        s = g["score"]
        rows.append({
            "release_year": year,
            f"{prefix}_n": len(s),
            f"{prefix}_mean": s.mean(),
            f"{prefix}_sd": s.std(ddof=1),
            f"{prefix}_p10": s.quantile(.10),
            f"{prefix}_p25": s.quantile(.25),
            f"{prefix}_median": s.median(),
            f"{prefix}_p75": s.quantile(.75),
            f"{prefix}_p90": s.quantile(.90),
            f"{prefix}_iqr": s.quantile(.75) - s.quantile(.25),
        })
    return pd.DataFrame(rows)

def main():
    args = parse_common_args("DMC dataset introduction: reception distributions and dispersion")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/07_reception_distributions")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    ccol = find_col(df.columns, ["critic_score", "tomatometer_rating", "critic_rating"])
    acol = find_col(df.columns, ["audience_score", "audience_rating"])
    df = clean_year(df, year_col, args.year_min, args.year_max)

    c = summarize_score(df, year_col, ccol, "critic")
    a = summarize_score(df, year_col, acol, "audience")
    annual = c.merge(a, on="release_year", how="outer", validate="one_to_one").sort_values("release_year")
    annual.to_csv(outdir / "annual_reception_distribution_summary.csv", index=False)

    for prefix, label in [("critic", "Critic"), ("audience", "Audience")]:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.fill_between(annual["release_year"], annual[f"{prefix}_p10"], annual[f"{prefix}_p90"], alpha=0.15, label="10th–90th percentile")
        ax.fill_between(annual["release_year"], annual[f"{prefix}_p25"], annual[f"{prefix}_p75"], alpha=0.25, label="25th–75th percentile")
        ax.plot(annual["release_year"], annual[f"{prefix}_median"], linewidth=1.8, label="Median")
        ax.set_title(f"{label} reception distribution by release year")
        ax.set_xlabel("Release year"); ax.set_ylabel(f"{label} score")
        ax.set_ylim(0, 100); ax.grid(alpha=0.2); ax.legend(frameon=False)
        mark_partial_year(ax, args.year_min, args.year_max)
        savefig(fig, outdir, f"{prefix}_percentile_ribbons.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["critic_sd"], linewidth=1.7, label="Critic SD")
    ax.plot(annual["release_year"], annual["audience_sd"], linewidth=1.7, label="Audience SD")
    ax.set_title("Reception-score dispersion: annual standard deviation")
    ax.set_xlabel("Release year"); ax.set_ylabel("Standard deviation (score points)")
    ax.set_ylim(bottom=0); ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "annual_score_standard_deviation.png", args.dpi)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["critic_iqr"], linewidth=1.7, label="Critic IQR")
    ax.plot(annual["release_year"], annual["audience_iqr"], linewidth=1.7, label="Audience IQR")
    ax.set_title("Reception-score dispersion: annual interquartile range")
    ax.set_xlabel("Release year"); ax.set_ylabel("IQR (score points)")
    ax.set_ylim(bottom=0); ax.grid(alpha=0.2); ax.legend(frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "annual_score_iqr.png", args.dpi)

    work = df[[year_col, ccol, acol]].copy()
    work["decade_start"] = (work[year_col].astype(int) // 10 * 10).astype(int)
    decade_rows = []
    for decade, g in work.groupby("decade_start", observed=True):
        row = {"decade_start": decade, "decade": f"{decade}s"}
        for col, prefix in [(ccol, "critic"), (acol, "audience")]:
            s = numeric(g[col]).dropna()
            row.update({
                f"{prefix}_n": len(s),
                f"{prefix}_mean": s.mean(),
                f"{prefix}_median": s.median(),
                f"{prefix}_sd": s.std(ddof=1),
                f"{prefix}_iqr": s.quantile(.75) - s.quantile(.25),
            })
        decade_rows.append(row)
    pd.DataFrame(decade_rows).to_csv(outdir / "decade_reception_distribution_summary.csv", index=False)

    print("PASS — reception distribution / dispersion analysis complete.")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
