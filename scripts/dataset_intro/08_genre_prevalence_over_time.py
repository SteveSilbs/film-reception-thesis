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
Item 8 — Multi-label genre prevalence over time.

Primary definition:
    prevalence(g,t) = 100 * films in year t carrying genre g / all films in year t

A film with multiple labels contributes 1 to EACH applicable genre. Therefore
genre percentages within a year are intentionally non-mutually-exclusive and
need not sum to 100%.

Produces raw annual prevalence/count tables, smoothed major-genre lines,
small multiples, and heatmap.
"""

TOP_N = 12
SMALL_MULTIPLES_N = 16
ROLLING_WINDOW = 5

EXCLUDE_GENRE_FIELDS = {"genre_count", "genre_primary", "genre_group"}

def genre_cols_from(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if str(c).startswith("genre_") and c not in EXCLUDE_GENRE_FIELDS]
    valid = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        vals = set(x.dropna().unique().tolist())
        if vals.issubset({0, 1, 0.0, 1.0}):
            valid.append(c)
    return valid

def pretty(c: str) -> str:
    s = c.removeprefix("genre_").replace("_", " ")
    return {"sci fi":"Sci-Fi", "kids family":"Kids & family", "lgbtq":"LGBTQ"}.get(s, s.title())

def main():
    args = parse_common_args("DMC dataset introduction: multi-label genre prevalence over time")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/08_genre_prevalence")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    gcols = genre_cols_from(df)
    if not gcols:
        raise KeyError("No binary genre_* indicator columns were detected.")

    g = df[gcols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    years = df[year_col].astype(int)
    counts = pd.concat([years.rename("release_year"), g], axis=1).groupby("release_year", observed=True)[gcols].sum()
    denom = years.value_counts().sort_index().rename("total_films")
    prev = counts.div(denom, axis=0).mul(100.0)

    long = counts.stack().rename("genre_film_count").reset_index()
    long = long.rename(columns={"level_1": "genre_column"})
    long["total_films"] = long["release_year"].map(denom)
    if long["total_films"].isna().any():
        raise RuntimeError("Missing annual denominator while constructing genre prevalence.")
    long["genre_prevalence_pct"] = (
        100.0 * long["genre_film_count"] / long["total_films"]
    )
    long["genre"] = long["genre_column"].map(pretty)
    long.to_csv(outdir / "annual_genre_prevalence_long.csv", index=False)
    counts.reset_index().to_csv(outdir / "annual_genre_counts_wide.csv", index=False)
    prev.reset_index().to_csv(outdir / "annual_genre_prevalence_wide.csv", index=False)

    overall = pd.DataFrame({
        "genre_column": gcols,
        "genre_film_count": [int(g[c].sum()) for c in gcols],
        "genre_prevalence_pct": [100.0 * g[c].mean() for c in gcols],
    }).sort_values("genre_prevalence_pct", ascending=False)
    overall["genre"] = overall["genre_column"].map(pretty)
    overall.to_csv(outdir / "overall_genre_prevalence.csv", index=False)

    top = overall.head(TOP_N)["genre_column"].tolist()
    fig, ax = plt.subplots(figsize=(14, 8))
    for c in top:
        s = prev[c].sort_index()
        ax.plot(s.index, centered_roll(s, ROLLING_WINDOW), linewidth=1.6, label=pretty(c))
    ax.set_title(f"Genre prevalence over time ({ROLLING_WINDOW}-year centered moving average)")
    ax.set_xlabel("Release year"); ax.set_ylabel("Films carrying genre label (%)")
    ax.set_ylim(bottom=0); ax.grid(alpha=0.2)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    mark_partial_year(ax, args.year_min, args.year_max)
    savefig(fig, outdir, "genre_prevalence_smoothed.png", args.dpi)

    top_small = overall.head(SMALL_MULTIPLES_N)["genre_column"].tolist()
    ncols = 4; nrows = math.ceil(len(top_small)/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.2*nrows), sharex=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, c in zip(axes, top_small):
        s = prev[c].sort_index()
        ax.plot(s.index, s.values, linewidth=.8, alpha=.4)
        ax.plot(s.index, centered_roll(s, ROLLING_WINDOW), linewidth=1.5)
        ax.set_title(pretty(c)); ax.set_ylabel("%"); ax.grid(alpha=.15)
        mark_partial_year(ax, args.year_min, args.year_max)
    for ax in axes[len(top_small):]: ax.axis("off")
    fig.suptitle("Genre prevalence: raw annual values and smoothed trends", y=1.01)
    savefig(fig, outdir, "genre_prevalence_small_multiples.png", args.dpi)

    heat_cols = top_small
    heat = prev[heat_cols].T
    fig, ax = plt.subplots(figsize=(15, 8))
    im = ax.imshow(heat.to_numpy(), aspect="auto", interpolation="nearest")
    ax.set_yticks(np.arange(len(heat_cols)))
    ax.set_yticklabels([pretty(c) for c in heat_cols])
    year_vals = heat.columns.to_numpy()
    tick_idx = [i for i, y in enumerate(year_vals) if y % 5 == 0 or y in {year_vals[0], year_vals[-1]}]
    ax.set_xticks(tick_idx); ax.set_xticklabels([year_vals[i] for i in tick_idx], rotation=45, ha="right")
    ax.set_title("Annual genre prevalence heatmap")
    ax.set_xlabel("Release year")
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Genre prevalence (%)")
    savefig(fig, outdir, "genre_prevalence_heatmap.png", args.dpi)

    print(f"PASS — genre prevalence complete; detected {len(gcols)} binary genre indicators.")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
