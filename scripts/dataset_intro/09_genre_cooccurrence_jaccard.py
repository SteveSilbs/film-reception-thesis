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
Item 9 — Genre co-occurrence and Jaccard similarity.

For each pair of multi-label genre indicators A and B:
    intersection = films carrying both A and B
    union        = films carrying A or B
    J(A,B)       = intersection / union

Produces:
- pairwise count and Jaccard table
- overall Jaccard heatmap
- top pairwise Jaccard bar chart
- decade-level pairwise Jaccard table

Minimum-support rules prevent tiny rare-genre pairs from dominating rankings.
"""

MIN_INTERSECTION = 25
TOP_PAIRS = 20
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

def pretty(c: str) -> str:
    s = c.removeprefix("genre_").replace("_", " ")
    return {"sci fi":"Sci-Fi","kids family":"Kids & family","lgbtq":"LGBTQ"}.get(s, s.title())

def pair_table(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = list(g.columns)
    for i, a in enumerate(cols):
        A = g[a].astype(bool)
        for b in cols[i+1:]:
            B = g[b].astype(bool)
            inter = int((A & B).sum())
            union = int((A | B).sum())
            rows.append({
                "genre_a": a,
                "genre_b": b,
                "genre_a_label": pretty(a),
                "genre_b_label": pretty(b),
                "a_count": int(A.sum()),
                "b_count": int(B.sum()),
                "intersection_count": inter,
                "union_count": union,
                "jaccard": inter / union if union else np.nan,
                "p_b_given_a": inter / int(A.sum()) if A.sum() else np.nan,
                "p_a_given_b": inter / int(B.sum()) if B.sum() else np.nan,
            })
    return pd.DataFrame(rows)

def main():
    args = parse_common_args("DMC dataset introduction: genre co-occurrence / Jaccard similarity")
    ensure_input(args.input)
    outdir = args.outdir or Path("reports/dataset_intro/09_genre_cooccurrence")
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    year_col = find_col(df.columns, ["release_year", "year"])
    df = clean_year(df, year_col, args.year_min, args.year_max)
    gcols = genre_cols_from(df)
    if len(gcols) < 2:
        raise KeyError("Fewer than two binary genre indicators were detected.")
    g = df[gcols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    pairs = pair_table(g).sort_values(["jaccard","intersection_count"], ascending=False)
    pairs.to_csv(outdir / "genre_pairwise_cooccurrence_jaccard.csv", index=False)

    # Full symmetric Jaccard matrix
    mat = pd.DataFrame(np.eye(len(gcols)), index=gcols, columns=gcols, dtype=float)
    for _, r in pairs.iterrows():
        mat.loc[r["genre_a"], r["genre_b"]] = r["jaccard"]
        mat.loc[r["genre_b"], r["genre_a"]] = r["jaccard"]
    mat.rename(index=pretty, columns=pretty).to_csv(outdir / "genre_jaccard_matrix.csv")

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(mat.to_numpy(), vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    labels = [pretty(c) for c in gcols]
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, rotation=90)
    ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels)
    ax.set_title("Genre co-occurrence similarity (Jaccard index)")
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("Jaccard similarity")
    savefig(fig, outdir, "genre_jaccard_heatmap.png", args.dpi)

    ranked = pairs[pairs["intersection_count"] >= MIN_INTERSECTION].head(TOP_PAIRS).copy()
    ranked["pair"] = ranked["genre_a_label"] + " + " + ranked["genre_b_label"]
    ranked = ranked.sort_values("jaccard")
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(ranked["pair"], ranked["jaccard"])
    ax.set_title(f"Strongest genre co-occurrences (intersection N ≥ {MIN_INTERSECTION})")
    ax.set_xlabel("Jaccard similarity")
    ax.set_xlim(0, max(.01, min(1, ranked["jaccard"].max()*1.1 if len(ranked) else 1)))
    ax.grid(axis="x", alpha=0.2)
    savefig(fig, outdir, "top_genre_jaccard_pairs.png", args.dpi)

    # Decade-specific pair table.
    decade_frames = []
    for decade, idx in ((df[year_col] // 10 * 10).astype(int)).groupby((df[year_col] // 10 * 10).astype(int)).groups.items():
        pg = pair_table(g.loc[idx])
        pg.insert(0, "decade_start", int(decade))
        pg.insert(1, "decade", f"{int(decade)}s")
        decade_frames.append(pg)
    decade_pairs = pd.concat(decade_frames, ignore_index=True) if decade_frames else pd.DataFrame()
    decade_pairs.to_csv(outdir / "genre_pairwise_jaccard_by_decade.csv", index=False)

    print("PASS — genre co-occurrence / Jaccard analysis complete.")
    print(f"Pairs evaluated: {len(pairs):,}")
    print(f"Outputs: {outdir}")

if __name__ == "__main__":
    main()
