"""
DMC Film Reception Thesis
PRIMARY GENRE MODEL: annual multi-label genre prevalence

Academic definition
-------------------
For genre g in release year t:

    genre_count[g,t] =
        sum_i I(film i released in t carries genre g)

    genre_prevalence_pct[g,t] =
        100 * genre_count[g,t] / total_films[t]

A multi-labeled film contributes 1 to EACH applicable genre.
Therefore genre percentages within a year are intentionally non-mutually-exclusive
and may sum to more than 100%.

This script treats multi-label prevalence as the PRIMARY genre analysis.
It does not manufacture a single "primary genre."

Outputs
-------
1. Long-form annual genre count/prevalence table for every detected genre
2. Wide annual count table
3. Wide annual prevalence table
4. Overall genre prevalence table
5. Annual film denominator table
6. Main prevalence figure for the most common genres
7. Raw annual prevalence figure for the most common genres
8. Absolute annual genre-count figure for the most common genres
9. Small-multiples prevalence figure
10. Genre-by-year prevalence heatmap
11. Audit JSON documenting the exact denominator and multi-label rule

Notes
-----
- 2023 is a partial year in the canonical April 12, 2023 snapshot.
- Rolling means are display aids only; raw annual values are preserved in tables.
- All results are descriptive and noncausal.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

DATA_PATH = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet"
)

OUT_TABLE_DIR = Path("reports/dataset_overview/genre_primary")
OUT_FIG_DIR = Path("reports/figures/dataset_overview/genre_primary")

YEAR_MIN = 1970
YEAR_MAX = 2023
PARTIAL_YEAR = 2023

# Main display settings.
TOP_N_GENRES = 12
ROLLING_WINDOW = 5

# Small-multiples can comfortably show a few more genres.
SMALL_MULTIPLES_N = 16

KNOWN_GENRE_COLUMNS = [
    "genre_action",
    "genre_adventure",
    "genre_animation",
    "genre_anime",
    "genre_biography",
    "genre_comedy",
    "genre_crime",
    "genre_documentary",
    "genre_drama",
    "genre_fantasy",
    "genre_history",
    "genre_holiday",
    "genre_horror",
    "genre_kids_family",
    "genre_lgbtq",
    "genre_music",
    "genre_musical",
    "genre_mystery_thriller",
    "genre_romance",
    "genre_sci_fi",
    "genre_sports",
    "genre_sports_fitness",
    "genre_war",
    "genre_western",
]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def pretty_genre(column: str) -> str:
    label = column.removeprefix("genre_").replace("_", " ")
    replacements = {
        "sci fi": "Sci-Fi",
        "kids family": "Kids & family",
        "lgbtq": "LGBTQ",
    }
    return replacements.get(label, label.title())


def ensure_dirs() -> None:
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)


def savefig(fig, filename: str) -> None:
    path = OUT_FIG_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figure: {path}")


def mark_partial_year(ax) -> None:
    if YEAR_MIN <= PARTIAL_YEAR <= YEAR_MAX:
        ax.axvline(PARTIAL_YEAR, linestyle="--", linewidth=1)
        ax.text(
            0.995,
            0.02,
            "2023 partial: source snapshot through Apr. 12",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )


def rolling_mean(s: pd.Series) -> pd.Series:
    return s.rolling(
        ROLLING_WINDOW,
        center=True,
        min_periods=max(2, ROLLING_WINDOW // 2 + 1),
    ).mean()


def load_primary_genre_data() -> tuple[pd.DataFrame, list[str]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Canonical dataset not found:\n  {DATA_PATH.resolve()}"
        )

    # Schema inspection.
    schema = pd.read_parquet(DATA_PATH)

    if "release_year" not in schema.columns:
        raise KeyError("release_year is missing from canonical dataset.")

    genre_cols = [c for c in KNOWN_GENRE_COLUMNS if c in schema.columns]

    # Fail-safe dynamic discovery if naming changes.
    if not genre_cols:
        genre_cols = [
            c
            for c in schema.columns
            if c.startswith("genre_")
            and not c.startswith("genre_count")
            and c not in {"genre_primary", "genre_group"}
        ]

    if not genre_cols:
        raise KeyError("No genre indicator columns were detected.")

    df = schema[["release_year", *genre_cols]].copy()
    df["release_year"] = pd.to_numeric(
        df["release_year"], errors="coerce"
    ).astype("Int64")

    df = df[
        df["release_year"].between(YEAR_MIN, YEAR_MAX, inclusive="both")
    ].copy()

    # After filtering out missing/out-of-range years, convert away from pandas'
    # nullable Int64 extension dtype. This avoids an internal merge/indexer bug
    # seen in some pandas versions when nullable integer keys are used in melt/
    # merge workflows.
    if df["release_year"].isna().any():
        raise RuntimeError("Missing release_year remained after year filtering.")
    df["release_year"] = df["release_year"].astype("int64")

    for col in genre_cols:
        vals = pd.to_numeric(df[col], errors="coerce")

        # Missing binary tags are conservatively treated as 0 only if the observed
        # nonmissing values are valid binary indicators.
        observed = set(vals.dropna().unique().tolist())
        if not observed.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(
                f"{col} is not a binary indicator. Observed values include: "
                f"{sorted(observed)[:10]}"
            )
        df[col] = vals.fillna(0).astype(int)

    return df, genre_cols


# ---------------------------------------------------------------------------
# PRIMARY ESTIMAND TABLES
# ---------------------------------------------------------------------------

def build_annual_tables(
    df: pd.DataFrame,
    genre_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    denominators = (
        df.groupby("release_year", observed=True)
        .size()
        .rename("total_films")
        .reset_index()
    )

    counts_wide = (
        df.groupby("release_year", observed=True)[genre_cols]
        .sum()
        .astype(int)
        .reset_index()
    )

    prevalence_wide = counts_wide.merge(
        denominators,
        on="release_year",
        validate="one_to_one",
    )

    for col in genre_cols:
        prevalence_wide[col] = (
            100.0 * prevalence_wide[col] / prevalence_wide["total_films"]
        )

    # Build the long-form table directly from annual counts, then calculate
    # prevalence from the year denominator. This deliberately avoids a pandas
    # merge between two melted frames; some pandas builds can raise an internal
    # UnboundLocalError when merging nullable integer extension keys.
    long = counts_wide.melt(
        id_vars="release_year",
        value_vars=genre_cols,
        var_name="genre_column",
        value_name="genre_film_count",
    )

    long = long.merge(
        denominators,
        on="release_year",
        how="left",
        validate="many_to_one",
    )

    if long["total_films"].isna().any():
        raise RuntimeError("Missing annual denominator after genre-table construction.")

    long["genre_prevalence_pct"] = (
        100.0
        * pd.to_numeric(long["genre_film_count"], errors="raise")
        / pd.to_numeric(long["total_films"], errors="raise")
    )
    long["genre"] = long["genre_column"].map(pretty_genre)
    long["multi_label_definition"] = (
        "film contributes 1 to every applicable genre"
    )

    # Overall film-weighted prevalence across the whole corpus.
    overall = pd.DataFrame(
        {
            "genre_column": genre_cols,
            "genre_film_count": [int(df[c].sum()) for c in genre_cols],
        }
    )
    overall["total_films"] = len(df)
    overall["genre_prevalence_pct"] = (
        100.0 * overall["genre_film_count"] / overall["total_films"]
    )
    overall["genre"] = overall["genre_column"].map(pretty_genre)
    overall = overall.sort_values(
        "genre_prevalence_pct", ascending=False
    ).reset_index(drop=True)

    return long, counts_wide, prevalence_wide, overall


# ---------------------------------------------------------------------------
# FIGURES
# ---------------------------------------------------------------------------

def plot_smoothed_prevalence(
    long: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    top = overall.head(TOP_N_GENRES)["genre_column"].tolist()

    fig, ax = plt.subplots(figsize=(14, 8))

    for col in top:
        g = long[long["genre_column"] == col].sort_values("release_year")
        ax.plot(
            g["release_year"],
            rolling_mean(g["genre_prevalence_pct"]),
            linewidth=1.8,
            label=pretty_genre(col),
        )

    ax.set_title(
        f"Annual genre prevalence in the DMC theatrical corpus\n"
        f"{ROLLING_WINDOW}-year centered moving average; multi-label classification"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films carrying genre label (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(
        title="Genre",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    mark_partial_year(ax)
    savefig(fig, "01_primary_genre_prevalence_smoothed.png")


def plot_raw_prevalence(
    long: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    top = overall.head(TOP_N_GENRES)["genre_column"].tolist()

    fig, ax = plt.subplots(figsize=(14, 8))

    for col in top:
        g = long[long["genre_column"] == col].sort_values("release_year")
        ax.plot(
            g["release_year"],
            g["genre_prevalence_pct"],
            linewidth=1.1,
            alpha=0.8,
            label=pretty_genre(col),
        )

    ax.set_title(
        "Raw annual genre prevalence\n"
        "Multi-label classifications; percentages need not sum to 100%"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films carrying genre label (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(
        title="Genre",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    mark_partial_year(ax)
    savefig(fig, "02_primary_genre_prevalence_raw_annual.png")


def plot_counts(
    long: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    top = overall.head(TOP_N_GENRES)["genre_column"].tolist()

    fig, ax = plt.subplots(figsize=(14, 8))

    for col in top:
        g = long[long["genre_column"] == col].sort_values("release_year")
        ax.plot(
            g["release_year"],
            g["genre_film_count"],
            linewidth=1.5,
            label=pretty_genre(col),
        )

    ax.set_title(
        "Number of films carrying each genre label by release year"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Genre-tagged films")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(
        title="Genre",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    mark_partial_year(ax)
    savefig(fig, "03_genre_counts_by_year.png")


def plot_small_multiples(
    long: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    top = overall.head(SMALL_MULTIPLES_N)["genre_column"].tolist()

    ncols = 4
    nrows = int(np.ceil(len(top) / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(16, 3.3 * nrows),
        sharex=True,
    )
    axes = np.asarray(axes).reshape(-1)

    for ax, col in zip(axes, top):
        g = long[long["genre_column"] == col].sort_values("release_year")
        ax.plot(
            g["release_year"],
            g["genre_prevalence_pct"],
            linewidth=0.8,
            alpha=0.45,
        )
        ax.plot(
            g["release_year"],
            rolling_mean(g["genre_prevalence_pct"]),
            linewidth=1.8,
        )
        ax.set_title(pretty_genre(col))
        ax.set_ylabel("%")
        ax.grid(alpha=0.15)
        if YEAR_MIN <= PARTIAL_YEAR <= YEAR_MAX:
            ax.axvline(PARTIAL_YEAR, linestyle="--", linewidth=0.7)

    for ax in axes[len(top):]:
        ax.axis("off")

    fig.suptitle(
        "Genre prevalence by release year: raw annual values and "
        f"{ROLLING_WINDOW}-year moving averages",
        y=1.01,
        fontsize=14,
    )
    savefig(fig, "04_genre_prevalence_small_multiples.png")


def plot_heatmap(
    long: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    top = overall.head(SMALL_MULTIPLES_N)["genre_column"].tolist()

    heat = (
        long[long["genre_column"].isin(top)]
        .pivot(
            index="genre_column",
            columns="release_year",
            values="genre_prevalence_pct",
        )
        .reindex(top)
    )

    fig, ax = plt.subplots(figsize=(15, 8))
    image = ax.imshow(
        heat.to_numpy(),
        aspect="auto",
        interpolation="nearest",
    )

    years = heat.columns.to_numpy()
    tick_years = [
        y for y in years
        if y % 5 == 0 or y in {YEAR_MIN, YEAR_MAX}
    ]
    tick_positions = [int(np.where(years == y)[0][0]) for y in tick_years]

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_years, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(heat.index)))
    ax.set_yticklabels([pretty_genre(c) for c in heat.index])
    ax.set_xlabel("Release year")
    ax.set_title(
        "Annual genre prevalence heatmap\n"
        "Cell value = percent of films in that year carrying the genre label"
    )

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Genre prevalence (%)")

    savefig(fig, "05_genre_prevalence_heatmap.png")


# ---------------------------------------------------------------------------
# AUDIT
# ---------------------------------------------------------------------------

def write_audit(
    df: pd.DataFrame,
    genre_cols: list[str],
    overall: pd.DataFrame,
) -> None:
    multilabel_counts = df[genre_cols].sum(axis=1)

    audit = {
        "analysis": "primary_multi_label_genre_prevalence",
        "dataset_path": str(DATA_PATH),
        "year_min": int(df["release_year"].min()),
        "year_max": int(df["release_year"].max()),
        "total_films": int(len(df)),
        "genre_indicator_count": int(len(genre_cols)),
        "genre_indicators": genre_cols,
        "count_definition": (
            "Each film contributes 1 to every genre indicator equal to 1."
        ),
        "prevalence_definition": (
            "100 * number of films carrying genre g in year t / "
            "total qualifying films released in year t."
        ),
        "mutually_exclusive": False,
        "percentages_expected_to_sum_to_100": False,
        "films_with_zero_detected_genres": int((multilabel_counts == 0).sum()),
        "films_with_exactly_one_detected_genre": int((multilabel_counts == 1).sum()),
        "films_with_multiple_detected_genres": int((multilabel_counts > 1).sum()),
        "mean_genre_labels_per_film": float(multilabel_counts.mean()),
        "median_genre_labels_per_film": float(multilabel_counts.median()),
        "display_top_n_genres": int(TOP_N_GENRES),
        "display_rolling_window_years": int(ROLLING_WINDOW),
        "partial_year_warning": (
            "2023 is incomplete because the canonical file is an "
            "April 12, 2023 snapshot."
        ),
        "causal_claim_allowed": False,
    }

    path = OUT_TABLE_DIR / "00_genre_prevalence_audit.json"
    path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("")
    print("MULTI-LABEL AUDIT")
    print(f"Films: {len(df):,}")
    print(f"Genre indicators: {len(genre_cols)}")
    print(
        "Films with multiple genre labels: "
        f"{audit['films_with_multiple_detected_genres']:,} "
        f"({100*audit['films_with_multiple_detected_genres']/len(df):.1f}%)"
    )
    print(
        f"Mean genre labels per film: "
        f"{audit['mean_genre_labels_per_film']:.2f}"
    )

    print("")
    print("MOST PREVALENT GENRES OVERALL")
    for _, r in overall.head(TOP_N_GENRES).iterrows():
        print(
            f"{r['genre']}: "
            f"{int(r['genre_film_count']):,} films "
            f"({r['genre_prevalence_pct']:.1f}%)"
        )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_dirs()

    df, genre_cols = load_primary_genre_data()
    long, counts_wide, prevalence_wide, overall = build_annual_tables(
        df, genre_cols
    )

    long.to_csv(
        OUT_TABLE_DIR / "01_annual_genre_prevalence_long.csv",
        index=False,
    )
    counts_wide.to_csv(
        OUT_TABLE_DIR / "02_annual_genre_counts_wide.csv",
        index=False,
    )
    prevalence_wide.to_csv(
        OUT_TABLE_DIR / "03_annual_genre_prevalence_wide.csv",
        index=False,
    )
    overall.to_csv(
        OUT_TABLE_DIR / "04_overall_genre_prevalence.csv",
        index=False,
    )

    denominators = (
        df.groupby("release_year", observed=True)
        .size()
        .rename("total_films")
        .reset_index()
    )
    denominators.to_csv(
        OUT_TABLE_DIR / "05_annual_film_denominators.csv",
        index=False,
    )

    plot_smoothed_prevalence(long, overall)
    plot_raw_prevalence(long, overall)
    plot_counts(long, overall)
    plot_small_multiples(long, overall)
    plot_heatmap(long, overall)
    write_audit(df, genre_cols, overall)

    print("")
    print("PASS — primary multi-label genre-prevalence analysis complete.")
    print(f"Tables:  {OUT_TABLE_DIR}")
    print(f"Figures: {OUT_FIG_DIR}")
    print("")
    print(
        "Recommended thesis terminology: annual genre prevalence "
        "(non-mutually-exclusive multi-label classification)."
    )


if __name__ == "__main__":
    main()
