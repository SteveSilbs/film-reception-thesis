"""
DMC Film Reception Thesis
Dataset-level descriptive plots

Reads the canonical U.S. theatrical film master and produces annual descriptive
figures/tables for:
  1) film count by year
  2) genre prevalence by year
  3) critic mean/median score by year
  4) audience mean/median score by year
  5) critic-vs-audience annual score differences
  6) runtime mean/median by year
  7) MPA/MPAA rating-group shares by year
  8) score/runtime coverage by year

Important:
- Genre indicators are multi-label, so genre percentages within a year can sum
  to more than 100%.
- MPA rating shares are mutually exclusive and sum to ~100% when the explicit
  Missing category is included.
- 2023 is a partial observation year in the canonical 2023-04-12 snapshot.
- All results are descriptive; no inferential or causal claims are made.
"""

from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

DATA_PATH = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet"
)

FIGURE_DIR = Path("reports/figures/dataset_overview")
TABLE_DIR = Path("reports/dataset_overview")

YEAR_MIN = 1970
YEAR_MAX = 2023

# The canonical file is an April 2023 snapshot, so 2023 is incomplete.
PARTIAL_YEAR = 2023
PARTIAL_YEAR_LABEL = "2023 is partial (snapshot through April 12)"

# Showing every genre on one panel can become unreadable.
# Set to None to show every detected genre.
TOP_N_GENRES = 12

# Optional rolling smoother for annual proportions/means.
# Set to 1 to disable smoothing.
ROLLING_WINDOW = 5

# If a year has very few observed values for a metric, annual medians/means can
# be unstable. We keep all years in the raw table and optionally mask points in
# figures below this count.
MIN_OBS_PER_YEAR_FOR_PLOT = 20


# ---------------------------------------------------------------------------
# EXPECTED COLUMNS
# ---------------------------------------------------------------------------

BASE_COLUMNS = [
    "release_year",
    "critic_score",
    "audience_score",
    "runtime_minutes",
    "mpa_rating_group",
]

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

def ensure_output_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            "Required columns missing from canonical dataset: "
            + ", ".join(missing)
        )


def load_data() -> tuple[pd.DataFrame, list[str]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Canonical dataset not found:\n  {DATA_PATH.resolve()}"
        )

    # Inspect schema first so genre fields can be selected dynamically.
    schema_df = pd.read_parquet(DATA_PATH)
    require_columns(schema_df, BASE_COLUMNS)

    genre_cols = [c for c in KNOWN_GENRE_COLUMNS if c in schema_df.columns]

    # Fallback: detect binary genre_* fields while excluding count/helper fields.
    if not genre_cols:
        genre_cols = [
            c for c in schema_df.columns
            if c.startswith("genre_")
            and not c.startswith("genre_count")
            and c not in {"genre_primary", "genre_group"}
        ]

    if not genre_cols:
        raise KeyError("No usable genre indicator columns were found.")

    use_cols = BASE_COLUMNS + genre_cols
    df = schema_df[use_cols].copy()

    df["release_year"] = pd.to_numeric(
        df["release_year"], errors="coerce"
    ).astype("Int64")

    df = df[
        df["release_year"].between(YEAR_MIN, YEAR_MAX, inclusive="both")
    ].copy()

    for col in ["critic_score", "audience_score", "runtime_minutes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in genre_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        # Fail closed if a supposed binary indicator has unexpected values.
        bad = ~df[col].isin([0, 1])
        if bad.any():
            vals = sorted(df.loc[bad, col].dropna().unique().tolist())[:10]
            raise ValueError(
                f"{col} is not binary 0/1. Unexpected examples: {vals}"
            )

    df["mpa_rating_group"] = (
        df["mpa_rating_group"]
        .astype("string")
        .fillna("Missing")
        .replace({"": "Missing"})
    )

    return df, genre_cols


def pretty_genre(col: str) -> str:
    label = col.removeprefix("genre_").replace("_", " ")
    special = {
        "sci fi": "Sci-Fi",
        "kids family": "Kids & family",
        "lgbtq": "LGBTQ",
    }
    return special.get(label, label.title())


def annotate_partial_year(ax) -> None:
    if YEAR_MIN <= PARTIAL_YEAR <= YEAR_MAX:
        ax.axvline(PARTIAL_YEAR, linestyle="--", linewidth=1)
        ax.text(
            0.995,
            0.02,
            PARTIAL_YEAR_LABEL,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )


def save_figure(fig, filename: str) -> None:
    path = FIGURE_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figure: {path}")


def masked_series(values: pd.Series, counts: pd.Series) -> pd.Series:
    out = values.copy()
    out[counts < MIN_OBS_PER_YEAR_FOR_PLOT] = np.nan
    return out


def rolling(s: pd.Series) -> pd.Series:
    if ROLLING_WINDOW is None or ROLLING_WINDOW <= 1:
        return s
    return s.rolling(
        window=ROLLING_WINDOW,
        center=True,
        min_periods=max(2, math.ceil(ROLLING_WINDOW / 2)),
    ).mean()


# ---------------------------------------------------------------------------
# 1. DATASET SIZE BY YEAR
# ---------------------------------------------------------------------------

def plot_film_count(df: pd.DataFrame) -> pd.DataFrame:
    annual = (
        df.groupby("release_year", observed=True)
        .size()
        .rename("film_count")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(annual["release_year"], annual["film_count"], linewidth=1.8)
    ax.set_title("DMC corpus: U.S. theatrical films per release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Number of films")
    ax.grid(alpha=0.25)
    annotate_partial_year(ax)
    save_figure(fig, "01_films_per_year.png")

    annual.to_csv(TABLE_DIR / "01_films_per_year.csv", index=False)
    return annual


# ---------------------------------------------------------------------------
# 2. GENRE % OVER TIME
# ---------------------------------------------------------------------------

def plot_genre_share(
    df: pd.DataFrame,
    genre_cols: list[str],
) -> pd.DataFrame:
    by_year = (
        df.groupby("release_year", observed=True)[genre_cols]
        .mean()
        .mul(100.0)
    )

    # Overall film-weighted prevalence determines which genres are shown in the
    # compact figure. The complete annual table contains every genre.
    overall = df[genre_cols].mean().sort_values(ascending=False)

    if TOP_N_GENRES is None:
        plot_cols = overall.index.tolist()
    else:
        plot_cols = overall.head(TOP_N_GENRES).index.tolist()

    fig, ax = plt.subplots(figsize=(14, 8))
    for col in plot_cols:
        ax.plot(
            by_year.index,
            rolling(by_year[col]),
            linewidth=1.5,
            label=pretty_genre(col),
        )

    smoothing_text = (
        f"{ROLLING_WINDOW}-year centered rolling mean"
        if ROLLING_WINDOW and ROLLING_WINDOW > 1
        else "annual values"
    )
    ax.set_title(
        f"Genre prevalence over time ({smoothing_text})"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films in year with genre (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(
        title="Genre",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    annotate_partial_year(ax)
    save_figure(fig, "02_genre_share_over_time.png")

    out = by_year.reset_index()
    out.to_csv(TABLE_DIR / "02_genre_share_over_time_all_genres.csv", index=False)

    overall_out = (
        overall.mul(100.0)
        .rename("overall_percent_of_films")
        .reset_index()
        .rename(columns={"index": "genre_column"})
    )
    overall_out["genre_label"] = overall_out["genre_column"].map(pretty_genre)
    overall_out.to_csv(TABLE_DIR / "02_genre_overall_prevalence.csv", index=False)

    return out


# ---------------------------------------------------------------------------
# 3-5. CRITIC / AUDIENCE SCORES AND THEIR DIFFERENCES
# ---------------------------------------------------------------------------

def annual_score_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for year, g in df.groupby("release_year", observed=True):
        critic = g["critic_score"].dropna()
        audience = g["audience_score"].dropna()

        paired = g.dropna(subset=["critic_score", "audience_score"]).copy()
        paired_gap = paired["audience_score"] - paired["critic_score"]

        rows.append(
            {
                "release_year": int(year),
                "film_count": int(len(g)),
                "critic_n": int(critic.size),
                "critic_mean": critic.mean(),
                "critic_median": critic.median(),
                "audience_n": int(audience.size),
                "audience_mean": audience.mean(),
                "audience_median": audience.median(),

                # Difference between independently calculated annual summaries.
                "annual_mean_audience_minus_critic":
                    audience.mean() - critic.mean(),
                "annual_median_audience_minus_critic":
                    audience.median() - critic.median(),

                # Paired film-level gap summaries; often preferable because the
                # critic/audience observations come from exactly the same films.
                "paired_n": int(len(paired)),
                "paired_gap_mean": paired_gap.mean(),
                "paired_gap_median": paired_gap.median(),
            }
        )

    return pd.DataFrame(rows).sort_values("release_year")


def plot_scores(df: pd.DataFrame) -> pd.DataFrame:
    annual = annual_score_summary(df)
    annual.to_csv(TABLE_DIR / "03_annual_score_summary.csv", index=False)

    # Critic
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        annual["release_year"],
        masked_series(annual["critic_mean"], annual["critic_n"]),
        label="Mean",
        linewidth=1.8,
    )
    ax.plot(
        annual["release_year"],
        masked_series(annual["critic_median"], annual["critic_n"]),
        label="Median",
        linewidth=1.8,
    )
    ax.set_title("Critic reception by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Rotten Tomatoes critic score")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "03_critic_mean_median_by_year.png")

    # Audience
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        annual["release_year"],
        masked_series(annual["audience_mean"], annual["audience_n"]),
        label="Mean",
        linewidth=1.8,
    )
    ax.plot(
        annual["release_year"],
        masked_series(annual["audience_median"], annual["audience_n"]),
        label="Median",
        linewidth=1.8,
    )
    ax.set_title("Audience reception by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Rotten Tomatoes audience score")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "04_audience_mean_median_by_year.png")

    # Direct critic/audience annual location comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(
        annual["release_year"],
        annual["critic_mean"],
        label="Critic mean",
        linewidth=1.6,
    )
    ax.plot(
        annual["release_year"],
        annual["audience_mean"],
        label="Audience mean",
        linewidth=1.6,
    )
    ax.plot(
        annual["release_year"],
        annual["critic_median"],
        label="Critic median",
        linestyle="--",
        linewidth=1.4,
    )
    ax.plot(
        annual["release_year"],
        annual["audience_median"],
        label="Audience median",
        linestyle="--",
        linewidth=1.4,
    )
    ax.set_title("Critic and audience reception over time")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Rotten Tomatoes score")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    annotate_partial_year(ax)
    save_figure(fig, "05_critic_audience_scores_by_year.png")

    # Difference between annual critic and audience summaries
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        annual["release_year"],
        annual["annual_mean_audience_minus_critic"],
        label="Audience mean − critic mean",
        linewidth=1.8,
    )
    ax.plot(
        annual["release_year"],
        annual["annual_median_audience_minus_critic"],
        label="Audience median − critic median",
        linewidth=1.8,
    )
    ax.axhline(0, linewidth=1)
    ax.set_title("Annual audience-minus-critic reception difference")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Score difference (points)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "06_annual_critic_audience_difference.png")

    # Paired-film gap: same films must have both scores.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        annual["release_year"],
        masked_series(annual["paired_gap_mean"], annual["paired_n"]),
        label="Mean paired film gap",
        linewidth=1.8,
    )
    ax.plot(
        annual["release_year"],
        masked_series(annual["paired_gap_median"], annual["paired_n"]),
        label="Median paired film gap",
        linewidth=1.8,
    )
    ax.axhline(0, linewidth=1)
    ax.set_title(
        "Audience-minus-critic gap by year "
        "(films with both scores)"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Audience − critic score (points)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "07_paired_score_gap_by_year.png")

    return annual


# ---------------------------------------------------------------------------
# 6. RUNTIME / RUNNING TIME OVER TIME
# ---------------------------------------------------------------------------

def plot_runtime(df: pd.DataFrame) -> pd.DataFrame:
    annual = (
        df.groupby("release_year", observed=True)["runtime_minutes"]
        .agg(["count", "mean", "median"])
        .reset_index()
        .rename(
            columns={
                "count": "runtime_n",
                "mean": "runtime_mean",
                "median": "runtime_median",
            }
        )
    )
    annual.to_csv(TABLE_DIR / "04_runtime_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        annual["release_year"],
        masked_series(annual["runtime_mean"], annual["runtime_n"]),
        label="Mean runtime",
        linewidth=1.8,
    )
    ax.plot(
        annual["release_year"],
        masked_series(annual["runtime_median"], annual["runtime_n"]),
        label="Median runtime",
        linewidth=1.8,
    )
    ax.set_title("Film runtime by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Runtime (minutes)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "08_runtime_mean_median_by_year.png")

    return annual


# ---------------------------------------------------------------------------
# 7. MPA / MPAA RATING % OVER TIME
# ---------------------------------------------------------------------------

def mpa_rating_share(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.groupby(
            ["release_year", "mpa_rating_group"],
            observed=True,
        )
        .size()
        .rename("n")
        .reset_index()
    )
    counts["year_total"] = counts.groupby("release_year")["n"].transform("sum")
    counts["percent"] = 100.0 * counts["n"] / counts["year_total"]

    # Wide table is convenient for plotting and thesis tables.
    wide = (
        counts.pivot(
            index="release_year",
            columns="mpa_rating_group",
            values="percent",
        )
        .fillna(0.0)
        .sort_index()
    )

    # Stable order: common categories first when present; then remaining values.
    preferred = [
        "G", "PG", "PG-13", "R", "NC-17", "NR",
        "Not Rated", "Unrated", "Missing",
    ]
    cols = [c for c in preferred if c in wide.columns]
    cols += [c for c in wide.columns if c not in cols]
    wide = wide[cols]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.stackplot(
        wide.index.to_numpy(),
        *[wide[c].to_numpy() for c in wide.columns],
        labels=wide.columns.tolist(),
    )
    ax.set_title("MPA/MPAA rating composition by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films in year (%)")
    ax.set_ylim(0, 100)
    ax.legend(
        title="Rating group",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    annotate_partial_year(ax)
    save_figure(fig, "09_mpa_rating_share_by_year_stacked.png")

    # Separate line version is often easier to read for historical changes.
    fig, ax = plt.subplots(figsize=(14, 8))
    for c in wide.columns:
        ax.plot(
            wide.index,
            rolling(wide[c]),
            linewidth=1.5,
            label=c,
        )
    ax.set_title(
        f"MPA/MPAA rating prevalence over time "
        f"({ROLLING_WINDOW}-year centered rolling mean)"
    )
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films in year (%)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20)
    ax.legend(
        title="Rating group",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )
    annotate_partial_year(ax)
    save_figure(fig, "10_mpa_rating_share_by_year_lines.png")

    counts.to_csv(
        TABLE_DIR / "05_mpa_rating_share_long.csv",
        index=False,
    )
    wide.reset_index().to_csv(
        TABLE_DIR / "05_mpa_rating_share_wide.csv",
        index=False,
    )
    return counts


# ---------------------------------------------------------------------------
# 8. DATA COVERAGE OVER TIME
# ---------------------------------------------------------------------------

def plot_measurement_coverage(df: pd.DataFrame) -> pd.DataFrame:
    annual = (
        df.assign(
            critic_observed=df["critic_score"].notna().astype(int),
            audience_observed=df["audience_score"].notna().astype(int),
            both_scores_observed=(
                df["critic_score"].notna()
                & df["audience_score"].notna()
            ).astype(int),
            runtime_observed=df["runtime_minutes"].notna().astype(int),
        )
        .groupby("release_year", observed=True)[
            [
                "critic_observed",
                "audience_observed",
                "both_scores_observed",
                "runtime_observed",
            ]
        ]
        .mean()
        .mul(100.0)
        .reset_index()
    )

    annual.to_csv(TABLE_DIR / "06_measurement_coverage_by_year.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    labels = {
        "critic_observed": "Critic score",
        "audience_observed": "Audience score",
        "both_scores_observed": "Both scores",
        "runtime_observed": "Runtime",
    }
    for c, label in labels.items():
        ax.plot(
            annual["release_year"],
            annual[c],
            label=label,
            linewidth=1.6,
        )

    ax.set_title("Measurement coverage by release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Films with observed value (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    annotate_partial_year(ax)
    save_figure(fig, "11_measurement_coverage_by_year.png")

    return annual


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    ensure_output_dirs()
    df, genre_cols = load_data()

    print(
        f"Loaded {len(df):,} rows spanning "
        f"{int(df['release_year'].min())}-{int(df['release_year'].max())}."
    )
    print(f"Detected {len(genre_cols)} genre indicators.")

    plot_film_count(df)
    plot_genre_share(df, genre_cols)
    plot_scores(df)
    plot_runtime(df)
    mpa_rating_share(df)
    plot_measurement_coverage(df)

    print("")
    print("PASS — dataset overview plots/tables complete.")
    print(f"Figures: {FIGURE_DIR}")
    print(f"Tables:  {TABLE_DIR}")


if __name__ == "__main__":
    main()
