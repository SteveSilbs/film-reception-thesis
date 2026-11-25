#!/usr/bin/env python3
"""Phase 6S: paired film-level TextBlob vs VADER correlation analysis.

Computes a paired-film bootstrap of the difference between two *dependent*
Pearson correlations (same films, same critic_score), with descriptive
subgroup checks and Matplotlib figures. No predictive claims are made.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MASTER_REL = "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
SENTIMENT_REL = "data/processed/phase6s_v04_film_analysis_features.parquet"
OUT_REL = "reports/chapter2/phase6s_sentiment_comparison_v02"
TB_CANDIDATES = (
    "textblob_polarity", "textblob_polarity_mean", "mean_textblob_polarity",
    "textblob_mean_polarity", "film_textblob_polarity_mean",
    "textblob_polarity_film_mean", "textblob_polarity_avg",
)
VD_CANDIDATES = (
    "vader_compound", "vader_compound_mean", "mean_vader_compound",
    "vader_mean_compound", "film_vader_compound_mean",
    "vader_compound_film_mean", "vader_compound_avg",
)
YEAR_CANDIDATES = (
    "release_year", "us_release_year", "release_year_us", "year", "film_year",
    "theatrical_release_year", "release_date_year",
)
DATE_CANDIDATES = (
    "us_theatrical_release_date", "release_date_us", "us_release_date",
    "release_date", "theatrical_release_date", "first_us_theatrical_release_date",
)
SUPPORT_CANDIDATES = (
    "n_reviews", "review_count", "review_text_count", "num_reviews",
    "n_review_texts", "review_support", "sentiment_review_count",
    "n_reviews_scored", "reviews_with_sentiment", "n_reviews_textblob",
    "textblob_review_count", "vader_review_count", "n_reviews_vader",
)
GENRE_CANDIDATES = ("primary_genre", "genre")
PERIOD_EDGES = (1969, 1989, 2004, 2014, 2023)
PERIOD_LABELS = ("1970–1989", "1990–2004", "2005–2014", "2015–2023")


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Input must be CSV or parquet: {path}")


def resolve_column(df: pd.DataFrame, explicit: str | None, candidates: tuple[str, ...],
                   label: str, required: bool = True) -> str | None:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"{label}: {explicit!r} not found; available: {list(df.columns)}")
        return explicit
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    if required:
        raise ValueError(f"{label} not found. Specify its column using the command-line flag. "
                         f"Available: {list(df.columns)}")
    return None


def normalize_keys(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if "film_id" not in df:
        raise ValueError(f"{label} has no film_id")
    x = df.copy()
    x["film_id"] = x["film_id"].astype("string").str.strip()
    if x["film_id"].isna().any() or x["film_id"].eq("").any():
        raise ValueError(f"{label} contains null/blank film_id")
    if x["film_id"].duplicated().any():
        raise ValueError(f"{label} contains repeated film_id: expected ONE row per film")
    return x


def extract_year(master: pd.DataFrame, explicit: str | None) -> tuple[pd.Series, str | None]:
    col = resolve_column(master, explicit, YEAR_CANDIDATES + DATE_CANDIDATES,
                         "Release year", required=False)
    if col is None:
        return pd.Series(np.nan, index=master.index), None
    if col in DATE_CANDIDATES or pd.api.types.is_datetime64_any_dtype(master[col]):
        yr = pd.to_datetime(master[col], errors="coerce").dt.year
    else:
        yr = pd.to_numeric(master[col], errors="coerce")
        # If explicit column is date strings, attempt to recover year.
        if yr.notna().sum() == 0:
            yr = pd.to_datetime(master[col], errors="coerce").dt.year
    yr = yr.where(yr.between(1870, 2100))
    return yr, col


def prepare(master: pd.DataFrame, sentiment: pd.DataFrame, options: argparse.Namespace):
    master = normalize_keys(master, "master")
    sentiment = normalize_keys(sentiment, "sentiment")
    if "critic_score" not in master:
        raise ValueError("Master is missing critic_score")
    tb = resolve_column(sentiment, options.textblob_column, TB_CANDIDATES, "TextBlob polarity")
    vd = resolve_column(sentiment, options.vader_column, VD_CANDIDATES, "VADER compound")
    if tb == vd:
        raise ValueError("TextBlob and VADER columns unexpectedly identical")
    support_col = resolve_column(sentiment, options.review_count_column, SUPPORT_CANDIDATES,
                                 "Review support", required=False)
    genre_col = resolve_column(master, options.genre_column, GENRE_CANDIDATES,
                               "Genre", required=False)
    yrs, year_col = extract_year(master, options.year_column)

    m = master[["film_id", "critic_score"]].copy()
    m["release_year_numeric"] = yrs
    if genre_col:
        m["genre_raw"] = master[genre_col]
    s_columns = ["film_id", tb, vd] + ([support_col] if support_col and support_col not in {tb, vd} else [])
    s = sentiment[s_columns].copy().rename(columns={tb: "textblob", vd: "vader"})
    if support_col:
        s = s.rename(columns={support_col: "review_count"})
    merged = m.merge(s, on="film_id", how="left", validate="one_to_one")
    for key in ("critic_score", "textblob", "vader", "review_count"):
        if key in merged:
            merged[key] = pd.to_numeric(merged[key], errors="coerce")
            merged[key] = merged[key].replace([np.inf, -np.inf], np.nan)
    for column in ("textblob", "vader"):
        if not merged[column].dropna().between(-1, 1).all():
            raise ValueError(f"{column}: values outside [-1,1]")
    if not merged["critic_score"].dropna().between(0, 100).all():
        raise ValueError("critic_score: values outside [0,100]")
    if "review_count" in merged and not merged["review_count"].dropna().ge(0).all():
        raise ValueError("review_count: negative support detected")
    joint = merged.dropna(subset=["critic_score", "textblob", "vader"]).copy()
    if len(joint) < 10:
        raise ValueError("Fewer than 10 films with all three variables")
    audit = {
        "master_films": int(len(master)),
        "sentiment_films": int(len(sentiment)),
        "film_ids_intersection": int(master.film_id.isin(sentiment.film_id).sum()),
        "paired_textblob_films": int(merged[["textblob", "critic_score"]].dropna().shape[0]),
        "paired_vader_films": int(merged[["vader", "critic_score"]].dropna().shape[0]),
        "strict_common_film_sample": int(len(joint)),
        "excluded_master_films_from_common_sample": int(len(master)-len(joint)),
        "textblob_source_column": tb,
        "vader_source_column": vd,
        "year_source_column": year_col,
        "review_count_source_column": support_col,
        "genre_source_column": genre_col,
        "data_granularity": "film_id one-to-one; retrospective film means",
    }
    return joint, audit


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def correlations(data: pd.DataFrame) -> dict:
    a = data["textblob"].to_numpy(dtype=np.float64)
    b = data["vader"].to_numpy(dtype=np.float64)
    y = data["critic_score"].to_numpy(dtype=np.float64)
    rt = pearson(a, y)
    rv = pearson(b, y)
    rtv = pearson(a, b)
    if not (np.isfinite(rt) and np.isfinite(rv)):
        raise ValueError("Cannot compute nonconstant film-level correlations")
    return {
        "n": int(len(data)), "textblob_r": rt, "vader_r": rv,
        "delta_r": rt - rv, "textblob_r_squared": rt**2,
        "vader_r_squared": rv**2, "textblob_vader_r": rtv,
        "textblob_spearman": pearson(pd.Series(a).rank().to_numpy(), pd.Series(y).rank().to_numpy()),
        "vader_spearman": pearson(pd.Series(b).rank().to_numpy(), pd.Series(y).rank().to_numpy()),
    }


def _batch_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Rows are bootstrap replicates. Correlation with a shared sample y per row.
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(xc*xc, axis=1) * np.sum(yc*yc, axis=1))
    return np.divide(np.sum(xc*yc, axis=1), denom,
                     out=np.full(len(denom), np.nan), where=denom > 1e-20)


def paired_bootstrap(data: pd.DataFrame, b: int, seed: int, batch_size: int=80) -> dict:
    """Sample film triples (TextBlob, VADER, RT) together, with replacement."""
    if b < 100:
        raise ValueError("At least 100 bootstrap replications required")
    array = data[["textblob", "vader", "critic_score"]].to_numpy(dtype=np.float64)
    n = len(array)
    if n < 20:
        raise ValueError("At least 20 paired films required for bootstrap")
    rng = np.random.default_rng(seed)
    draws = np.empty((b, 3), dtype=np.float64)
    for lo in range(0, b, batch_size):
        hi = min(b, lo + batch_size)
        idx = rng.integers(0, n, size=(hi - lo, n))
        v = array[idx]
        ra = _batch_pearson(v[:, :, 0], v[:, :, 2])
        rb = _batch_pearson(v[:, :, 1], v[:, :, 2])
        draws[lo:hi, 0] = ra
        draws[lo:hi, 1] = rb
        draws[lo:hi, 2] = ra - rb
    if not np.isfinite(draws).all():
        raise ValueError("Some bootstrap replicates have undefined correlations; inspect input variation")
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "textblob_r_ci_low": float(ci[0, 0]), "textblob_r_ci_high": float(ci[1, 0]),
        "vader_r_ci_low": float(ci[0, 1]), "vader_r_ci_high": float(ci[1, 1]),
        "delta_r_ci_low": float(ci[0, 2]), "delta_r_ci_high": float(ci[1, 2]),
        "bootstrap_replicates": b,
        "bootstrap_seed": seed,
        "bootstrap_ci_method": "paired-film percentile 95% interval",
        "delta_bootstrap_fraction_nonpositive": float(np.mean(draws[:,2] <= 0)),
    }, draws


def bin_summary(frame: pd.DataFrame, xcol: str, bins: int=20) -> pd.DataFrame:
    x = frame[xcol]
    # Quantiles deliberately avoid bins with no points in tightly clustered TextBlob data.
    try:
        groups = pd.qcut(x, q=bins, duplicates="drop")
    except ValueError:
        return pd.DataFrame()
    summary = (frame.groupby(groups, observed=True).agg(
        x_mean=(xcol, "mean"), critic_mean=("critic_score", "mean"),
        critic_sd=("critic_score", "std"), n=("critic_score", "size")
    ).reset_index(drop=True))
    return summary


def plot_relationship(data: pd.DataFrame, col: str, label: str,
                      stats: dict, out: Path) -> pd.DataFrame:
    x = data[col].to_numpy(dtype=float)
    y = data["critic_score"].to_numpy(dtype=float)
    bins = bin_summary(data, col, 20)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.scatter(x, y, s=8, alpha=.12, rasterized=True, label="Films")
    coef = np.polyfit(x, y, 1)
    sx = np.linspace(float(x.min()), float(x.max()), 100)
    ax.plot(sx, coef[0]*sx + coef[1], linewidth=1.8, linestyle="--",
            label="OLS linear trend (descriptive)")
    if len(bins):
        ax.plot(bins["x_mean"], bins["critic_mean"], marker="o", linewidth=1.8,
                markersize=4.0, label="20 equal-frequency bin means")
    ax.set(xlim=(-1.02,1.02), ylim=(-2,102),
           xlabel=f"Mean review {label} sentiment (−1 to +1)",
           ylabel="Rotten Tomatoes critic score (0–100)",
           title=f"{label} vs RT critic score — film-level retrospective association")
    ax.text(.02,.98, f"Common paired sample: n={len(data):,}   Pearson r={stats[col+'_r']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            bbox={"facecolor":"white","alpha":.86,"edgecolor":"none"})
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return bins


def plot_bootstrap(draws: np.ndarray, observed: float, bootstrap: dict, out: Path):
    fig, ax = plt.subplots(figsize=(8.7, 5.1))
    ax.hist(draws[:,2], bins=55, edgecolor="none", alpha=.78)
    ax.axvline(0, linewidth=1.2, linestyle=":", label="No correlation advantage (Δr=0)")
    ax.axvline(observed, linewidth=2.2, label=f"Observed Δr={observed:.3f}")
    ax.axvspan(bootstrap["delta_r_ci_low"], bootstrap["delta_r_ci_high"], alpha=.12,
               label="95% paired bootstrap interval")
    ax.set(xlabel="Δr = r(TextBlob, RT) − r(VADER, RT)",
           ylabel="Bootstrap resamples",
           title="Paired bootstrap: difference in dependent Pearson correlations")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def label_genres(value) -> list[str]:
    if value is None or isinstance(value, (int,float)) and pd.isna(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(v).strip() for v in value if str(v).strip()]
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return []
    if s.startswith("["):
        try:
            value = json.loads(s)
            if isinstance(value, list):
                return [str(v.get("name", "")).strip() if isinstance(v, dict)
                        else str(v).strip() for v in value if v]
        except (json.JSONDecodeError, TypeError):
            pass
    for splitter in ("|", ";", ","):
        if splitter in s:
            return [part.strip() for part in s.split(splitter) if part.strip()]
    return [s]


def subgroup_tables(data: pd.DataFrame, min_n: int, b: int, seed: int):
    groups: list[tuple[str, str, pd.DataFrame]] = []
    findings: list[str] = []
    if data["release_year_numeric"].notna().any():
        year = pd.cut(data["release_year_numeric"], bins=PERIOD_EDGES,
                      labels=PERIOD_LABELS)
        for period in PERIOD_LABELS:
            group = data.loc[year == period]
            groups.append(("release_period", period, group))
    else:
        findings.append("No release year found; release-period analysis skipped.")

    if "review_count" in data:
        count = data["review_count"]
        if count.notna().sum() >= min_n*2 and count.nunique() > 1:
            try:
                cats = pd.qcut(count, 3, duplicates="drop")
                # Separate labeled quantile groups; no claim about equal numeric thresholds.
                for interval in cats.cat.categories:
                    group = data.loc[cats == interval]
                    label = f"review count {interval}"
                    groups.append(("review_support_tertile", label, group))
            except ValueError:
                findings.append("Review-support quantile boundaries collapsed; skipped support tertiles.")
            for cutoff in (5, 10):
                groups.append(("review_support_threshold", f"At least {cutoff} reviews",
                               data.loc[count >= cutoff]))
        else:
            findings.append("Review-support column exists but has too little nonmissing variation; skipped.")
    else:
        findings.append("No unambiguous review-support column found; skipped support analysis. "
                        "If available, supply --review-count-column COLUMN.")

    if "genre_raw" in data:
        exploded = data[["film_id", "textblob", "vader", "critic_score", "genre_raw"]].copy()
        exploded["genre_label"] = exploded["genre_raw"].map(label_genres)
        exploded = exploded.explode("genre_label")
        exploded = exploded.loc[exploded["genre_label"].notna() & exploded["genre_label"].ne("")]
        counts = exploded["genre_label"].value_counts()
        for genre in counts.index[:12]:
            if counts[genre] >= min_n:
                groups.append(("genre_multimembership", str(genre),
                               exploded.loc[exploded["genre_label"] == genre]))
        findings.append("Genre categories may overlap; subgroup sizes cannot be summed. "
                        "Genre signals are exploratory and depend on source taxonomy.")
    else:
        findings.append("No unambiguous genre column found; optional genre analysis skipped. "
                        "If available, supply --genre-column COLUMN.")

    results = []
    for idx, (kind, label, group) in enumerate(groups):
        if len(group) < min_n:
            continue
        try:
            summary = correlations(group)
            # Small, separate paired bootstrap for subgroups, with reproducible distinct seed.
            boot, _ = paired_bootstrap(group, b, seed+idx+100)
            results.append({"group_type":kind, "group":label, **summary,
                            "delta_r_ci_low":boot["delta_r_ci_low"],
                            "delta_r_ci_high":boot["delta_r_ci_high"],
                            "bootstrap_replicates":b})
        except ValueError as exc:
            findings.append(f"Skipped {kind}/{label}: {exc}")
    return pd.DataFrame(results), findings


def subgroup_plot(summary: pd.DataFrame, kind: str, out: Path):
    data = summary.loc[summary["group_type"]==kind]
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(9.8, max(3.6,1.0+0.55*len(data))))
    y = np.arange(len(data))
    ax.errorbar(data["delta_r"], y,
                xerr=[np.maximum(0.0, data["delta_r"]-data["delta_r_ci_low"]),
                      np.maximum(0.0, data["delta_r_ci_high"]-data["delta_r"])],
                fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, [f"{label} (n={int(n):,})" for label,n in zip(data.group,data.n)])
    ax.invert_yaxis()
    ax.set(xlabel="Δr = TextBlob − VADER (95% paired bootstrap CI)",
           title=f"Exploratory correlation differences: {kind.replace('_',' ')}")
    ax.grid(axis="x", alpha=.18)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def save_json(path: Path, data: dict):
    def sanitize(o):
        if isinstance(o, dict):
            return {k: sanitize(v) for k,v in o.items()}
        if isinstance(o, (list,tuple)):
            return [sanitize(i) for i in o]
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return sanitize(float(o))
        if isinstance(o, float) and not math.isfinite(o): return None
        return o
    path.write_text(json.dumps(sanitize(data), indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--master", type=Path, help="Override master CSV/parquet")
    parser.add_argument("--sentiment", type=Path, help="Override film-level sentiment CSV/parquet")
    parser.add_argument("--out", type=Path, help="Override output directory")
    parser.add_argument("--textblob-column")
    parser.add_argument("--vader-column")
    parser.add_argument("--year-column")
    parser.add_argument("--review-count-column")
    parser.add_argument("--genre-column")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--subgroup-bootstrap", type=int, default=1000)
    parser.add_argument("--min-subgroup-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=5306)
    args = parser.parse_args(argv)

    root = args.repo_root.expanduser().resolve()
    master_path = (args.master or root / MASTER_REL).expanduser().resolve()
    sentiment_path = (args.sentiment or root / SENTIMENT_REL).expanduser().resolve()
    out = (args.out or root / OUT_REL).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Master: {master_path}\nSentiment: {sentiment_path}\nOutput: {out}")
    df, audit = prepare(read_table(master_path), read_table(sentiment_path), args)
    overall = correlations(df)
    boot, draws = paired_bootstrap(df, args.bootstrap, args.seed)
    combined = {**audit, **overall, **boot}
    save_json(out / "comparison_summary.json", combined)
    (out / "comparison_summary.txt").write_text(
        "PHASE 6S PAIRED SENTIMENT CORRELATION COMPARISON v0.2\n"
        f"Master films: {audit['master_films']:,}\n"
        f"Strict common paired sample: {len(df):,}\n"
        f"TextBlob r: {overall['textblob_r']:.6f}\n"
        f"VADER r: {overall['vader_r']:.6f}\n"
        f"Difference Δr: {overall['delta_r']:.6f}\n"
        f"95% paired percentile bootstrap CI: [{boot['delta_r_ci_low']:.6f}, {boot['delta_r_ci_high']:.6f}]\n"
        f"Bootstrap replicates: {args.bootstrap:,}; seed: {args.seed}\n"
        "Interpretation: if CI excludes 0, direction is stable in the paired-film bootstrap.\n"
        "These are retrospective associations, NOT prerelease predictive results.\n",
        encoding="utf-8")

    binned_tb = plot_relationship(df,"textblob","TextBlob",overall,out/"textblob_scatter_trend_binned.png")
    binned_vd = plot_relationship(df,"vader","VADER",overall,out/"vader_scatter_trend_binned.png")
    binned_tb.to_csv(out/"textblob_binned_means.csv",index=False)
    binned_vd.to_csv(out/"vader_binned_means.csv",index=False)
    plot_bootstrap(draws,overall["delta_r"],boot,out/"paired_delta_r_bootstrap.png")

    subgroups, notes = subgroup_tables(df, args.min_subgroup_n, args.subgroup_bootstrap, args.seed)
    if subgroups.empty:
        # Save machine-readable header for empty exploratory output
        subgroups = pd.DataFrame(columns=["group_type","group","n","textblob_r","vader_r",
                                         "delta_r","delta_r_ci_low","delta_r_ci_high"])
    subgroups.to_csv(out / "subgroup_comparisons.csv", index=False)
    for kind in ("release_period","review_support_tertile","review_support_threshold","genre_multimembership"):
        subgroup_plot(subgroups,kind,out/f"subgroup_{kind}.png")
    with (out / "subgroup_notes.txt").open("w",encoding="utf-8") as h:
        h.write("\n".join(notes)+"\n")

    # Shared complete-case rows and provenance enable independent audit.
    export = df[["film_id","critic_score","textblob","vader"]].copy()
    for optional in ("release_year_numeric","review_count","genre_raw"):
        if optional in df: export[optional] = df[optional]
    export.to_csv(out/"paired_film_analysis_table.csv", index=False)
    (out/"methods_and_interpretation.md").write_text(
        f"# Phase 6S v0.2 — Paired association comparison\n\n"
        f"**Film population:** {len(df):,} strictly paired film IDs from a {audit['master_films']:,}-film master. "
        "Film means were joined one-to-one to RT critic scores.\n\n"
        f"TextBlob Pearson r = {overall['textblob_r']:.4f}; VADER Pearson r = {overall['vader_r']:.4f}; "
        f"paired Δr = {overall['delta_r']:.4f}. "
        f"A {args.bootstrap:,}-replicate paired-film percentile bootstrap "
        f"(seed {args.seed}) yields a 95% interval [{boot['delta_r_ci_low']:.4f}, "
        f"{boot['delta_r_ci_high']:.4f}]. "
        + ("Zero is excluded from this interval. " if boot['delta_r_ci_low']*boot['delta_r_ci_high']>0
           else "Zero lies inside or on this interval. ")
        + "Bootstrap observations resample film-level triplets together, preserving dependence "
        "between the two correlations. The interval assumes independent film-level observations "
        "and is not a time- or critic-cluster-adjusted interval. Binned means and fitted lines "
        "are descriptive only. Subgroup analyses are exploratory; no multiple-comparison "
        "correction was performed. Review sentiment may overlap directly with RT's underlying reviews; "
        "these associations do not establish forecasting performance or causation.\n",
        encoding="utf-8")
    print("\n=== COMMON-SAMPLE RESULTS ===")
    print(f"Films {len(df):,}; TextBlob r={overall['textblob_r']:.4f}; "
          f"VADER r={overall['vader_r']:.4f}; Δr={overall['delta_r']:.4f}")
    print(f"95% paired bootstrap CI for Δr: [{boot['delta_r_ci_low']:.4f}, "
          f"{boot['delta_r_ci_high']:.4f}]")
    print(f"Subgroup results: {len(subgroups):,} eligible groups")
    print("Saved comparison_summary.json, methods_and_interpretation.md, figures, and paired film table")
    print("Retrospective review-text association: NOT a pre-release predictive validation.")
    return combined


if __name__ == "__main__":
    main()
