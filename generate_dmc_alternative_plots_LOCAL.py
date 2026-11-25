from pathlib import Path
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = None
MIN_N = 50
TOP_N = 20


def find_root():
    here = Path(__file__).resolve()
    candidates = []

    if PROJECT_ROOT:
        candidates.append(Path(PROJECT_ROOT).expanduser())

    env_root = os.environ.get("DMC_PROJECT_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())

    if here.parent.name.lower() == "scripts":
        candidates.append(here.parent.parent)
    else:
        candidates.append(here.parent)

    candidates += [
        Path.cwd(),
        Path.cwd().parent,
    ]

    def valid(root):
        return (
            (root / "reports/phase5er/phase5er_v01_all_entity_reception_rankings.csv").exists()
            and (root / "reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz").exists()
            and (root / "data/processed/phase1a_metadata_backbone_v01.csv.gz").exists()
            and (root / "data/processed/phase1c_outcomes_v01.csv.gz").exists()
            and (
                (root / "data/processed/phase1b_feature_candidates_v01.csv.gz").exists()
                or (root / "data/processed/phase1b_feature_candidates_v01.parquet").exists()
            )
        )

    for root in candidates:
        try:
            root = root.resolve()
        except OSError:
            continue
        if valid(root):
            return root

    raise FileNotFoundError(
        "Could not locate the DMC thesis repository. Put this script in the repository root "
        "or scripts folder, or set PROJECT_ROOT near the top of the file."
    )


ROOT = find_root()
OUT = ROOT / "reports" / "analytic_plot_alternatives"
OUT.mkdir(parents=True, exist_ok=True)

RANKINGS = ROOT / "reports/phase5er/phase5er_v01_all_entity_reception_rankings.csv"
BRIDGE = ROOT / "reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz"
METADATA = ROOT / "data/processed/phase1a_metadata_backbone_v01.csv.gz"
OUTCOMES = ROOT / "data/processed/phase1c_outcomes_v01.csv.gz"
FEATURES_CSV = ROOT / "data/processed/phase1b_feature_candidates_v01.csv.gz"
FEATURES_PARQUET = ROOT / "data/processed/phase1b_feature_candidates_v01.parquet"


def load_features():
    if FEATURES_CSV.exists():
        return pd.read_csv(FEATURES_CSV, low_memory=False)
    return pd.read_parquet(FEATURES_PARQUET)



def first_existing(df, names, required=True):
    for name in names:
        if name in df.columns:
            return name
    if required:
        raise KeyError(f"None of these columns were found: {names}")
    return None


def as_bool_series(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def load_film_universe(bridge):
    meta = pd.read_csv(METADATA, low_memory=False)
    outcomes = pd.read_csv(OUTCOMES, low_memory=False)
    features = load_features()

    for label, df in (("Phase 1A metadata", meta), ("Phase 1C outcomes", outcomes), ("Phase 1B features", features)):
        if "film_id" not in df.columns:
            raise KeyError(f"{label} is missing film_id. First columns: {list(df.columns[:25])}")
        df["film_id"] = df["film_id"].astype(str)

    bridge_ids = set(bridge["film_id"].astype(str))

    meta = meta[meta["film_id"].isin(bridge_ids)].copy()
    outcomes = outcomes[outcomes["film_id"].isin(bridge_ids)].copy()
    features = features[features["film_id"].isin(bridge_ids)].copy()

    if meta["film_id"].duplicated().any():
        raise ValueError("Phase 1A metadata contains duplicate film_id values.")
    if outcomes["film_id"].duplicated().any():
        raise ValueError("Phase 1C outcomes contains duplicate film_id values.")
    if features["film_id"].duplicated().any():
        raise ValueError("Phase 1B features contains duplicate film_id values.")

    films = meta.merge(outcomes, on="film_id", how="inner", validate="one_to_one", suffixes=("", "_out"))
    films = films.merge(features, on="film_id", how="left", validate="one_to_one", suffixes=("", "_feat"))

    if len(films) != 13180 or films["film_id"].nunique() != 13180:
        raise ValueError(
            f"Expected exactly 13,180 Phase 5E-R films after canonical joins; "
            f"got rows={len(films):,}, unique film_id={films['film_id'].nunique():,}."
        )

    critic_col = first_existing(films, ["critic_score"])
    audience_col = first_existing(films, ["audience_score"])
    gap_col = first_existing(films, ["score_gap"], required=False)

    films["critic_score"] = pd.to_numeric(films[critic_col], errors="raise")
    films["audience_score"] = pd.to_numeric(films[audience_col], errors="raise")
    films["score_gap"] = (
        pd.to_numeric(films[gap_col], errors="raise")
        if gap_col
        else films["audience_score"] - films["critic_score"]
    )
    films["absolute_gap"] = films["score_gap"].abs()

    year_col = first_existing(films, ["release_year", "release_year_us"])
    runtime_col = first_existing(
        films,
        ["runtime_minutes", "runtime_minutes_primary", "runtime_minutes_rt", "imdb_runtime_minutes"],
    )

    films["release_year"] = pd.to_numeric(films[year_col], errors="coerce")
    films["runtime_minutes"] = pd.to_numeric(films[runtime_col], errors="coerce")

    raw_rating_col = first_existing(
        films,
        ["mpa_rating_raw", "rating", "mpa_rating"],
        required=False,
    )
    if raw_rating_col:
        films["mpaa_raw"] = films[raw_rating_col].map(normalize_mpa_rating)
    else:
        films["mpaa_raw"] = np.nan

    if "mpa_rating_group" in films.columns:
        films["mpa_group"] = films["mpa_rating_group"].fillna("unrated_or_missing").astype(str)
    elif raw_rating_col:
        films["mpa_group"] = films[raw_rating_col].map(normalize_mpa_group)
    else:
        films["mpa_group"] = "unrated_or_missing"

    if "language_missing" in films.columns and "language_english" in films.columns:
        missing = as_bool_series(films["language_missing"])
        english = as_bool_series(films["language_english"])
        films["language_status"] = np.where(
            missing,
            "missing",
            np.where(english, "english", "non_english"),
        )
    else:
        lang_col = first_existing(
            films,
            ["language_base", "original_language_raw", "original_language"],
            required=False,
        )
        films["language_status"] = films[lang_col].map(normalize_language) if lang_col else "missing"

    return films


def load_release_pattern(films):
    expected = {
        "limited_and_theatrical": 241,
        "limited_only": 1712,
        "theatrical_only": 2225,
    }

    # Prefer a release-pattern column already present in the canonical joined film table.
    candidate_cols = [
        c for c in films.columns
        if c == "tmdb_release_pattern" or c.startswith("tmdb_release_pattern_")
    ]
    for col in candidate_cols:
        candidate = films[["film_id", "release_year", col]].copy()
        candidate = candidate.rename(columns={col: "tmdb_release_pattern"})
        candidate = candidate[
            candidate["tmdb_release_pattern"].isin(expected)
            & candidate["release_year"].between(2015, 2023, inclusive="both")
        ].copy()
        counts = candidate["tmdb_release_pattern"].value_counts().to_dict()
        if len(candidate) == 4178 and counts == expected:
            print(f"Release pattern source: joined film column '{col}'")
            keep_ids = set(candidate["film_id"].astype(str))
            release = films[films["film_id"].astype(str).isin(keep_ids)].copy()
            if col != "tmdb_release_pattern":
                release["tmdb_release_pattern"] = release[col]
            return release

    search_dirs = [
        ROOT / "reports/phase2b",
        ROOT / "reports/phase2c",
        ROOT / "reports/phase3a",
        ROOT / "data/processed",
    ]

    found = []
    seen_paths = set()
    for folder in search_dirs:
        if not folder.exists():
            continue
        for path in folder.glob("*.csv*"):
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                header = pd.read_csv(path, nrows=0).columns
            except Exception:
                continue
            if {"film_id", "tmdb_release_pattern"}.issubset(header):
                try:
                    d = pd.read_csv(
                        path,
                        usecols=["film_id", "tmdb_release_pattern"],
                        low_memory=False,
                    )
                except Exception:
                    continue
                d["film_id"] = d["film_id"].astype(str)
                found.append(d)

    if not found:
        print("WARNING - no film-level tmdb_release_pattern source found; release-pattern plots skipped.")
        return None

    patterns = pd.concat(found, ignore_index=True).dropna(subset=["tmdb_release_pattern"])
    patterns = patterns[patterns["tmdb_release_pattern"].isin(expected)].drop_duplicates()

    inconsistent = patterns.groupby("film_id")["tmdb_release_pattern"].nunique().gt(1)
    if inconsistent.any():
        bad = inconsistent[inconsistent].index[:10].tolist()
        raise ValueError(f"Inconsistent release-pattern labels for film IDs: {bad}")

    patterns = patterns.drop_duplicates("film_id")

    # Drop any pre-existing release-pattern variants before the fallback merge so pandas
    # cannot create _x/_y columns and hide the canonical name.
    preexisting = [
        c for c in films.columns
        if c == "tmdb_release_pattern" or c.startswith("tmdb_release_pattern_")
    ]
    base = films.drop(columns=preexisting, errors="ignore")
    release = base.merge(patterns, on="film_id", how="inner", validate="one_to_one")
    release = release[
        release["release_year"].between(2015, 2023, inclusive="both")
    ].copy()

    counts = release["tmdb_release_pattern"].value_counts().to_dict()
    if len(release) != 4178 or counts != expected:
        print(
            "WARNING - release-pattern audit did not reproduce the frozen 4,178-film counts; "
            f"release-pattern plots skipped. Rows={len(release):,}; counts={counts}"
        )
        return None

    print("Release pattern source: repository film-level CSV artifact")
    return release


def clean_text(x):
    return "" if pd.isna(x) else str(x).strip()


def normalize_mpa_rating(x):
    s = clean_text(x).upper().replace(" ", "")
    if not s:
        return "<missing>"
    aliases = {"PG13": "PG-13", "NC17": "NC-17", "NOTRATED": "NR", "UNRATED": "NR"}
    return aliases.get(s, s)


def normalize_mpa_group(x):
    s = normalize_mpa_rating(x)
    if s in {"", "<missing>", "NR"}:
        return "unrated_or_missing"
    if s in {"G", "PG", "PG-13", "R", "NC-17"}:
        return s
    return "other"


def normalize_language(x):
    s = clean_text(x)
    if not s:
        return "missing"
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    return "english" if s.casefold() == "english" else "non_english"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def group_summary(df, group):
    return (
        df.dropna(subset=[group])
        .groupby(group, observed=True)
        .agg(
            n=("film_id", "nunique"),
            critic=("critic_score", "mean"),
            audience=("audience_score", "mean"),
            signed_gap=("score_gap", "mean"),
            absolute_gap=("absolute_gap", "mean"),
        )
        .reset_index()
        .query("n >= @MIN_N")
        .rename(columns={group: "group"})
    )


def dumbbell(summary, title, filename):
    s = summary.sort_values("signed_gap", kind="stable").reset_index(drop=True)
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(9, max(5, 0.38 * len(s) + 2)))
    for yi, c, a in zip(y, s["critic"], s["audience"]):
        ax.plot([c, a], [yi, yi], linewidth=1)
    ax.scatter(s["critic"], y, label="Critic mean")
    ax.scatter(s["audience"], y, label="Audience mean")
    ax.set_yticks(y, s["group"].astype(str))
    ax.set_xlim(0, 100)
    ax.set_xlabel("Rotten Tomatoes score")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(frameon=False)
    save(fig, filename)


def heatmap(summary, title, filename):
    s = summary.copy()
    cols = ["critic", "audience", "signed_gap", "absolute_gap"]
    raw = s[cols].to_numpy(float)
    z = np.zeros_like(raw)
    for j in range(raw.shape[1]):
        sd = np.nanstd(raw[:, j])
        z[:, j] = 0 if sd == 0 else (raw[:, j] - np.nanmean(raw[:, j])) / sd

    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.4 * len(s) + 2)))
    im = ax.imshow(z, aspect="auto")
    ax.set_xticks(range(4), ["Critic mean", "Audience mean", "Signed gap", "Absolute gap"], rotation=25, ha="right")
    ax.set_yticks(range(len(s)), s["group"].astype(str))
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            ax.text(j, i, f"{raw[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title(title + "\nColors standardized within each column; labels are raw values")
    fig.colorbar(im, ax=ax, label="Within-column z score")
    save(fig, filename)


def boxplot_by_group(df, group, title, filename):
    levels = [x for x, n in df.groupby(group, observed=True)["film_id"].nunique().items() if n >= MIN_N]
    data, positions, labels = [], [], []
    for i, level in enumerate(levels):
        g = df[df[group].eq(level)]
        data += [g["critic_score"].dropna().to_numpy(), g["audience_score"].dropna().to_numpy()]
        positions += [2 * i + 1, 2 * i + 2]
        labels += [f"{level}\nCritic", f"{level}\nAudience"]
    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(levels)), 6))
    ax.boxplot(data, positions=positions, showfliers=False)
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Rotten Tomatoes score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    save(fig, filename)


def violin_by_group(df, group, title, filename):
    levels = [x for x, n in df.groupby(group, observed=True)["film_id"].nunique().items() if n >= MIN_N]
    data, positions, labels = [], [], []
    for i, level in enumerate(levels):
        g = df[df[group].eq(level)]
        data += [g["critic_score"].dropna().to_numpy(), g["audience_score"].dropna().to_numpy()]
        positions += [2 * i + 1, 2 * i + 2]
        labels += [f"{level}\nCritic", f"{level}\nAudience"]
    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(levels)), 6))
    ax.violinplot(data, positions=positions, showmeans=True, showextrema=False)
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Rotten Tomatoes score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    save(fig, filename)


def ecdf(values):
    x = np.sort(pd.Series(values).dropna().to_numpy(float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def ecdf_by_group(df, group, score_col, title, filename):
    fig, ax = plt.subplots(figsize=(8, 6))
    for level, g in df.groupby(group, observed=True):
        if g["film_id"].nunique() < MIN_N:
            continue
        x, y = ecdf(g[score_col])
        ax.plot(x, y, label=str(level))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Rotten Tomatoes score")
    ax.set_ylabel("ECDF")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, filename)


def metadata_plot_set(df, group, label, prefix):
    s = group_summary(df, group)
    dumbbell(s, f"{label}: critic vs audience mean", f"{prefix}_dumbbell.png")
    heatmap(s, f"{label}: reception profile", f"{prefix}_heatmap.png")
    boxplot_by_group(df, group, f"{label}: film-level score distributions", f"{prefix}_boxplot.png")
    violin_by_group(df, group, f"{label}: film-level score distributions", f"{prefix}_violin.png")
    ecdf_by_group(df, group, "critic_score", f"{label}: critic-score ECDF", f"{prefix}_critic_ecdf.png")
    ecdf_by_group(df, group, "audience_score", f"{label}: audience-score ECDF", f"{prefix}_audience_ecdf.png")


def entity_scatter(rankings, entity_type, title, prefix):
    e = rankings[
        rankings["entity_type"].eq(entity_type)
        & rankings["principal_support_eligible"].astype(str).str.casefold().eq("true")
    ].copy()
    for col in ["film_count", "mean_critic_score", "mean_audience_score", "adjusted_mean_absolute_gap"]:
        e[col] = pd.to_numeric(e[col], errors="coerce")

    x = e["mean_critic_score"]
    y = e["mean_audience_score"]
    n = e["film_count"].clip(lower=1)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y, s=np.sqrt(n) * 8, alpha=0.35)
    ax.plot([0, 100], [0, 100], linewidth=1)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Mean critic score", ylabel="Mean audience score", title=f"{title}: critic vs audience mean")
    ax.grid(alpha=0.2)
    save(fig, f"{prefix}_scatter_critic_vs_audience.png")

    fig, ax = plt.subplots(figsize=(7, 7))
    hb = ax.hexbin(x, y, gridsize=28, mincnt=1)
    ax.plot([0, 100], [0, 100], linewidth=1)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Mean critic score", ylabel="Mean audience score", title=f"{title}: critic vs audience density")
    fig.colorbar(hb, ax=ax, label="Entities per hexagon")
    save(fig, f"{prefix}_hexbin_critic_vs_audience.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(n, e["mean_critic_score"], alpha=0.35, label="Critic mean")
    ax.scatter(n, e["mean_audience_score"], alpha=0.35, label="Audience mean")
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Qualifying film count (log scale)")
    ax.set_ylabel("Mean Rotten Tomatoes score")
    ax.set_title(f"{title}: reception vs filmography size")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, f"{prefix}_scatter_score_vs_film_count.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(n, e["adjusted_mean_absolute_gap"], alpha=0.35)
    ax.set_xscale("log")
    ax.set_xlabel("Qualifying film count (log scale)")
    ax.set_ylabel("Reliability-adjusted mean absolute gap")
    ax.set_title(f"{title}: divisiveness vs filmography size")
    ax.grid(alpha=0.2)
    save(fig, f"{prefix}_scatter_divisiveness_vs_film_count.png")


def entity_dot_whisker(bridge, films, rankings, entity_type, title, prefix):
    eligible = rankings[
        rankings["entity_type"].eq(entity_type)
        & rankings["principal_support_eligible"].astype(str).str.casefold().eq("true")
    ].copy()
    top = (
        eligible.sort_values("mean_critic_score", ascending=False, kind="stable")
        .head(TOP_N)["entity_name"].astype(str).tolist()
    )
    b = bridge[
        bridge["entity_type"].eq(entity_type)
        & bridge["entity_name"].astype(str).isin(top)
    ][["entity_name", "film_id"]].drop_duplicates()
    j = b.merge(films[["film_id", "critic_score"]], on="film_id", how="inner", validate="many_to_one")

    rows = []
    for name, g in j.groupby("entity_name", observed=True):
        v = g["critic_score"].dropna().to_numpy(float)
        if len(v) < 2:
            continue
        mean = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v))
        rows.append((name, len(v), mean, mean - 1.96 * se, mean + 1.96 * se))

    d = pd.DataFrame(rows, columns=["name", "n", "mean", "lo", "hi"]).sort_values("mean")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, max(6, 0.35 * len(d) + 2)))
    ax.errorbar(d["mean"], y, xerr=[d["mean"] - d["lo"], d["hi"] - d["mean"]], fmt="o", capsize=3)
    ax.set_yticks(y, d["name"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Mean critic score with approximate 95% CI")
    ax.set_title(f"{title}: high-critic entities with uncertainty")
    ax.grid(axis="x", alpha=0.2)
    save(fig, f"{prefix}_dot_whisker_high_critic.png")


def runtime_plots(films):
    g = (
        films.dropna(subset=["runtime_minutes"])
        .assign(runtime_round=lambda d: d["runtime_minutes"].round().astype(int))
        .groupby("runtime_round", observed=True)
        .agg(
            n=("film_id", "nunique"),
            critic=("critic_score", "mean"),
            audience=("audience_score", "mean"),
            signed_gap=("score_gap", "mean"),
            absolute_gap=("absolute_gap", "mean"),
        )
        .reset_index()
        .query("n >= @MIN_N")
        .sort_values("runtime_round")
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(g["runtime_round"], g["critic"], s=np.sqrt(g["n"]) * 5, label="Critic mean")
    ax.scatter(g["runtime_round"], g["audience"], s=np.sqrt(g["n"]) * 5, label="Audience mean")
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Average Rotten Tomatoes score")
    ax.set_title("Runtime vs average critic and audience score")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, "runtime_scatter_avg_critic_audience.png")

    smooth = g.set_index("runtime_round")[["critic", "audience"]].rolling(5, center=True, min_periods=2).mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(g["runtime_round"], g["critic"], alpha=0.30, label="Critic exact-minute mean")
    ax.plot(g["runtime_round"], g["audience"], alpha=0.30, label="Audience exact-minute mean")
    ax.plot(smooth.index, smooth["critic"], linewidth=2, label="Critic rolling mean")
    ax.plot(smooth.index, smooth["audience"], linewidth=2, label="Audience rolling mean")
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Average Rotten Tomatoes score")
    ax.set_title("Runtime reception profile")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save(fig, "runtime_line_critic_audience_rolling.png")

    smooth_gap = g.set_index("runtime_round")[["signed_gap", "absolute_gap"]].rolling(5, center=True, min_periods=2).mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(g["runtime_round"], g["signed_gap"], s=np.sqrt(g["n"]) * 5, alpha=0.45)
    ax.plot(smooth_gap.index, smooth_gap["signed_gap"], linewidth=2)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Mean audience - critic score")
    ax.set_title("Runtime vs signed critic-audience gap")
    ax.grid(alpha=0.2)
    save(fig, "runtime_signed_gap.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(g["runtime_round"], g["absolute_gap"], s=np.sqrt(g["n"]) * 5, alpha=0.45)
    ax.plot(smooth_gap.index, smooth_gap["absolute_gap"], linewidth=2)
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Mean absolute critic-audience gap")
    ax.set_title("Runtime vs absolute critic-audience disagreement")
    ax.grid(alpha=0.2)
    save(fig, "runtime_absolute_gap.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(films["runtime_minutes"].dropna(), bins=35)
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Film count")
    ax.set_title("Runtime distribution")
    ax.grid(axis="y", alpha=0.2)
    save(fig, "runtime_histogram.png")


def score_histograms(films):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(films["critic_score"].dropna(), bins=25, alpha=0.55, label="Critic")
    ax.hist(films["audience_score"].dropna(), bins=25, alpha=0.55, label="Audience")
    ax.set_xlabel("Rotten Tomatoes score")
    ax.set_ylabel("Film count")
    ax.set_title("Critic and audience score distributions")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "score_histogram_critic_audience.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(films["score_gap"].dropna(), bins=35)
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Audience score - critic score")
    ax.set_ylabel("Film count")
    ax.set_title("Critic-audience signed gap distribution")
    ax.grid(axis="y", alpha=0.2)
    save(fig, "score_gap_histogram.png")


def critic_time_plots(films):
    x = films[films["release_year"].between(1970, 2023, inclusive="both")].copy()

    annual = x.groupby("release_year", observed=True).agg(avg_critic=("critic_score", "mean"), n=("film_id", "nunique")).reset_index()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(annual["release_year"], annual["avg_critic"], marker="o", markersize=3)
    ax.set_xlabel("Release year")
    ax.set_ylabel("Average critic score")
    ax.set_title("Average critic score by year, 1970-2023")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    save(fig, "critic_score_by_year.png")

    x["five_year_start"] = 1970 + ((x["release_year"] - 1970) // 5) * 5
    five = x.groupby("five_year_start", observed=True).agg(avg_critic=("critic_score", "mean"), n=("film_id", "nunique")).reset_index()
    five["label"] = five["five_year_start"].astype(int).astype(str) + "-" + (five["five_year_start"] + 4).clip(upper=2023).astype(int).astype(str)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(five["label"], five["avg_critic"], marker="o")
    ax.set_xlabel("Five-year release period")
    ax.set_ylabel("Average critic score")
    ax.set_title("Average critic score by 5-year period")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.2)
    save(fig, "critic_score_by_5_year_period.png")

    x["decade_start"] = (x["release_year"] // 10) * 10
    decade = x.groupby("decade_start", observed=True).agg(avg_critic=("critic_score", "mean"), n=("film_id", "nunique")).reset_index()
    decade = decade[decade["decade_start"].between(1970, 2020)]
    decade["label"] = np.where(
        decade["decade_start"].eq(2020),
        "2020-2023",
        decade["decade_start"].astype(int).astype(str) + "-" + (decade["decade_start"] + 9).astype(int).astype(str),
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(decade["label"], decade["avg_critic"], marker="o")
    ax.set_xlabel("Release decade")
    ax.set_ylabel("Average critic score")
    ax.set_title("Average critic score by decade")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(alpha=0.2)
    save(fig, "critic_score_by_decade.png")


def genre_plots(rankings):
    g = rankings[
        rankings["entity_type"].eq("genre")
        & rankings["principal_support_eligible"].astype(str).str.casefold().eq("true")
    ].copy()
    g = g.rename(columns={
        "entity_name": "group",
        "film_count": "n",
        "mean_critic_score": "critic",
        "mean_audience_score": "audience",
        "adjusted_mean_absolute_gap": "absolute_gap",
    })
    g["signed_gap"] = g["audience"] - g["critic"]
    g = g[["group", "n", "critic", "audience", "signed_gap", "absolute_gap"]]
    dumbbell(g, "Genres: critic vs audience reception", "genre_dumbbell.png")
    heatmap(g.sort_values("signed_gap"), "Genres: reception profile", "genre_heatmap.png")


def main():
    rankings = pd.read_csv(RANKINGS, low_memory=False)
    bridge = pd.read_csv(BRIDGE, low_memory=False)
    bridge["film_id"] = bridge["film_id"].astype(str)

    films = load_film_universe(bridge)
    release = load_release_pattern(films)

    print(f"Loaded canonical film universe: {len(films):,} films")
    print(
        f"Years: {int(films['release_year'].min())}-"
        f"{int(films['release_year'].max())}"
    )

    runtime_plots(films)
    score_histograms(films)
    critic_time_plots(films)

    metadata_plot_set(
        films,
        "language_status",
        "Language status",
        "language",
    )
    metadata_plot_set(
        films,
        "mpa_group",
        "MPA rating group",
        "mpa_group",
    )

    if films["mpaa_raw"].notna().any():
        metadata_plot_set(
            films,
            "mpaa_raw",
            "Raw MPAA/RT rating",
            "mpaa_raw",
        )
    else:
        print("WARNING - no raw MPAA/RT rating column found; raw-rating plots skipped.")

    if release is not None:
        metadata_plot_set(
            release,
            "tmdb_release_pattern",
            "US release pattern, 2015-2023",
            "release_pattern",
        )

    genre_plots(rankings)

    entity_scatter(rankings, "actor", "Actors / Actresses", "actors")
    entity_scatter(rankings, "director", "Directors", "directors")
    entity_scatter(rankings, "writer", "Writers", "writers")
    entity_scatter(
        rankings,
        "production_company",
        "Production companies",
        "production_companies",
    )

    entity_dot_whisker(
        bridge, films, rankings, "actor", "Actors / Actresses", "actors"
    )
    entity_dot_whisker(
        bridge, films, rankings, "director", "Directors", "directors"
    )
    entity_dot_whisker(
        bridge, films, rankings, "writer", "Writers", "writers"
    )
    entity_dot_whisker(
        bridge,
        films,
        rankings,
        "production_company",
        "Production companies",
        "production_companies",
    )

    print(f"PASS - plots written to: {OUT}")


if __name__ == "__main__":
    main()
