from __future__ import annotations

from pathlib import Path
import argparse
import os
import re
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = None
MIN_CELL_N = 20
MIN_GROUP_N = 50
SCRIPT_VERSION = "2026-09-17-v3-bridge-gap-fix"

GENRE_MAP = {
    "genre_action": "Action", "genre_adventure": "Adventure", "genre_animation": "Animation",
    "genre_anime": "Anime", "genre_biography": "Biography", "genre_comedy": "Comedy",
    "genre_crime": "Crime", "genre_documentary": "Documentary", "genre_drama": "Drama",
    "genre_fantasy": "Fantasy", "genre_history": "History", "genre_holiday": "Holiday",
    "genre_horror": "Horror", "genre_kids_family": "Kids & family", "genre_lgbtq": "Lgbtq+",
    "genre_music": "Music", "genre_musical": "Musical", "genre_mystery_thriller": "Mystery & thriller",
    "genre_romance": "Romance", "genre_sci_fi": "Sci-fi", "genre_sports": "Sports",
    "genre_sports_fitness": "Sports & fitness", "genre_war": "War", "genre_western": "Western",
}
MAJOR_GENRES = ["genre_drama", "genre_comedy", "genre_horror", "genre_action", "genre_documentary", "genre_romance"]


def find_root():
    here = Path(__file__).resolve()
    candidates = []
    if PROJECT_ROOT:
        candidates.append(Path(PROJECT_ROOT).expanduser())
    env_root = os.environ.get("DMC_PROJECT_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates += [here.parent.parent if here.parent.name.lower() == "scripts" else here.parent, Path.cwd(), Path.cwd().parent]

    def valid(root):
        return (
            (root / "reports/phase5er/phase5er_v01_all_entity_reception_rankings.csv").exists()
            and (root / "reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz").exists()
            and (root / "data/processed/phase1a_metadata_backbone_v01.csv.gz").exists()
            and (root / "data/processed/phase1c_outcomes_v01.csv.gz").exists()
            and ((root / "data/processed/phase1b_feature_candidates_v01.csv.gz").exists()
                 or (root / "data/processed/phase1b_feature_candidates_v01.parquet").exists())
        )
    for root in candidates:
        try:
            root = root.resolve()
        except OSError:
            continue
        if valid(root):
            return root
    raise FileNotFoundError("Could not locate the DMC thesis repository. Set PROJECT_ROOT or DMC_PROJECT_ROOT.")


def first_existing(df, names, required=True):
    for n in names:
        if n in df.columns:
            return n
    if required:
        raise KeyError(f"None of these columns were found: {names}")
    return None


def as_bool(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def save(fig, out, number, slug):
    path = out / f"nextplot_{number:02d}_{slug}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def load_real_data(root):
    rankings = pd.read_csv(root / "reports/phase5er/phase5er_v01_all_entity_reception_rankings.csv", low_memory=False)
    bridge = pd.read_csv(root / "reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz", low_memory=False)
    meta = pd.read_csv(root / "data/processed/phase1a_metadata_backbone_v01.csv.gz", low_memory=False)
    outcomes = pd.read_csv(root / "data/processed/phase1c_outcomes_v01.csv.gz", low_memory=False)
    fp = root / "data/processed/phase1b_feature_candidates_v01.csv.gz"
    features = pd.read_csv(fp, low_memory=False) if fp.exists() else pd.read_parquet(root / "data/processed/phase1b_feature_candidates_v01.parquet")

    for df in (bridge, meta, outcomes, features):
        df["film_id"] = df["film_id"].astype(str)
    ids = set(bridge["film_id"])
    meta = meta[meta.film_id.isin(ids)].copy()
    outcomes = outcomes[outcomes.film_id.isin(ids)].copy()
    features = features[features.film_id.isin(ids)].copy()
    films = meta.merge(outcomes, on="film_id", validate="one_to_one", suffixes=("", "_out"))
    films = films.merge(features, on="film_id", how="left", validate="one_to_one", suffixes=("", "_feat"))
    if len(films) != 13180 or films.film_id.nunique() != 13180:
        raise ValueError(f"Expected 13,180 unique films; got {len(films):,} rows and {films.film_id.nunique():,} IDs")

    films["critic_score"] = pd.to_numeric(films[first_existing(films, ["critic_score"])], errors="coerce")
    films["audience_score"] = pd.to_numeric(films[first_existing(films, ["audience_score"])], errors="coerce")
    gap_col = first_existing(films, ["score_gap"], required=False)
    films["score_gap"] = pd.to_numeric(films[gap_col], errors="coerce") if gap_col else films.audience_score - films.critic_score
    films["absolute_gap"] = films.score_gap.abs()
    films["joint_reception"] = (films.critic_score + films.audience_score) / 2
    year_col = first_existing(films, ["release_year", "release_year_us"])
    runtime_col = first_existing(films, ["runtime_minutes", "runtime_minutes_primary", "runtime_minutes_rt", "imdb_runtime_minutes"])
    films["release_year"] = pd.to_numeric(films[year_col], errors="coerce")
    films["runtime_minutes"] = pd.to_numeric(films[runtime_col], errors="coerce")

    if "mpa_rating_group" in films:
        films["mpa_group"] = films.mpa_rating_group.fillna("unrated_or_missing").astype(str)
    else:
        raw = first_existing(films, ["mpa_rating_raw", "mpa_rating", "rating"], required=False)
        films["mpa_group"] = films[raw].fillna("unrated_or_missing").astype(str) if raw else "unrated_or_missing"

    if "language_missing" in films and "language_english" in films:
        miss, eng = as_bool(films.language_missing), as_bool(films.language_english)
        films["language_status"] = np.where(miss, "missing", np.where(eng, "english", "non_english"))
    else:
        lang = first_existing(films, ["language_base", "original_language", "original_language_raw"], required=False)
        if lang:
            s = films[lang].fillna("").astype(str).str.replace(r"\s*\([^)]*\)\s*$", "", regex=True).str.strip()
            films["language_status"] = np.where(s.eq(""), "missing", np.where(s.str.casefold().eq("english"), "english", "non_english"))
        else:
            films["language_status"] = "missing"

    films = attach_release_pattern(root, films)
    films = attach_review_support(root, films)
    return films, rankings, bridge


def attach_release_pattern(root, films):
    candidates = [c for c in films.columns if c == "tmdb_release_pattern" or c.startswith("tmdb_release_pattern_")]
    allowed = {"limited_and_theatrical", "limited_only", "theatrical_only"}
    for c in candidates:
        v = films[c].where(films[c].isin(allowed))
        if v.notna().sum() > 0:
            films["tmdb_release_pattern"] = v
            return films
    found = []
    for folder in [root / "reports/phase2b", root / "reports/phase2c", root / "reports/phase3a", root / "data/processed"]:
        if not folder.exists():
            continue
        for p in folder.glob("*.csv*"):
            try:
                cols = pd.read_csv(p, nrows=0).columns
            except Exception:
                continue
            if {"film_id", "tmdb_release_pattern"}.issubset(cols):
                try:
                    d = pd.read_csv(p, usecols=["film_id", "tmdb_release_pattern"], low_memory=False)
                except Exception:
                    continue
                d["film_id"] = d.film_id.astype(str)
                found.append(d[d.tmdb_release_pattern.isin(allowed)])
    if found:
        p = pd.concat(found).drop_duplicates().drop_duplicates("film_id")
        films = films.drop(columns=[c for c in films.columns if c.startswith("tmdb_release_pattern")], errors="ignore")
        films = films.merge(p, on="film_id", how="left", validate="one_to_one")
    else:
        films["tmdb_release_pattern"] = np.nan
    return films


def attach_review_support(root, films):
    names = ["archived_critic_review_count", "critic_review_count", "critic_reviews", "tomatometer_count", "tomato_count"]
    existing = first_existing(films, names, required=False)
    if existing:
        films["critic_review_count"] = pd.to_numeric(films[existing], errors="coerce")
        return films
    for folder in [root / "data/processed", root / "reports/phase0", root / "reports/phase3a", root / "reports/phase3b"]:
        if not folder.exists():
            continue
        for p in folder.glob("*.csv*"):
            try:
                cols = list(pd.read_csv(p, nrows=0).columns)
            except Exception:
                continue
            count_col = next((c for c in names if c in cols), None)
            if "film_id" in cols and count_col:
                try:
                    d = pd.read_csv(p, usecols=["film_id", count_col], low_memory=False)
                except Exception:
                    continue
                d["film_id"] = d.film_id.astype(str)
                d = d.drop_duplicates("film_id")
                films = films.merge(d, on="film_id", how="left", validate="one_to_one")
                films["critic_review_count"] = pd.to_numeric(films[count_col], errors="coerce")
                return films
    films["critic_review_count"] = np.nan
    return films


def valid_genres(films):
    return [c for c in GENRE_MAP if c in films.columns]


def long_genres(films, genre_cols=None):
    genre_cols = genre_cols or valid_genres(films)
    parts = []
    for c in genre_cols:
        mask = as_bool(films[c]) if c in films else pd.Series(False, index=films.index)
        if mask.any():
            d = films.loc[mask].copy()
            d["genre"] = GENRE_MAP[c]
            parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def eligible_entities(rankings, entity_type):
    x = rankings[rankings.entity_type.eq(entity_type)].copy()
    if "principal_support_eligible" in x:
        x = x[as_bool(x.principal_support_eligible)]
    for c in ["film_count", "mean_critic_score", "mean_audience_score", "mean_signed_gap", "adjusted_mean_absolute_gap"]:
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x["joint_reception"] = (x.mean_critic_score + x.mean_audience_score) / 2
    return x


def binned_runtime(df, width=5, min_n=20):
    x = df.dropna(subset=["runtime_minutes"]).copy()
    x["runtime_bin"] = (np.floor(x.runtime_minutes / width) * width + width / 2)
    return x.groupby("runtime_bin").agg(n=("film_id", "nunique"), critic=("critic_score", "mean"), audience=("audience_score", "mean"), gap=("score_gap", "mean"), abs_gap=("absolute_gap", "mean")).reset_index().query("n >= @min_n")


def plot01(f, r, b, o):
    fig, ax = plt.subplots(figsize=(7, 7)); hb = ax.hexbin(f.critic_score, f.audience_score, gridsize=45, mincnt=1); ax.plot([0,100],[0,100]); ax.axvline(60); ax.axhline(60); ax.set(xlim=(0,100), ylim=(0,100), xlabel="Critic score", ylabel="Audience score", title="Film-level critic vs audience reception map"); fig.colorbar(hb, ax=ax, label="Films per hexagon"); return save(fig,o,1,"film_reception_hexbin")

def plot02(f,r,b,o):
    mean=(f.critic_score+f.audience_score)/2; diff=f.score_gap; fig,ax=plt.subplots(figsize=(8,6)); hb=ax.hexbin(mean,diff,gridsize=45,mincnt=1); ax.axhline(diff.mean()); ax.axhline(diff.mean()+1.96*diff.std()); ax.axhline(diff.mean()-1.96*diff.std()); ax.set(xlabel="Mean of critic and audience scores", ylabel="Audience - critic", title="Bland-Altman reception plot"); fig.colorbar(hb,ax=ax,label="Films per hexagon"); return save(fig,o,2,"bland_altman")

def plot03(f,r,b,o):
    g=f.groupby("release_year").agg(critic=("critic_score","mean"),audience=("audience_score","mean"),gap=("score_gap","mean"),abs_gap=("absolute_gap","mean")).reset_index(); fig,axs=plt.subplots(4,1,figsize=(11,12),sharex=True); labs=[("critic","Critic mean"),("audience","Audience mean"),("gap","Audience - critic"),("abs_gap","Absolute gap")];
    for ax,(c,l) in zip(axs,labs): ax.plot(g.release_year,g[c]); ax.set_ylabel(l); ax.grid(alpha=.2)
    axs[-1].set_xlabel("Release year"); fig.suptitle("Reception and disagreement over time"); return save(fig,o,3,"reception_gap_over_time")

def plot04(f,r,b,o):
    x=f[f.release_year.between(1970,2023)].copy(); x["decade"]=(x.release_year//10*10).astype(int); dec=sorted(x.decade.unique()); data=[x.loc[x.decade.eq(d),"score_gap"].dropna().values for d in dec]; fig,ax=plt.subplots(figsize=(10,6)); ax.violinplot(data,showmeans=True,showextrema=False); ax.axhline(0); ax.set_xticks(range(1,len(dec)+1),[f"{d}s" if d<2020 else "2020-23" for d in dec],rotation=30); ax.set(ylabel="Audience - critic",title="Critic-audience gap distribution by decade"); return save(fig,o,4,"gap_distribution_by_decade")

def plot05(f,r,b,o):
    x=f.copy(); x["decade"]=(x.release_year//10*10).astype("Int64"); x["direction"]=np.select([x.score_gap<=-10,x.score_gap>=10],["critic_higher","audience_higher"],default="similar"); tab=pd.crosstab(x.decade,x.direction,normalize="index")*100; tab=tab.reindex(columns=["critic_higher","similar","audience_higher"],fill_value=0); fig,ax=plt.subplots(figsize=(10,6)); bottom=np.zeros(len(tab));
    for c in tab.columns: ax.bar(tab.index.astype(str),tab[c],bottom=bottom,label=c); bottom+=tab[c].values
    ax.set(ylabel="Percent of films",xlabel="Decade",title="Gap-direction class share by decade"); ax.legend(frameon=False); return save(fig,o,5,"gap_direction_share_by_decade")

def plot06(f,r,b,o):
    x=f[f.runtime_minutes.between(60,180)&f.release_year.between(1970,2023)].copy(); x["runtime_bin"]=(x.runtime_minutes//10*10).astype(int); x["period"]=(1970+((x.release_year-1970)//5)*5).astype(int); fig,axs=plt.subplots(3,1,figsize=(12,12),sharex=True); cols=[("critic_score","Critic mean"),("audience_score","Audience mean"),("score_gap","Audience - critic")];
    for ax,(col,title) in zip(axs,cols):
        p=x.pivot_table(index="period",columns="runtime_bin",values=col,aggfunc="mean"); n=x.pivot_table(index="period",columns="runtime_bin",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); im=ax.imshow(p.values,aspect="auto",origin="lower"); ax.set_yticks(range(len(p.index)),p.index); ax.set_ylabel("5-year start"); ax.set_title(title); fig.colorbar(im,ax=ax)
    axs[-1].set_xticks(range(len(p.columns)),p.columns,rotation=45); axs[-1].set_xlabel("Runtime bin start (minutes)"); fig.suptitle("Runtime x release period reception heatmaps"); return save(fig,o,6,"runtime_by_period_heatmaps")

def plot07(f,r,b,o):
    genres=[c for c in MAJOR_GENRES if c in f]; fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True); axs=axs.flat
    for ax,c in zip(axs,genres):
        g=binned_runtime(f[as_bool(f[c])],5,10); ax.plot(g.runtime_bin,g.critic,label="Critic"); ax.plot(g.runtime_bin,g.audience,label="Audience"); ax.set_title(GENRE_MAP[c]); ax.grid(alpha=.2)
    axs[0].legend(frameon=False); fig.supxlabel("Runtime (5-minute bins)"); fig.supylabel("Mean score"); fig.suptitle("Runtime reception within major genres"); return save(fig,o,7,"runtime_within_genres")

def plot08(f,r,b,o):
    x=f.copy(); x["decade"]=(x.release_year//10*10).astype("Int64"); decades=sorted([d for d in x.decade.dropna().unique() if 1970<=d<=2020]); fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True); axs=axs.flat
    for ax,d in zip(axs,decades):
        g=binned_runtime(x[x.decade.eq(d)],5,10); ax.plot(g.runtime_bin,g.critic,label="Critic"); ax.plot(g.runtime_bin,g.audience,label="Audience"); ax.set_title(f"{d}s" if d<2020 else "2020-23"); ax.grid(alpha=.2)
    axs[0].legend(frameon=False); fig.supxlabel("Runtime (5-minute bins)"); fig.supylabel("Mean score"); fig.suptitle("Runtime reception by decade"); return save(fig,o,8,"runtime_by_decade")

def plot09(f,r,b,o):
    lg=long_genres(f); lg=lg[lg.mpa_group.notna()]; p=lg.pivot_table(index="genre",columns="mpa_group",values="score_gap",aggfunc="mean"); n=lg.pivot_table(index="genre",columns="mpa_group",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); fig,ax=plt.subplots(figsize=(10,9)); im=ax.imshow(p.values,aspect="auto"); ax.set_xticks(range(len(p.columns)),p.columns,rotation=35,ha="right"); ax.set_yticks(range(len(p.index)),p.index); ax.set_title("Genre x MPA: mean audience - critic gap"); fig.colorbar(im,ax=ax,label="Mean signed gap"); return save(fig,o,9,"genre_mpa_gap_heatmap")

def plot10(f,r,b,o):
    x=f[f.tmdb_release_pattern.notna() & f.release_year.between(2015,2023)].copy(); lg=long_genres(x); p=lg.pivot_table(index="genre",columns="tmdb_release_pattern",values="score_gap",aggfunc="mean"); n=lg.pivot_table(index="genre",columns="tmdb_release_pattern",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); fig,ax=plt.subplots(figsize=(9,9)); im=ax.imshow(p.values,aspect="auto"); ax.set_xticks(range(len(p.columns)),p.columns,rotation=30,ha="right"); ax.set_yticks(range(len(p.index)),p.index); ax.set_title("Genre x US release pattern: mean signed gap, 2015-2023"); fig.colorbar(im,ax=ax); return save(fig,o,10,"genre_release_pattern_heatmap")

def plot11(f,r,b,o):
    lg=long_genres(f[f.language_status.isin(["english","non_english"])]); fig,axs=plt.subplots(1,2,figsize=(13,9),sharey=True)
    for ax,col,title in zip(axs,["critic_score","audience_score"],["Critic mean","Audience mean"]):
        p=lg.pivot_table(index="genre",columns="language_status",values=col,aggfunc="mean"); n=lg.pivot_table(index="genre",columns="language_status",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); im=ax.imshow(p.values,aspect="auto"); ax.set_xticks(range(len(p.columns)),p.columns,rotation=25); ax.set_yticks(range(len(p.index)),p.index); ax.set_title(title); fig.colorbar(im,ax=ax)
    fig.suptitle("Language status x genre reception"); return save(fig,o,11,"language_genre_heatmaps")

def plot12(f,r,b,o):
    x=f[f.language_status.isin(["english","non_english"]) & f.tmdb_release_pattern.notna() & f.release_year.between(2015,2023)].copy(); fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,col,title in zip(axs,["critic_score","audience_score"],["Critic mean","Audience mean"]):
        p=x.pivot_table(index="tmdb_release_pattern",columns="language_status",values=col,aggfunc="mean"); n=x.pivot_table(index="tmdb_release_pattern",columns="language_status",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); im=ax.imshow(p.values,aspect="auto"); ax.set_xticks(range(len(p.columns)),p.columns); ax.set_yticks(range(len(p.index)),p.index); ax.set_title(title); fig.colorbar(im,ax=ax)
    fig.suptitle("Language status x US release pattern, 2015-2023"); return save(fig,o,12,"language_release_pattern")

def plot13(f,r,b,o):
    g=eligible_entities(r,"genre"); fig,ax=plt.subplots(figsize=(8,6)); ax.scatter(g.joint_reception,g.adjusted_mean_absolute_gap,s=np.sqrt(g.film_count)*8,alpha=.7)
    for row in g.itertuples(): ax.annotate(row.entity_name,(row.joint_reception,row.adjusted_mean_absolute_gap),fontsize=7,xytext=(3,3),textcoords="offset points")
    ax.set(xlabel="Joint mean reception",ylabel="Adjusted mean absolute gap",title="Genre: joint reception vs divisiveness"); ax.grid(alpha=.2); return save(fig,o,13,"genre_joint_vs_divisiveness")

def plot14(f,r,b,o):
    fig,axs=plt.subplots(1,2,figsize=(14,6))
    for ax,t,title in zip(axs,["director","production_company"],["Directors","Production companies"]):
        x=eligible_entities(r,t); ax.scatter(x.joint_reception,x.adjusted_mean_absolute_gap,s=np.sqrt(x.film_count)*5,alpha=.4); lab=pd.concat([x.nlargest(4,"joint_reception"),x.nlargest(4,"adjusted_mean_absolute_gap")]).drop_duplicates("entity_id")
        for row in lab.itertuples(): ax.annotate(row.entity_name,(row.joint_reception,row.adjusted_mean_absolute_gap),fontsize=7)
        ax.set(title=title,xlabel="Joint mean reception",ylabel="Adjusted mean absolute gap"); ax.grid(alpha=.2)
    fig.suptitle("Joint reception vs divisiveness"); return save(fig,o,14,"entity_joint_vs_divisiveness")

def plot15(f,r,b,o):
    fig,axs=plt.subplots(1,3,figsize=(16,5))
    for ax,t,title in zip(axs,["actor","director","writer"],["Actors / Actresses","Directors","Writers"]):
        x=eligible_entities(r,t).dropna(subset=["mean_critic_score","mean_audience_score"]); coef=np.polyfit(x.mean_critic_score,x.mean_audience_score,1); x["resid"]=x.mean_audience_score-np.polyval(coef,x.mean_critic_score); ax.scatter(x.mean_critic_score,x.resid,s=np.sqrt(x.film_count)*4,alpha=.35); lab=pd.concat([x.nlargest(3,"resid"),x.nsmallest(3,"resid")])
        for row in lab.itertuples(): ax.annotate(row.entity_name,(row.mean_critic_score,row.resid),fontsize=7)
        ax.axhline(0); ax.set(title=title,xlabel="Mean critic score",ylabel="Audience residual"); ax.grid(alpha=.2)
    fig.suptitle("Audience reception residuals conditional on critic reception"); return save(fig,o,15,"entity_audience_residuals")

def plot16(f,r,b,o):
    gap_lookup = f[["film_id", "score_gap"]].copy()
    gap_lookup["film_id"] = gap_lookup["film_id"].astype(str)
    gap_lookup["score_gap"] = pd.to_numeric(gap_lookup["score_gap"], errors="coerce")
    gap_lookup = gap_lookup.drop_duplicates("film_id")

    bridge = b.copy()
    bridge["film_id"] = bridge["film_id"].astype(str)
    bridge = bridge.drop(columns=["signed_gap", "score_gap"], errors="ignore")
    bridge = bridge.merge(gap_lookup, on="film_id", how="left", validate="many_to_one")
    bridge["signed_gap"] = bridge["score_gap"]

    entity_id_col = "entity_id" if "entity_id" in bridge.columns else "entity_name"
    required = {"film_id", "entity_type", "entity_name", entity_id_col, "signed_gap"}
    missing = required.difference(bridge.columns)
    if missing:
        raise KeyError(f"Plot 16 requires bridge columns {sorted(required)}; missing {sorted(missing)}")

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for ax, t, title in zip(
        axs,
        ["actor", "director", "writer"],
        ["Actors / Actresses", "Directors", "Writers"],
    ):
        x = bridge.loc[bridge["entity_type"].eq(t)].copy()
        x["signed_gap"] = pd.to_numeric(x["signed_gap"], errors="coerce")
        x = x.dropna(subset=["signed_gap", "film_id", "entity_name"])

        group_cols = [entity_id_col, "entity_name"] if entity_id_col != "entity_name" else ["entity_name"]
        stats = (
            x.groupby(group_cols, dropna=False)
            .agg(
                n=("film_id", "nunique"),
                mean=("signed_gap", "mean"),
                sd=("signed_gap", "std"),
            )
            .reset_index()
        )
        stats = stats.dropna(subset=["n", "mean"])
        stats = stats[stats["n"] >= 2]

        if stats.empty or x["signed_gap"].dropna().empty:
            ax.text(0.5, 0.5, "No usable entity-gap data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_axis_off()
            continue

        mu = float(x["signed_gap"].mean())
        sig = float(x["signed_gap"].std(ddof=1))
        n_min = max(2.0, float(stats["n"].min()))
        n_max = max(n_min, float(stats["n"].max()))
        ns = np.linspace(n_min, n_max, 200)
        lim = 1.96 * sig / np.sqrt(ns) if np.isfinite(sig) else np.zeros_like(ns)

        ax.scatter(stats["n"], stats["mean"], alpha=.3, s=12)
        ax.plot(ns, mu + lim)
        ax.plot(ns, mu - lim)
        ax.axhline(mu)
        ax.set_xscale("log")
        ax.set(
            title=title,
            xlabel="Film count (log)",
            ylabel="Mean audience - critic gap",
        )
        ax.grid(alpha=.2)

    fig.suptitle("Funnel plots for entity critic-audience gap")
    return save(fig,o,16,"entity_gap_funnel")

def plot17(f,r,b,o):
    x=f.dropna(subset=["critic_score","score_gap"]).copy(); x["decile"]=pd.qcut(x.critic_score.rank(method="first"),10,labels=False)+1; q=x.groupby("decile").score_gap.quantile([.1,.25,.5,.75,.9]).unstack(); fig,ax=plt.subplots(figsize=(9,6)); d=q.index.to_numpy(); ax.fill_between(d,q[.1],q[.9],alpha=.15,label="10-90%"); ax.fill_between(d,q[.25],q[.75],alpha=.3,label="25-75%"); ax.plot(d,q[.5],marker="o",label="Median"); ax.axhline(0); ax.set(xlabel="Critic-score decile",ylabel="Audience - critic",title="Gap quantiles by critic-score decile"); ax.legend(frameon=False); return save(fig,o,17,"gap_quantiles_by_critic_decile")

def plot18(f,r,b,o):
    x=f.dropna(subset=["critic_score","audience_score"]).copy(); x["decile"]=pd.qcut(x.critic_score.rank(method="first"),10,labels=[f"D{i}" for i in range(1,11)]); data=[g.audience_score.values for _,g in x.groupby("decile",observed=True)]; fig,ax=plt.subplots(figsize=(10,6)); ax.boxplot(data,showfliers=False); ax.set_xticks(range(1,11),[f"D{i}" for i in range(1,11)]); ax.set(xlabel="Critic-score decile",ylabel="Audience score",title="Audience score by critic-score decile"); ax.grid(axis="y",alpha=.2); return save(fig,o,18,"audience_by_critic_decile")

def plot19(f,r,b,o):
    g=f.groupby("release_year").film_id.nunique(); fig,ax=plt.subplots(figsize=(11,5)); ax.plot(g.index,g.values); ax.set(xlabel="Release year",ylabel="Film count",title="Score-complete film count by year"); ax.grid(alpha=.2); return save(fig,o,19,"film_count_by_year")

def plot20(f,r,b,o):
    x=f.copy(); x["decade"]=(x.release_year//10*10).astype("Int64"); fig,axs=plt.subplots(3,1,figsize=(12,12))
    lang=pd.crosstab(x.decade,x.language_status,normalize="index")*100; bottom=np.zeros(len(lang));
    for c in lang.columns: axs[0].bar(lang.index.astype(str),lang[c],bottom=bottom,label=c); bottom+=lang[c].values
    axs[0].set_title("Language composition"); axs[0].set_ylabel("Percent"); axs[0].legend(frameon=False,ncol=3)
    mpa=pd.crosstab(x.decade,x.mpa_group,normalize="index")*100; bottom=np.zeros(len(mpa));
    for c in mpa.columns: axs[1].bar(mpa.index.astype(str),mpa[c],bottom=bottom,label=c); bottom+=mpa[c].values
    axs[1].set_title("MPA composition"); axs[1].set_ylabel("Percent"); axs[1].legend(frameon=False,ncol=4,fontsize=8)
    for c in [g for g in MAJOR_GENRES if g in x]:
        share=x.groupby("decade")[c].apply(lambda s: as_bool(s).mean()*100); axs[2].plot(share.index.astype(str),share.values,marker="o",label=GENRE_MAP[c])
    axs[2].set_title("Major-genre prevalence (multi-label; lines need not sum to 100%)"); axs[2].set_ylabel("Percent of films"); axs[2].legend(frameon=False,ncol=3); fig.suptitle("Metadata composition by decade"); return save(fig,o,20,"metadata_composition_by_decade")

def plot21(f,r,b,o):
    cols=[c for c in ["runtime_minutes","mpa_group","language_status","director_age_mean_years","writer_age_mean_years","principal_cast_age_mean_years","distributor","critic_review_count"] if c in f]; x=f.copy(); x["period"]=(1970+((x.release_year-1970)//5)*5).astype("Int64"); rows=[]
    for p,g in x.groupby("period"):
        row={"period":p}
        for c in cols:
            if c=="language_status": row[c]=(g[c].eq("missing")).mean()*100
            elif c=="mpa_group": row[c]=(g[c].eq("unrated_or_missing")|g[c].isna()).mean()*100
            else: row[c]=g[c].isna().mean()*100
        rows.append(row)
    m=pd.DataFrame(rows).set_index("period"); fig,ax=plt.subplots(figsize=(12,6)); im=ax.imshow(m.T.values,aspect="auto",vmin=0,vmax=100); ax.set_xticks(range(len(m.index)),m.index,rotation=45); ax.set_yticks(range(len(m.columns)),m.columns); ax.set_title("Feature missingness / unavailable share by 5-year period"); fig.colorbar(im,ax=ax,label="Percent missing / unavailable"); return save(fig,o,21,"missingness_by_period")

def plot22(f,r,b,o):
    x=f.dropna(subset=["critic_review_count"]).copy(); fig,axs=plt.subplots(1,2,figsize=(13,5));
    if len(x)==0: axs[0].text(.5,.5,"Critic-review count unavailable",ha="center"); axs[1].text(.5,.5,"Critic-review count unavailable",ha="center")
    else:
        xx=np.log1p(x.critic_review_count.clip(lower=0)); h=axs[0].hexbin(xx,x.critic_score,gridsize=40,mincnt=1); fig.colorbar(h,ax=axs[0]); axs[0].set(xlabel="log(1 + critic review count)",ylabel="Critic score",title="Review support vs critic score")
        h=axs[1].hexbin(xx,x.absolute_gap,gridsize=40,mincnt=1); fig.colorbar(h,ax=axs[1]); axs[1].set(xlabel="log(1 + critic review count)",ylabel="Absolute gap",title="Review support vs disagreement")
    return save(fig,o,22,"review_count_vs_reception")

def plot23(f,r,b,o):
    x=f.dropna(subset=["critic_review_count"]).copy(); fig,ax=plt.subplots(figsize=(11,5));
    if len(x)==0: ax.text(.5,.5,"Critic-review count unavailable",ha="center")
    else:
        q=x.groupby("release_year").critic_review_count.quantile([.25,.5,.75]).unstack(); ax.fill_between(q.index,q[.25],q[.75],alpha=.25,label="IQR"); ax.plot(q.index,q[.5],label="Median"); ax.set_yscale("log"); ax.set(xlabel="Release year",ylabel="Critic review count (log)",title="Critic-review support by year"); ax.legend(frameon=False)
    return save(fig,o,23,"review_count_by_year")

def plot24(f,r,b,o):
    genres=[c for c in MAJOR_GENRES if c in f]; x=f.copy(); x["period"]=(1970+((x.release_year-1970)//5)*5).astype("Int64"); lg=long_genres(x,genres); fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True)
    for ax,col,title in zip(axs,["critic_score","audience_score"],["Critic mean","Audience mean"]):
        p=lg.pivot_table(index="genre",columns="period",values=col,aggfunc="mean"); n=lg.pivot_table(index="genre",columns="period",values="film_id",aggfunc="count"); p=p.where(n>=MIN_CELL_N); im=ax.imshow(p.values,aspect="auto"); ax.set_yticks(range(len(p.index)),p.index); ax.set_title(title); fig.colorbar(im,ax=ax)
    axs[-1].set_xticks(range(len(p.columns)),p.columns,rotation=45); fig.suptitle("Reception by major genre and 5-year period"); return save(fig,o,24,"genre_by_period_heatmap")

def standardized_score(f,col):
    annual=f.groupby("release_year")[col].transform("mean"); return f[col]-annual+f[col].mean()

def plot25(f,r,b,o):
    x=f.copy(); x["critic_year_adjusted"]=standardized_score(x,"critic_score"); fig,axs=plt.subplots(1,3,figsize=(16,7))
    # genre
    lg=long_genres(x); gr=lg.groupby("genre").agg(raw=("critic_score","mean"),adj=("critic_year_adjusted","mean"),n=("film_id","count")).query("n>=@MIN_GROUP_N").sort_values("raw"); y=np.arange(len(gr));
    for yi,(raw,adj) in enumerate(zip(gr.raw,gr.adj)): axs[0].plot([raw,adj],[yi,yi])
    axs[0].scatter(gr.raw,y,label="Raw"); axs[0].scatter(gr.adj,y,label="Year-adjusted"); axs[0].set_yticks(y,gr.index); axs[0].set_title("Genre")
    for ax,key,title in [(axs[1],"language_status","Language"),(axs[2],"mpa_group","MPA")]:
        g=x.groupby(key).agg(raw=("critic_score","mean"),adj=("critic_year_adjusted","mean"),n=("film_id","count")).query("n>=@MIN_GROUP_N").sort_values("raw"); yy=np.arange(len(g));
        for yi,(raw,adj) in enumerate(zip(g.raw,g.adj)): ax.plot([raw,adj],[yi,yi])
        ax.scatter(g.raw,yy,label="Raw"); ax.scatter(g.adj,yy,label="Year-adjusted"); ax.set_yticks(yy,g.index); ax.set_title(title)
    axs[0].legend(frameon=False); fig.suptitle("Raw vs year-standardized critic means"); return save(fig,o,25,"raw_vs_year_adjusted")

def residualized_runtime(f, outcome):
    x=f.dropna(subset=[outcome,"runtime_minutes","release_year"]).copy(); controls=pd.DataFrame({"year":x.release_year-x.release_year.mean()});
    for key in ["mpa_group","language_status","tmdb_release_pattern"]:
        if key in x: controls=pd.concat([controls,pd.get_dummies(x[key].fillna("missing"),prefix=key,dtype=float)],axis=1)
    for c in valid_genres(x): controls[c]=as_bool(x[c]).astype(float)
    X=np.column_stack([np.ones(len(controls)),controls.astype(float).values]); y=x[outcome].to_numpy(float); beta=np.linalg.lstsq(X,y,rcond=None)[0]; resid=y-X@beta; x["adj"]=resid+np.nanmean(y); x["runtime_bin"]=(np.floor(x.runtime_minutes/5)*5+2.5); return x.groupby("runtime_bin").agg(adj=("adj","mean"),n=("film_id","nunique")).reset_index().query("n>=20")

def plot26(f,r,b,o):
    fig,ax=plt.subplots(figsize=(10,6));
    for outcome,label in [("critic_score","Critic residualized mean"),("audience_score","Audience residualized mean")]:
        g=residualized_runtime(f,outcome); ax.plot(g.runtime_bin,g.adj,marker="o",markersize=3,label=label)
    ax.set(xlabel="Runtime (5-minute bins)",ylabel="Residualized score",title="Adjusted runtime association controlling for year, MPA, language, release pattern and genres"); ax.legend(frameon=False); ax.grid(alpha=.2); return save(fig,o,26,"adjusted_runtime_profile")

def plot27(f,r,b,o):
    candidates=["release_year","runtime_minutes","critic_score","audience_score","score_gap","absolute_gap","critic_review_count","director_age_mean_years","writer_age_mean_years","principal_cast_age_mean_years","director_prior_corpus_films_mean","writer_prior_corpus_films_mean"];
    cols=[c for c in candidates if c in f and pd.to_numeric(f[c],errors="coerce").notna().sum()>100]; d=pd.DataFrame({c:pd.to_numeric(f[c],errors="coerce") for c in cols}); corr=d.corr(); fig,ax=plt.subplots(figsize=(10,9)); im=ax.imshow(corr.values,vmin=-1,vmax=1); ax.set_xticks(range(len(cols)),cols,rotation=45,ha="right"); ax.set_yticks(range(len(cols)),cols); ax.set_title("Correlation matrix of continuous variables"); fig.colorbar(im,ax=ax,label="Pearson r"); return save(fig,o,27,"correlation_matrix")

def plot28(f,r,b,o):
    fig,ax=plt.subplots(figsize=(7,7)); hb=ax.hexbin(f.critic_score,f.audience_score,gridsize=45,mincnt=1); ax.axvline(60); ax.axhline(60); ax.plot([0,100],[0,100]); ax.text(15,85,"Audience+ / Critic-"); ax.text(70,25,"Critic+ / Audience-"); ax.set(xlim=(0,100),ylim=(0,100),xlabel="Critic score",ylabel="Audience score",title="Polarization quadrant map at the 60% boundary"); fig.colorbar(hb,ax=ax); return save(fig,o,28,"polarization_quadrants")

def plot29(f,r,b,o):
    fig,axs=plt.subplots(1,2,figsize=(13,5)); axs[0].hist(f.critic_score-60,bins=30,alpha=.6,label="Critic"); axs[0].hist(f.audience_score-60,bins=30,alpha=.6,label="Audience"); axs[0].axvline(0); axs[0].set(xlabel="Signed distance from 60",ylabel="Films",title="Signed threshold distance"); axs[0].legend(frameon=False); axs[1].hist((f.critic_score-60).abs(),bins=30,alpha=.6,label="Critic"); axs[1].hist((f.audience_score-60).abs(),bins=30,alpha=.6,label="Audience"); axs[1].set(xlabel="Absolute distance from 60",ylabel="Films",title="Absolute threshold distance"); axs[1].legend(frameon=False); return save(fig,o,29,"distance_from_60")

def plot30(f,r,b,o):
    fig,ax=plt.subplots(figsize=(8,6)); hb=ax.hexbin(f.joint_reception,f.absolute_gap,gridsize=45,mincnt=1); ax.set(xlabel="Joint mean reception",ylabel="Absolute critic-audience gap",title="Consensus frontier: reception level vs disagreement"); ax.text(82,5,"High reception\nHigh consensus",ha="center"); ax.text(82,55,"High reception\nPolarized",ha="center"); ax.text(20,5,"Low reception\nHigh consensus",ha="center"); fig.colorbar(hb,ax=ax,label="Films per hexagon"); return save(fig,o,30,"consensus_frontier")

PLOTTERS=[plot01,plot02,plot03,plot04,plot05,plot06,plot07,plot08,plot09,plot10,plot11,plot12,plot13,plot14,plot15,plot16,plot17,plot18,plot19,plot20,plot21,plot22,plot23,plot24,plot25,plot26,plot27,plot28,plot29,plot30]


def synthetic_data(seed=123, n=1800):
    rng=np.random.default_rng(seed); years=rng.integers(1970,2024,n); runtime=np.clip(rng.normal(105,22,n),70,175); critic=np.clip(55+.25*(runtime-100)+.18*(years-2000)+rng.normal(0,18,n),0,100); audience=np.clip(60+.16*(runtime-100)+.12*(years-2000)+.55*(critic-55)+rng.normal(0,13,n),0,100); f=pd.DataFrame({"film_id":[f"f{i}" for i in range(n)],"release_year":years,"runtime_minutes":runtime,"critic_score":critic,"audience_score":audience}); f["score_gap"]=f.audience_score-f.critic_score; f["absolute_gap"]=f.score_gap.abs(); f["joint_reception"]=(f.critic_score+f.audience_score)/2; f["mpa_group"]=rng.choice(["PG","PG-13","R","unrated_or_missing"],n,p=[.12,.28,.4,.2]); f["language_status"]=rng.choice(["english","non_english","missing"],n,p=[.82,.16,.02]); f["tmdb_release_pattern"]=rng.choice(["limited_and_theatrical","limited_only","theatrical_only"],n,p=[.08,.35,.57]); f["critic_review_count"]=np.maximum(1,rng.lognormal(3.6,.8,n).astype(int));
    for c in GENRE_MAP: f[c]=rng.random(n)<rng.uniform(.04,.35)
    for c in ["director_age_mean_years","writer_age_mean_years","principal_cast_age_mean_years"]: f[c]=rng.normal(45,10,n)
    for c in ["director_prior_corpus_films_mean","writer_prior_corpus_films_mean"]: f[c]=rng.lognormal(1.5,.8,n)
    f["distributor"]=rng.choice(["A","B","C",None],n,p=[.3,.25,.2,.25])
    bridges=[]; rankrows=[]
    specs={"actor":180,"director":80,"writer":100,"production_company":60}
    for t,m in specs.items():
        for j in range(m):
            ids=rng.choice(n,size=int(rng.integers(4,25)),replace=False); name=f"{t}_{j}"; vals=f.iloc[ids]; bridges.extend({"film_id":row.film_id,"entity_type":t,"entity_id":f"{t}{j}","entity_name":name} for row in vals.itertuples()); rankrows.append({"entity_type":t,"entity_id":f"{t}{j}","entity_name":name,"film_count":len(vals),"mean_critic_score":vals.critic_score.mean(),"mean_audience_score":vals.audience_score.mean(),"mean_signed_gap":vals.score_gap.mean(),"adjusted_mean_absolute_gap":vals.absolute_gap.mean(),"principal_support_eligible":True})
    for c,name in GENRE_MAP.items():
        vals=f[as_bool(f[c])];
        if len(vals): rankrows.append({"entity_type":"genre","entity_id":c,"entity_name":name,"film_count":len(vals),"mean_critic_score":vals.critic_score.mean(),"mean_audience_score":vals.audience_score.mean(),"mean_signed_gap":vals.score_gap.mean(),"adjusted_mean_absolute_gap":vals.absolute_gap.mean(),"principal_support_eligible":True})
    return f,pd.DataFrame(rankrows),pd.DataFrame(bridges)


def run_all(films,rankings,bridge,out):
    out.mkdir(parents=True,exist_ok=True); paths=[]
    for fn in PLOTTERS: paths.append(fn(films,rankings,bridge,out))
    return paths


def main():
    print(f"DMC next-30 plot script version: {SCRIPT_VERSION}")
    ap=argparse.ArgumentParser(); ap.add_argument("--self-test",action="store_true"); ap.add_argument("--output",default=None); args=ap.parse_args()
    if args.self_test:
        f,r,b=synthetic_data(); out=Path(args.output or tempfile.mkdtemp(prefix="dmc_next30_")); paths=run_all(f,r,b,out); print(f"SELF-TEST PASS - generated {len(paths)} plots in {out}"); return
    root=find_root(); f,r,b=load_real_data(root); out=Path(args.output) if args.output else root/"reports"/"analytic_plot_next30"; paths=run_all(f,r,b,out); print(f"PASS - generated {len(paths)} plots in {out}")

if __name__=="__main__": main()
