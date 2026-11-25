from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

OUTCOME_FILM_KEY_CANDIDATES = (
    "film_id", "rt_film_id", "imdb_id", "imdb_title_id", "tconst",
    "effective_imdb_id", "resolved_imdb_id", "canonical_imdb_id",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_column(columns: Iterable[str], candidates: Iterable[str], *, label: str) -> str:
    cols = list(columns)
    exact = {c.casefold(): c for c in cols}
    for cand in candidates:
        if cand.casefold() in exact:
            return exact[cand.casefold()]
    raise KeyError(f"Could not resolve {label}. Candidates={list(candidates)}; available={cols}")


def choose_outcome_film_key(bridge: pd.DataFrame, outcomes: pd.DataFrame) -> tuple[str, dict]:
    if "film_key" not in bridge.columns:
        raise KeyError("Phase 5L v0.1 bridge lacks film_key.")

    b = set(bridge["film_key"].fillna("").astype(str).str.strip())
    b.discard("")
    if not b:
        raise RuntimeError("Phase 5L bridge has no nonblank film_key values.")

    candidates = [
        c for c in outcomes.columns
        if c.casefold() in {x.casefold() for x in OUTCOME_FILM_KEY_CANDIDATES}
    ]
    if not candidates:
        raise KeyError(
            "Could not identify a film key in Phase 1C outcomes. "
            f"Available columns={list(outcomes.columns)}"
        )

    scored = []
    for col in candidates:
        o = set(outcomes[col].fillna("").astype(str).str.strip())
        o.discard("")
        if not o:
            continue
        inter = len(b & o)
        scored.append((inter / len(b), inter / len(o), inter, col, len(o)))
    if not scored:
        raise RuntimeError("No nonblank candidate Phase 1C film keys.")

    scored.sort(reverse=True)
    b_cov, o_cov, inter, col, n_o = scored[0]
    if inter == 0 or b_cov < 0.25:
        raise RuntimeError(
            f"Outcome join overlap too weak: bridge->{col}; "
            f"bridge coverage={b_cov:.3f}; outcome coverage={o_cov:.3f}; intersection={inter}"
        )
    return col, {
        "bridge_film_key": "film_key",
        "outcome_film_key": col,
        "bridge_unique_film_keys": len(b),
        "outcome_unique_film_keys": n_o,
        "intersection_unique_film_keys": inter,
        "bridge_unique_key_coverage": b_cov,
        "outcome_unique_key_coverage": o_cov,
    }


def validate_score_range(series: pd.Series, *, score_min: float, score_max: float, label: str) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    bad = s.notna() & ~s.between(score_min, score_max)
    if bad.any():
        sample = s[bad].head(10).tolist()
        raise ValueError(f"{label} has values outside [{score_min}, {score_max}]: {sample}")
    return s


def add_year_standardized_scores(
    unique_film_outcomes: pd.DataFrame,
    *,
    min_films_per_year: int,
) -> pd.DataFrame:
    df = unique_film_outcomes.copy()
    for score in ("critic_score", "audience_score"):
        count = df.groupby("release_year")[score].transform("count")
        mean = df.groupby("release_year")[score].transform("mean")
        std = df.groupby("release_year")[score].transform("std")
        z = (df[score] - mean) / std
        z[(count < min_films_per_year) | std.isna() | (std == 0)] = np.nan
        df[f"{score}_year_z"] = z
    return df


def summarize_person_film_age_profile(
    bridge: pd.DataFrame,
    *,
    age_band_order: list[str],
    measures: list[str],
) -> pd.DataFrame:
    rows = []
    for role in ("actor", "director", "writer"):
        rg = bridge[(bridge["role"] == role) & bridge["age_band"].notna()]
        for band in age_band_order:
            bg = rg[rg["age_band"] == band]
            for measure in measures:
                s = pd.to_numeric(bg[measure], errors="coerce")
                valid = s.dropna()
                rows.append({
                    "role": role,
                    "age_band": band,
                    "measure": measure,
                    "person_film_rows": int(len(bg)),
                    "nonmissing_rows": int(len(valid)),
                    "unique_creators": int(bg.loc[s.notna(), "person_id"].nunique()) if len(bg) else 0,
                    "unique_films": int(bg.loc[s.notna(), "film_key"].nunique()) if len(bg) else 0,
                    "mean": float(valid.mean()) if len(valid) else None,
                    "median": float(valid.median()) if len(valid) else None,
                    "std": float(valid.std(ddof=1)) if len(valid) > 1 else None,
                })
    return pd.DataFrame(rows)


def creator_age_band_means(
    bridge: pd.DataFrame,
    support: pd.DataFrame,
    *,
    measures: list[str],
    primary_support_only: bool,
) -> pd.DataFrame:
    supported = support.copy()
    if primary_support_only:
        flag = supported["primary_support_eligible"].astype(str).str.casefold().map({"true": True, "false": False})
        supported = supported[flag.fillna(False)]
    keys = supported[["person_id", "role"]].drop_duplicates()

    x = bridge.merge(keys.assign(_supported=True), on=["person_id", "role"], how="left")
    if primary_support_only:
        x = x[x["_supported"] == True].copy()
    x = x[x["age_band"].notna()].copy()

    agg = {
        "film_key": pd.Series.nunique,
        "release_year": ["min", "max"],
    }
    for m in measures:
        agg[m] = ["mean", "median", "count"]

    g = x.groupby(["person_id", "role", "age_band"], sort=True).agg(agg)
    g.columns = ["_".join([str(a) for a in col if str(a)]) for col in g.columns]
    g = g.reset_index()
    g = g.rename(columns={
        "film_key_nunique": "n_films_in_age_band",
        "release_year_min": "first_release_year_in_band",
        "release_year_max": "last_release_year_in_band",
    })
    return g


def summarize_creator_balanced(
    creator_band: pd.DataFrame,
    *,
    age_band_order: list[str],
    measures: list[str],
) -> pd.DataFrame:
    rows = []
    for role in ("actor", "director", "writer"):
        rg = creator_band[creator_band["role"] == role]
        for band in age_band_order:
            bg = rg[rg["age_band"] == band]
            for measure in measures:
                col = f"{measure}_mean"
                s = pd.to_numeric(bg[col], errors="coerce").dropna()
                n = len(s)
                se = float(s.std(ddof=1) / np.sqrt(n)) if n > 1 else None
                rows.append({
                    "role": role,
                    "age_band": band,
                    "measure": measure,
                    "creators": int(n),
                    "mean_of_creator_means": float(s.mean()) if n else None,
                    "median_of_creator_means": float(s.median()) if n else None,
                    "sd_across_creators": float(s.std(ddof=1)) if n > 1 else None,
                    "se_across_creators": se,
                    "ci95_low": float(s.mean() - 1.96 * se) if se is not None else None,
                    "ci95_high": float(s.mean() + 1.96 * se) if se is not None else None,
                })
    return pd.DataFrame(rows)
