from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PHASE5G_V01_VERSION = "tier2_temporal_score_and_genre_evolution_signal_hunt_v0.1"
EXPECTED_FILM_ROWS = 13_180
STUDY_START_YEAR = 1970
SNAPSHOT_YEAR = 2023
LAST_COMPLETE_YEAR = 2022
COMPLETE_DECADES = (1970, 1980, 1990, 2000, 2010)
FOCUS_GENRES = ("Western", "Musical", "Crime")

META_REQUIRED = {
    "film_id", "title", "release_year", "release_decade", "genre_primary_rt",
}
OUTCOME_REQUIRED = {
    "film_id", "critic_score", "audience_score", "score_gap",
}


@dataclass(frozen=True)
class Tier2Audit:
    film_rows: int
    min_year: int
    max_year: int
    primary_genres: int


def build_phase5g_film_frame_v01(
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    expected_rows: int = EXPECTED_FILM_ROWS,
) -> tuple[pd.DataFrame, Tier2Audit]:
    missing_meta = META_REQUIRED - set(metadata.columns)
    missing_out = OUTCOME_REQUIRED - set(outcomes.columns)
    if missing_meta:
        raise ValueError(f"Phase 5G metadata missing columns: {sorted(missing_meta)}")
    if missing_out:
        raise ValueError(f"Phase 5G outcomes missing columns: {sorted(missing_out)}")
    for label, df in [("metadata", metadata), ("outcomes", outcomes)]:
        if df["film_id"].isna().any() or df["film_id"].astype(str).duplicated().any():
            raise ValueError(f"Phase 5G {label} requires unique non-null film_id values")
    if len(metadata) != expected_rows or len(outcomes) != expected_rows:
        raise ValueError(
            f"Phase 5G requires exactly {expected_rows:,} frozen film rows; "
            f"metadata={len(metadata):,}, outcomes={len(outcomes):,}"
        )
    meta = metadata[["film_id", "title", "release_year", "release_decade", "genre_primary_rt"]].copy()
    out = outcomes[["film_id", "critic_score", "audience_score", "score_gap"]].copy()
    meta["film_id"] = meta["film_id"].astype(str)
    out["film_id"] = out["film_id"].astype(str)
    if set(meta["film_id"]) != set(out["film_id"]):
        raise ValueError("Phase 5G metadata/outcomes film universes differ")
    frame = meta.merge(out, on="film_id", how="inner", validate="one_to_one")
    frame["release_year"] = pd.to_numeric(frame["release_year"], errors="coerce")
    frame["release_decade"] = pd.to_numeric(frame["release_decade"], errors="coerce")
    for col in ["critic_score", "audience_score", "score_gap"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["release_year", "critic_score", "audience_score", "score_gap"]].isna().any().any():
        raise ValueError("Phase 5G requires complete year and reception outcomes")
    if not frame["release_year"].between(STUDY_START_YEAR, SNAPSHOT_YEAR, inclusive="both").all():
        raise ValueError("Phase 5G release years fall outside frozen 1970–2023 study window")
    if not frame["critic_score"].between(0, 100, inclusive="both").all() or not frame["audience_score"].between(0, 100, inclusive="both").all():
        raise ValueError("Phase 5G reception scores must be within 0..100")
    if not np.allclose(frame["audience_score"] - frame["critic_score"], frame["score_gap"], atol=1e-9):
        raise ValueError("Phase 5G score_gap is inconsistent with audience minus critic score")
    frame["release_year"] = frame["release_year"].astype(int)
    frame["release_decade"] = frame["release_decade"].astype(int)
    expected_decade = (frame["release_year"] // 10) * 10
    if not (expected_decade == frame["release_decade"]).all():
        raise ValueError("Phase 5G release_decade is inconsistent with release_year")
    frame["genre_primary_rt"] = frame["genre_primary_rt"].fillna("<missing>").astype(str)
    frame["is_partial_snapshot_year"] = frame["release_year"].eq(SNAPSHOT_YEAR)
    frame = frame.sort_values(["release_year", "film_id"], kind="stable").reset_index(drop=True)
    return frame, Tier2Audit(
        film_rows=int(len(frame)),
        min_year=int(frame["release_year"].min()),
        max_year=int(frame["release_year"].max()),
        primary_genres=int(frame["genre_primary_rt"].nunique(dropna=False)),
    )


def _score_record(df: pd.DataFrame, prefix: str = "") -> dict:
    return {
        f"{prefix}film_count": int(len(df)),
        f"{prefix}critic_mean": float(df["critic_score"].mean()),
        f"{prefix}critic_median": float(df["critic_score"].median()),
        f"{prefix}audience_mean": float(df["audience_score"].mean()),
        f"{prefix}audience_median": float(df["audience_score"].median()),
        f"{prefix}gap_mean": float(df["score_gap"].mean()),
        f"{prefix}gap_median": float(df["score_gap"].median()),
    }


def annual_score_trends_v01(frame: pd.DataFrame, *, rolling_years: int = 5) -> pd.DataFrame:
    rows = []
    years = sorted(frame["release_year"].unique())
    for year in years:
        d = frame.loc[frame["release_year"].eq(year)]
        rec = {
            "release_year": int(year),
            "is_partial_snapshot_year": bool(year == SNAPSHOT_YEAR),
            **_score_record(d),
        }
        start = max(STUDY_START_YEAR, int(year) - rolling_years + 1)
        w = frame.loc[frame["release_year"].between(start, int(year), inclusive="both")]
        rec["rolling_window_start_year"] = start
        rec["rolling_window_end_year"] = int(year)
        rec["rolling_window_years_available"] = int(year - start + 1)
        rec.update(_score_record(w, prefix=f"trailing_{rolling_years}y_"))
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("release_year").reset_index(drop=True)


def decade_score_trends_v01(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for decade, d in frame.groupby("release_decade", sort=True):
        rec = {
            "release_decade": int(decade),
            "decade_label": f"{int(decade)}–{min(int(decade)+9, SNAPSHOT_YEAR)}",
            "is_partial_decade": bool(int(decade) == 2020),
            **_score_record(d),
        }
        rows.append(rec)
    return pd.DataFrame(rows)


def primary_genre_decade_composition_v01(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for decade, decade_df in frame.groupby("release_decade", sort=True):
        total = int(len(decade_df))
        for genre, d in decade_df.groupby("genre_primary_rt", sort=True, dropna=False):
            rec = {
                "release_decade": int(decade),
                "decade_label": f"{int(decade)}–{min(int(decade)+9, SNAPSHOT_YEAR)}",
                "is_partial_decade": bool(int(decade) == 2020),
                "primary_genre": str(genre),
                "decade_film_count": total,
                "genre_film_count": int(len(d)),
                "genre_share_of_decade": float(len(d) / total),
                **{k: v for k, v in _score_record(d).items() if k != "film_count"},
            }
            rows.append(rec)
    out = pd.DataFrame(rows)
    sums = out.groupby("release_decade")["genre_share_of_decade"].sum()
    if not np.allclose(sums.to_numpy(dtype=float), 1.0, atol=1e-12):
        raise AssertionError("Phase 5G primary-genre decade shares do not sum to 1")
    return out.sort_values(["release_decade", "genre_film_count", "primary_genre"], ascending=[True, False, True], kind="stable").reset_index(drop=True)


def genre_longitudinal_change_summary_v01(composition: pd.DataFrame) -> pd.DataFrame:
    required = {"release_decade", "primary_genre", "genre_film_count", "genre_share_of_decade", "critic_median", "audience_median", "gap_median"}
    missing = required - set(composition.columns)
    if missing:
        raise ValueError(f"Phase 5G genre composition missing columns: {sorted(missing)}")
    rows = []
    for genre, g in composition.groupby("primary_genre", sort=True):
        lookup = g.set_index("release_decade")
        shares = {d: float(lookup.loc[d, "genre_share_of_decade"]) if d in lookup.index else 0.0 for d in COMPLETE_DECADES}
        counts = {d: int(lookup.loc[d, "genre_film_count"]) if d in lookup.index else 0 for d in COMPLETE_DECADES}
        complete_x = np.arange(len(COMPLETE_DECADES), dtype=float)
        complete_y = np.array([shares[d] for d in COMPLETE_DECADES], dtype=float) * 100.0
        slope = float(np.polyfit(complete_x, complete_y, deg=1)[0]) if len(complete_x) >= 2 else float("nan")
        peak_row = g.sort_values(["genre_share_of_decade", "release_decade"], ascending=[False, True], kind="stable").iloc[0]
        rec = {
            "primary_genre": str(genre),
            "first_decade_present": int(g["release_decade"].min()),
            "peak_share_decade": int(peak_row["release_decade"]),
            "peak_share": float(peak_row["genre_share_of_decade"]),
            "film_count_1970s": counts[1970],
            "film_count_2010s": counts[2010],
            "film_count_change_1970s_to_2010s": counts[2010] - counts[1970],
            "share_1970s": shares[1970],
            "share_2010s": shares[2010],
            "share_change_pp_1970s_to_2010s": (shares[2010] - shares[1970]) * 100.0,
            "share_linear_slope_pp_per_decade_1970s_2010s": slope,
        }
        for metric in ["critic_median", "audience_median", "gap_median"]:
            v70 = float(lookup.loc[1970, metric]) if 1970 in lookup.index else np.nan
            v10 = float(lookup.loc[2010, metric]) if 2010 in lookup.index else np.nan
            rec[f"{metric}_1970s"] = v70
            rec[f"{metric}_2010s"] = v10
            rec[f"{metric}_change_1970s_to_2010s"] = v10 - v70 if pd.notna(v70) and pd.notna(v10) else np.nan
        if 2020 in lookup.index:
            rec["film_count_2020s_partial"] = int(lookup.loc[2020, "genre_film_count"])
            rec["share_2020s_partial"] = float(lookup.loc[2020, "genre_share_of_decade"])
        else:
            rec["film_count_2020s_partial"] = 0
            rec["share_2020s_partial"] = 0.0
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["share_change_pp_1970s_to_2010s", "primary_genre"], kind="stable").reset_index(drop=True)


def focus_genre_trends_v01(composition: pd.DataFrame, focus_genres: tuple[str, ...] = FOCUS_GENRES) -> pd.DataFrame:
    work = composition.loc[composition["primary_genre"].isin(focus_genres)].copy()
    observed = set(work["primary_genre"].astype(str))
    missing = set(focus_genres) - observed
    if missing:
        raise ValueError(f"Phase 5G focus genres absent from primary-genre taxonomy: {sorted(missing)}")
    labels = {
        "Western": "Western",
        "Musical": "Musical",
        "Crime": "Crime (available RT category; not Gangster-specific)",
    }
    work.insert(work.columns.get_loc("primary_genre") + 1, "focus_label", work["primary_genre"].map(labels).fillna(work["primary_genre"]))
    return work.sort_values(["primary_genre", "release_decade"], kind="stable").reset_index(drop=True)


def genre_chart_groups_v01(composition: pd.DataFrame, *, top_n: int = 10) -> pd.DataFrame:
    counts = composition.groupby("primary_genre", as_index=False)["genre_film_count"].sum().sort_values(
        ["genre_film_count", "primary_genre"], ascending=[False, True], kind="stable"
    )
    top = set(counts.head(top_n)["primary_genre"].astype(str))
    work = composition[["release_decade", "primary_genre", "genre_film_count", "decade_film_count"]].copy()
    work["chart_genre"] = np.where(work["primary_genre"].isin(top), work["primary_genre"], "Other")
    agg = work.groupby(["release_decade", "chart_genre"], as_index=False, sort=True).agg(
        genre_film_count=("genre_film_count", "sum"),
        decade_film_count=("decade_film_count", "first"),
    )
    agg["genre_share_of_decade"] = agg["genre_film_count"] / agg["decade_film_count"]
    sums = agg.groupby("release_decade")["genre_share_of_decade"].sum()
    if not np.allclose(sums.to_numpy(dtype=float), 1.0, atol=1e-12):
        raise AssertionError("Phase 5G chart genre shares do not sum to 1")
    return agg
