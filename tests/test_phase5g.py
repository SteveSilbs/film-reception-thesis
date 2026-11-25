from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase5g import (
    FOCUS_GENRES,
    annual_score_trends_v01,
    build_phase5g_film_frame_v01,
    decade_score_trends_v01,
    focus_genre_trends_v01,
    genre_chart_groups_v01,
    genre_longitudinal_change_summary_v01,
    primary_genre_decade_composition_v01,
)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        ("f1", "A", 1970, "Western", 80, 70),
        ("f2", "B", 1971, "Musical", 60, 65),
        ("f3", "C", 1974, "Crime", 40, 55),
        ("f4", "D", 1980, "Western", 70, 75),
        ("f5", "E", 1990, "Musical", 50, 60),
        ("f6", "F", 2000, "Crime", 55, 50),
        ("f7", "G", 2010, "Western", 75, 80),
        ("f8", "H", 2011, "Musical", 65, 68),
        ("f9", "I", 2012, "Crime", 45, 70),
        ("f10", "J", 2020, "Western", 85, 82),
        ("f11", "K", 2022, "Musical", 72, 77),
        ("f12", "L", 2023, "Crime", 58, 63),
    ]
    meta = pd.DataFrame(
        [(fid, title, year, (year // 10) * 10, genre) for fid, title, year, genre, _, _ in rows],
        columns=["film_id", "title", "release_year", "release_decade", "genre_primary_rt"],
    )
    out = pd.DataFrame(
        [(fid, critic, audience, audience - critic) for fid, _, _, _, critic, audience in rows],
        columns=["film_id", "critic_score", "audience_score", "score_gap"],
    )
    return meta, out


def test_frozen_film_frame_validates_universe_and_gap() -> None:
    meta, out = _frames()
    frame, audit = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    assert audit.film_rows == 12
    assert audit.min_year == 1970 and audit.max_year == 2023
    assert audit.primary_genres == 3
    assert frame.loc[frame["release_year"].eq(2023), "is_partial_snapshot_year"].item()

    bad = out.copy()
    bad.loc[0, "score_gap"] = 999
    with pytest.raises(ValueError, match="score_gap"):
        build_phase5g_film_frame_v01(meta, bad, expected_rows=12)


def test_annual_trailing_window_is_direct_film_aggregate() -> None:
    meta, out = _frames()
    frame, _ = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    annual = annual_score_trends_v01(frame, rolling_years=5)
    r = annual.loc[annual["release_year"].eq(1974)].iloc[0]
    expected = frame.loc[frame["release_year"].between(1970, 1974), "critic_score"].mean()
    assert r["rolling_window_start_year"] == 1970
    assert r["trailing_5y_film_count"] == 3
    assert np.isclose(r["trailing_5y_critic_mean"], expected)


def test_decade_and_primary_genre_composition_reconstruct_universe() -> None:
    meta, out = _frames()
    frame, _ = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    decades = decade_score_trends_v01(frame)
    comp = primary_genre_decade_composition_v01(frame)
    assert decades["film_count"].sum() == 12
    assert comp.groupby("release_decade")["genre_film_count"].sum().sum() == 12
    assert np.allclose(comp.groupby("release_decade")["genre_share_of_decade"].sum(), 1.0)
    assert decades.loc[decades["release_decade"].eq(2020), "is_partial_decade"].item()


def test_genre_change_uses_1970s_to_2010s_not_partial_2020s() -> None:
    meta, out = _frames()
    frame, _ = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    comp = primary_genre_decade_composition_v01(frame)
    changes = genre_longitudinal_change_summary_v01(comp)
    western = changes.loc[changes["primary_genre"].eq("Western")].iloc[0]
    # 1970s: 1/3; 2010s: 1/3; 2020s partial: 1/3. Complete-period delta must use 1970s and 2010s.
    assert np.isclose(western["share_1970s"], 1 / 3)
    assert np.isclose(western["share_2010s"], 1 / 3)
    assert np.isclose(western["share_change_pp_1970s_to_2010s"], 0.0)
    assert np.isclose(western["share_2020s_partial"], 1 / 3)


def test_focus_genres_keep_crime_distinct_from_gangster() -> None:
    meta, out = _frames()
    frame, _ = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    comp = primary_genre_decade_composition_v01(frame)
    focus = focus_genre_trends_v01(comp)
    assert set(focus["primary_genre"]) == set(FOCUS_GENRES)
    labels = set(focus.loc[focus["primary_genre"].eq("Crime"), "focus_label"])
    assert labels == {"Crime (available RT category; not Gangster-specific)"}


def test_focus_genre_absence_fails_explicitly() -> None:
    meta, out = _frames()
    frame, _ = build_phase5g_film_frame_v01(meta, out, expected_rows=12)
    comp = primary_genre_decade_composition_v01(frame)
    with pytest.raises(ValueError, match="focus genres absent"):
        focus_genre_trends_v01(comp, ("Western", "Musical", "Gangster"))


def test_chart_groups_sum_to_one_and_consolidate_other() -> None:
    meta, out = _frames()
    # Add a fourth genre to force Other when top_n=2.
    extra_meta = pd.DataFrame([["f13", "M", 2010, 2010, "Drama"]], columns=meta.columns)
    extra_out = pd.DataFrame([["f13", 90, 88, -2]], columns=out.columns)
    frame, _ = build_phase5g_film_frame_v01(
        pd.concat([meta, extra_meta], ignore_index=True),
        pd.concat([out, extra_out], ignore_index=True),
        expected_rows=13,
    )
    comp = primary_genre_decade_composition_v01(frame)
    chart = genre_chart_groups_v01(comp, top_n=2)
    assert "Other" in set(chart["chart_genre"])
    assert np.allclose(chart.groupby("release_decade")["genre_share_of_decade"].sum(), 1.0)


def test_duplicate_film_ids_and_bad_decade_are_rejected() -> None:
    meta, out = _frames()
    dup = pd.concat([meta.iloc[:1], meta.iloc[:1]], ignore_index=True)
    dup_out = pd.concat([out.iloc[:1], out.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="unique non-null"):
        build_phase5g_film_frame_v01(dup, dup_out, expected_rows=2)

    bad_meta = meta.copy()
    bad_meta.loc[0, "release_decade"] = 1980
    with pytest.raises(ValueError, match="release_decade"):
        build_phase5g_film_frame_v01(bad_meta, out, expected_rows=12)
