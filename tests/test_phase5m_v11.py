import pandas as pd

from dmc_thesis.phase5m_v11 import (
    add_previous_distinct_dmc_year,
    bool_from_roundtrip,
    build_creator_role_year_table,
)


def test_bool_roundtrip():
    s = pd.Series(["True", "False", "1", "0", None])
    out = bool_from_roundtrip(s)
    assert list(out.iloc[:4].astype(bool)) == [True, False, True, False]
    assert pd.isna(out.iloc[4])


def test_collapse_same_year_without_ordering():
    df = pd.DataFrame({
        "person_id": ["p1", "p1", "p1"],
        "role": ["actor"] * 3,
        "release_year": [2000, 2000, 2002],
        "experience_stage": ["novice", "novice", "established"],
        "age_band": ["25-29", "25-29", "25-29"],
        "true_career_stage": ["early", "early", "early"],
        "continue_within_5y": [True, True, False],
    })
    out = build_creator_role_year_table(df)
    assert len(out) == 2
    r = out[out["release_year"] == 2000].iloc[0]
    assert r["n_dmc_films_in_year"] == 2


def test_previous_distinct_dmc_year():
    df = pd.DataFrame({
        "person_id": ["p1", "p1", "p1"],
        "role": ["writer"] * 3,
        "release_year": [2000, 2003, 2009],
        "experience_stage": ["novice", "established", "veteran"],
        "age_band": ["30-34", "35-39", "40-44"],
        "true_career_stage": ["early", "early", "middle"],
        "continue_within_5y": [True, True, False],
        "n_dmc_films_in_year": [1, 1, 1],
    })
    out = add_previous_distinct_dmc_year(df)
    assert pd.isna(out.iloc[0]["previous_DMC_release_year"])
    assert out.iloc[1]["previous_DMC_release_year"] == 2000
    assert out.iloc[2]["previous_DMC_release_year"] == 2003


def test_invariant_violation_fails():
    df = pd.DataFrame({
        "person_id": ["p1", "p1"],
        "role": ["director", "director"],
        "release_year": [2000, 2000],
        "experience_stage": ["novice", "established"],
        "age_band": ["30-34", "30-34"],
        "true_career_stage": ["early", "early"],
        "continue_within_5y": [True, True],
    })
    try:
        build_creator_role_year_table(df)
    except RuntimeError:
        return
    raise AssertionError("Expected invariant violation to fail closed.")
