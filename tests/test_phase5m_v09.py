import pandas as pd

from dmc_thesis.phase5m_v09 import (
    build_credit_year_lookup,
    continuation_within_horizon,
    next_credit_after_year,
    support_switcher_count,
)


def test_next_credit_strictly_after_year():
    df = pd.DataFrame({
        "role": ["writer"] * 4,
        "person_id": ["nm1"] * 4,
        "credit_year": [2000, 2002, 2002, 2007],
        "n_unique_movie_credits": [1, 2, 1, 1],
    })
    lookup = build_credit_year_lookup(df)
    assert next_credit_after_year(
        lookup, role="writer", person_id="nm1", index_year=2000
    ) == 2002
    assert next_credit_after_year(
        lookup, role="writer", person_id="nm1", index_year=2002
    ) == 2007


def test_same_year_is_not_future_continuation():
    df = pd.DataFrame({
        "role": ["director", "director"],
        "person_id": ["nm2", "nm2"],
        "credit_year": [2010, 2011],
        "n_unique_movie_credits": [3, 1],
    })
    lookup = build_credit_year_lookup(df)
    assert next_credit_after_year(
        lookup, role="director", person_id="nm2", index_year=2010
    ) == 2011


def test_continuation_horizon():
    assert continuation_within_horizon(2015, index_year=2010, horizon_years=5) is True
    assert continuation_within_horizon(2016, index_year=2010, horizon_years=5) is False
    assert continuation_within_horizon(None, index_year=2010, horizon_years=5) is False


def test_switcher_count():
    df = pd.DataFrame({
        "person_id": ["a","a","b","b","c"],
        "y": [0,1,1,1,0],
    })
    assert support_switcher_count(df, creator_col="person_id", outcome_col="y") == 1
