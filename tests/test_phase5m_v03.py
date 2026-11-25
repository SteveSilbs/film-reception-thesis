import pandas as pd

from dmc_thesis.phase5m_v03 import (
    build_credit_lookup,
    counts_before_and_same_year,
    experience_stage,
)


def test_experience_stage_boundaries():
    assert experience_stage(0) == "novice"
    assert experience_stage(4) == "novice"
    assert experience_stage(5) == "established"
    assert experience_stage(14) == "established"
    assert experience_stage(15) == "veteran"


def test_credit_lookup_strictly_before_year():
    df = pd.DataFrame({
        "role": ["director"] * 4,
        "person_id": ["nm1"] * 4,
        "credit_year": [2000, 2001, 2005, 2010],
        "n_unique_movie_credits": [2, 1, 3, 1],
    })
    lookup = build_credit_lookup(df)
    prior, same = counts_before_and_same_year(lookup, "director", "nm1", 2005)
    assert prior == 3
    assert same == 3


def test_same_year_not_counted_as_prior():
    df = pd.DataFrame({
        "role": ["writer", "writer"],
        "person_id": ["nm2", "nm2"],
        "credit_year": [1999, 2000],
        "n_unique_movie_credits": [4, 5],
    })
    lookup = build_credit_lookup(df)
    prior, same = counts_before_and_same_year(lookup, "writer", "nm2", 2000)
    assert prior == 4
    assert same == 5


def test_missing_person_returns_none():
    lookup = {}
    prior, same = counts_before_and_same_year(lookup, "actor", "nmX", 2000)
    assert prior is None
    assert same is None
