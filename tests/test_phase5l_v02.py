import pandas as pd
import pytest

from dmc_thesis.phase5l_v02 import (
    add_year_standardized_scores,
    creator_age_band_means,
    summarize_creator_balanced,
    validate_score_range,
)


def test_score_range_accepts_valid():
    s = validate_score_range(pd.Series([0, 50, 100, None]), score_min=0, score_max=100, label="x")
    assert s.dropna().tolist() == [0.0, 50.0, 100.0]


def test_score_range_rejects_invalid():
    with pytest.raises(ValueError):
        validate_score_range(pd.Series([50, 101]), score_min=0, score_max=100, label="x")


def test_year_standardization_centers():
    df = pd.DataFrame({
        "film_key": [f"f{i}" for i in range(4)],
        "release_year": [2000]*4,
        "critic_score": [10, 20, 30, 40],
        "audience_score": [40, 50, 60, 70],
    })
    out = add_year_standardized_scores(df, min_films_per_year=2)
    assert abs(out["critic_score_year_z"].mean()) < 1e-12
    assert abs(out["audience_score_year_z"].mean()) < 1e-12


def test_year_standardization_suppresses_sparse_year():
    df = pd.DataFrame({
        "film_key": ["a","b"],
        "release_year": [2000,2000],
        "critic_score": [10,20],
        "audience_score": [40,50],
    })
    out = add_year_standardized_scores(df, min_films_per_year=3)
    assert out["critic_score_year_z"].isna().all()


def test_creator_balanced_equal_creator_weight():
    bridge = pd.DataFrame({
        "person_id": ["p1","p1","p1","p2"],
        "role": ["director"]*4,
        "film_key": ["a","b","c","d"],
        "age_band": ["40-44"]*4,
        "release_year": [2000,2001,2002,2003],
        "critic_score": [100,100,100,0],
        "audience_score": [100,100,100,0],
        "score_gap": [0,0,0,0],
        "absolute_score_gap": [0,0,0,0],
        "critic_score_year_z": [1,1,1,-1],
        "audience_score_year_z": [1,1,1,-1],
    })
    support = pd.DataFrame({
        "person_id": ["p1","p2"],
        "role": ["director","director"],
        "primary_support_eligible": [True,True],
    })
    measures = ["critic_score","audience_score","score_gap","absolute_score_gap","critic_score_year_z","audience_score_year_z"]
    cb = creator_age_band_means(bridge, support, measures=measures, primary_support_only=True)
    prof = summarize_creator_balanced(cb, age_band_order=["40-44"], measures=measures)
    x = prof[(prof["role"]=="director") & (prof["measure"]=="critic_score")]
    assert float(x.iloc[0]["mean_of_creator_means"]) == 50.0
