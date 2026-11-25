import numpy as np
import pandas as pd

from dmc_thesis.phase5l_v04 import (
    aggregate_randomization_test,
    stage_from_age_band,
    tied_best_fractional_registry,
)


def test_stage_mapping():
    assert stage_from_age_band("30-34") == "young"
    assert stage_from_age_band("40-44") == "midlife"
    assert stage_from_age_band("65-69") == "older"


def test_tied_best_fractional_weights():
    df = pd.DataFrame({
        "critic_score": [90, 90, 80, 70],
        "age_at_release": [30, 50, 60, 70],
        "age_band": ["30-34","50-54","60-64","70+"],
        "age_stage": ["young","midlife","older","older"],
        "film_key": ["a","b","c","d"],
        "release_year": [2000,2001,2002,2003],
    })
    r = tied_best_fractional_registry(df, outcome="critic_score")
    assert r["n_tied_best_films"] == 2
    assert r["young_best_share"] == 0.5
    assert r["midlife_best_share"] == 0.5
    assert r["older_best_share"] == 0.0
    assert r["best_fractional_mean_age"] == 40.0


def test_null_opportunity_share():
    df = pd.DataFrame({
        "audience_score": [100,90,80,70],
        "age_at_release": [20,30,40,60],
        "age_band": ["<25","30-34","40-44","60-64"],
        "age_stage": ["young","young","midlife","older"],
        "film_key": ["a","b","c","d"],
        "release_year": [2000,2001,2002,2003],
    })
    r = tied_best_fractional_registry(df, outcome="audience_score")
    assert r["young_film_share"] == 0.5
    assert r["young_best_share"] == 1.0
    assert r["young_best_share_excess"] == 0.5


def test_aggregate_randomization_null_zero():
    reg = pd.DataFrame({
        "d": [0.0, 0.0, 0.0],
        "v": [0.1, 0.1, 0.1],
    })
    x = aggregate_randomization_test(reg, value_col="d", variance_col="v")
    assert x["observed_mean_excess"] == 0.0
    assert x["p_value"] == 1.0
