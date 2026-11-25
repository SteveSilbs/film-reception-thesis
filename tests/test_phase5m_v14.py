import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v14 import (
    bh_adjust,
    build_sparse_propensity_matrix,
    fit_sparse_logistic,
    weight_summary,
)


def synthetic_df():
    return pd.DataFrame({
        "person_id": ["a","a","b","b","c","c","d","d"],
        "prior_release_year": [2000,2001,2000,2001,2000,2001,2000,2001],
        "prior_experience_stage": ["novice","established"] * 4,
        "prior_age_band": ["30-34","35-39"] * 4,
        "prior_true_career_stage": ["early","middle"] * 4,
        "rec": [-1.2,0.2,-0.5,1.0,-1.0,0.8,-0.2,1.2],
        "y": [0,1,0,1,0,1,1,1],
    })


def test_sparse_design_has_expected_rows():
    d = synthetic_df()
    X, meta = build_sparse_propensity_matrix(
        d,
        reception_col="rec",
        experience_categories=["novice","established","veteran"],
        age_categories=["30-34","35-39"],
        career_categories=["early","middle","late"],
    )
    assert X.shape[0] == len(d)
    assert X.shape[1] == meta["n_features"]
    assert meta["n_creator_levels"] == 4


def test_logistic_probabilities_bounded():
    d = synthetic_df()
    X, _ = build_sparse_propensity_matrix(
        d,
        reception_col="rec",
        experience_categories=["novice","established","veteran"],
        age_categories=["30-34","35-39"],
        career_categories=["early","middle","late"],
    )
    _, p, diag = fit_sparse_logistic(
        X, d["y"],
        C=1.0, solver="saga", max_iter=10000, tol=1e-8,
        fit_intercept=True, random_state=123,
    )
    assert np.all((p > 0) & (p < 1))
    assert len(p) == len(d)


def test_weight_summary():
    r = weight_summary([0.5, 1.0, 1.5, 2.0])
    assert 0 < r["ess_fraction"] <= 1
    assert r["p99"] <= r["max"]


def test_bh_bounds():
    q = bh_adjust([0.001, 0.02, 0.2, 0.9])
    assert np.all((q >= 0) & (q <= 1))
