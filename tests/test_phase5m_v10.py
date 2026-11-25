import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v10 import (
    bh_adjust,
    category_dummies,
    linear_combination,
    two_way_demean,
)


def test_experience_dummies_reference_established():
    s = pd.Series(["novice", "established", "veteran"])
    x = category_dummies(
        s,
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    assert list(x.columns) == ["novice", "veteran"]
    assert x["novice"].tolist() == [1.0, 0.0, 0.0]


def test_two_way_demean_zero_group_means():
    d = pd.DataFrame({
        "g1": ["a","a","b","b","a","b"],
        "g2": ["x","y","x","y","x","y"],
        "v": [1.,2.,4.,7.,5.,8.],
    })
    out, _, _ = two_way_demean(
        d[["v"]].to_numpy(),
        d["g1"].to_numpy(),
        d["g2"].to_numpy(),
        tol=1e-12,
        max_iter=1000,
    )
    z = pd.DataFrame({"v": out[:,0], "g1": d["g1"], "g2": d["g2"]})
    assert abs(z.groupby("g1")["v"].mean()).max() < 1e-9
    assert abs(z.groupby("g2")["v"].mean()).max() < 1e-9


def test_bh_bounds():
    q = bh_adjust([0.001, 0.02, 0.2, 0.9])
    assert np.all((q >= 0) & (q <= 1))


def test_linear_combination():
    coef = pd.DataFrame({
        "term": ["reception_z", "reception_x_novice"],
        "estimate_probability": [0.02, 0.01],
    })
    cov = np.array([[0.0001, 0.0], [0.0, 0.0004]])
    out = linear_combination(
        coef,
        cov,
        ["reception_z", "reception_x_novice"],
        {"reception_z": 1.0, "reception_x_novice": 1.0},
    )
    assert np.isclose(out["estimate_probability"], 0.03)
    assert np.isclose(out["estimate_percentage_points"], 3.0)
