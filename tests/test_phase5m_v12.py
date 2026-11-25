import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v12 import (
    bh_adjust,
    category_dummies,
    weighted_two_way_demean,
)


def test_bh_bounds():
    q = bh_adjust([0.001, 0.02, 0.2, 0.9])
    assert np.all((q >= 0) & (q <= 1))


def test_category_reference():
    s = pd.Series(["novice", "established", "veteran"])
    x = category_dummies(
        s,
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    assert list(x.columns) == ["novice", "veteran"]


def test_weighted_two_way_demean_weighted_group_means_zero():
    d = pd.DataFrame({
        "g1": ["a", "a", "b", "b", "a", "b"],
        "g2": ["x", "y", "x", "y", "x", "y"],
        "v": [1., 2., 4., 7., 5., 8.],
        "w": [1., 2., 1., 3., 2., 1.],
    })
    out, _, _ = weighted_two_way_demean(
        d[["v"]].to_numpy(),
        d["g1"],
        d["g2"],
        weights=d["w"],
        tol=1e-12,
        max_iter=10000,
    )
    z = d.copy()
    z["r"] = out[:, 0]
    for group in ["g1", "g2"]:
        for _, g in z.groupby(group):
            assert abs(np.average(g["r"], weights=g["w"])) < 1e-9


def test_weighted_demean_equal_weights_matches_group_zero_condition():
    d = pd.DataFrame({
        "g1": ["a","a","b","b"],
        "g2": ["x","y","x","y"],
        "v": [1.,3.,8.,10.],
    })
    out, _, _ = weighted_two_way_demean(
        d[["v"]].to_numpy(),
        d["g1"], d["g2"],
        weights=np.ones(len(d)),
        tol=1e-12, max_iter=10000,
    )
    z = pd.DataFrame({"r": out[:,0], "g1": d["g1"], "g2": d["g2"]})
    assert abs(z.groupby("g1")["r"].mean()).max() < 1e-9
    assert abs(z.groupby("g2")["r"].mean()).max() < 1e-9
