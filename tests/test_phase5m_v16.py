import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v16 import (
    bh_adjust,
    category_dummies,
    two_way_demean,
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
    assert x["novice"].tolist() == [1.0, 0.0, 0.0]


def test_two_way_demean_zero_means():
    d = pd.DataFrame({
        "g1": ["a", "a", "b", "b", "a", "b"],
        "g2": ["x", "y", "x", "y", "x", "y"],
        "v": [1., 2., 4., 7., 5., 8.],
    })
    out, _, _ = two_way_demean(
        d[["v"]].to_numpy(),
        d["g1"],
        d["g2"],
        tol=1e-12,
        max_iter=10000,
    )
    z = pd.DataFrame({"r": out[:, 0], "g1": d["g1"], "g2": d["g2"]})
    assert abs(z.groupby("g1")["r"].mean()).max() < 1e-9
    assert abs(z.groupby("g2")["r"].mean()).max() < 1e-9
