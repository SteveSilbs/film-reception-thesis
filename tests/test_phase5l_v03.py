import numpy as np
import pandas as pd

from dmc_thesis.phase5l_v03 import (
    bh_adjust,
    holm_adjust,
    stage_from_age_band,
    two_way_demean,
)


def test_stage_mapping():
    assert stage_from_age_band("<25") == "young"
    assert stage_from_age_band("30-34") == "young"
    assert stage_from_age_band("35-39") == "midlife"
    assert stage_from_age_band("50-54") == "midlife"
    assert stage_from_age_band("55-59") == "older"
    assert stage_from_age_band("70+") == "older"


def test_bh_monotone_and_bounds():
    p = np.array([0.001, 0.02, 0.2, 0.9])
    q = bh_adjust(p)
    assert np.all((q >= 0) & (q <= 1))
    assert q[0] <= q[1] <= q[2] <= q[3]


def test_holm_bounds():
    p = np.array([0.001, 0.02, 0.2, 0.9])
    q = holm_adjust(p)
    assert np.all((q >= 0) & (q <= 1))
    assert q[0] >= p[0]


def test_two_way_demean_zero_group_means():
    df = pd.DataFrame({
        "g1": ["a","a","b","b","c","c","a","b","c"],
        "g2": ["x","y","x","y","x","y","x","y","x"],
        "v1": [1,2,3,4,5,7,2,5,8],
        "v2": [2,1,4,3,8,6,3,4,9],
    })
    arr, _, _ = two_way_demean(
        df[["v1","v2"]].to_numpy(float),
        df["g1"].to_numpy(),
        df["g2"].to_numpy(),
        tol=1e-12,
        max_iter=1000,
    )
    out = pd.DataFrame(arr, columns=["v1","v2"])
    out["g1"] = df["g1"]
    out["g2"] = df["g2"]
    assert np.abs(out.groupby("g1")[["v1","v2"]].mean().to_numpy()).max() < 1e-9
    assert np.abs(out.groupby("g2")[["v1","v2"]].mean().to_numpy()).max() < 1e-9
