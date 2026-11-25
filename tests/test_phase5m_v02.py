import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v02 import (
    as_bool,
    bh_adjust,
    holm_adjust,
    interaction_design,
    stage_design,
    two_way_demean,
)


def test_as_bool():
    s = pd.Series([True, False, "true", "FALSE"])
    assert as_bool(s).tolist() == [True, False, True, False]


def test_stage_design_reference_middle():
    s = pd.Series(["early", "middle", "late"])
    x = stage_design(s)
    assert x["early"].tolist() == [1.0, 0.0, 0.0]
    assert x["late"].tolist() == [0.0, 0.0, 1.0]


def test_interaction_design():
    s = pd.Series(["early","middle","early","late"])
    late = pd.Series([False,False,True,True])
    x = interaction_design(s, late)
    assert x["early_x_late_starter"].tolist() == [0.0,0.0,1.0,0.0]
    assert x["late_x_late_starter"].tolist() == [0.0,0.0,0.0,1.0]


def test_multiple_testing_bounds():
    p = [0.001, 0.02, 0.2, 0.9]
    assert np.all((bh_adjust(p) >= 0) & (bh_adjust(p) <= 1))
    assert np.all((holm_adjust(p) >= 0) & (holm_adjust(p) <= 1))


def test_two_way_demean_group_means():
    df = pd.DataFrame({
        "g1":["a","a","b","b","a","b"],
        "g2":["x","y","x","y","x","y"],
        "v":[1.,2.,3.,5.,4.,7.],
    })
    out, _, _ = two_way_demean(
        df[["v"]].to_numpy(), df["g1"].to_numpy(), df["g2"].to_numpy(),
        tol=1e-12, max_iter=1000
    )
    z = pd.DataFrame({"v":out[:,0],"g1":df["g1"],"g2":df["g2"]})
    assert abs(z.groupby("g1")["v"].mean()).max() < 1e-9
    assert abs(z.groupby("g2")["v"].mean()).max() < 1e-9
