import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v18 import (
    attenuation_percent,
    bh_adjust,
    categorical_dummies,
    experience_age_design,
    two_way_demean,
)


def test_attenuation():
    assert abs(attenuation_percent(2.0, 1.5) - 25.0) < 1e-12
    assert abs(attenuation_percent(2.0, 2.5) + 25.0) < 1e-12


def test_bh():
    q = bh_adjust([0.001, 0.01, 0.2, 0.9, 0.04, 0.5])
    assert np.all((q >= 0) & (q <= 1))
    assert q[0] <= q[1]


def test_categorical_missing_level():
    s = pd.Series(["A", None, "B"])
    x = categorical_dummies(
        s,
        levels=["A", "B"],
        reference="A",
        prefix="x__",
        missing_level="__MISSING__",
    )
    assert "x____MISSING__" in x.columns
    assert x.loc[1, "x____MISSING__"] == 1.0


def test_experience_age_design_reference():
    d = pd.DataFrame({
        "experience_stage": ["novice", "established", "veteran"],
        "age_band": ["35-39", "40-44", "45-49"],
    })
    x = experience_age_design(
        d,
        experience_categories=["novice", "established", "veteran"],
        experience_reference="established",
        age_bands=["35-39", "40-44", "45-49"],
        age_reference="40-44",
    )
    assert "novice" in x.columns
    assert "veteran" in x.columns
    assert not any(c == "experience__established" for c in x.columns)


def test_two_way_demean():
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
