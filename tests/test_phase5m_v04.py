import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v04 import (
    age_band_dummies,
    bh_adjust,
    category_dummies,
    holm_adjust,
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
    assert x["veteran"].tolist() == [0.0, 0.0, 1.0]


def test_true_career_prefixed_dummies():
    s = pd.Series(["early", "middle", "late"])
    x = category_dummies(
        s,
        categories=["early", "middle", "late"],
        reference="middle",
        prefix="career__",
    )
    assert list(x.columns) == ["career__early", "career__late"]


def test_age_band_reference_40_44():
    s = pd.Series(["35-39", "40-44", "45-49"])
    x = age_band_dummies(s, reference="40-44")
    assert "ageband__40-44" not in x.columns
    assert x.loc[1].sum() == 0.0


def test_multiple_testing_bounds():
    p = [0.001, 0.02, 0.3, 0.8]
    assert np.all((bh_adjust(p) >= 0) & (bh_adjust(p) <= 1))
    assert np.all((holm_adjust(p) >= 0) & (holm_adjust(p) <= 1))


def test_two_way_demean_zero_group_means():
    d = pd.DataFrame({
        "g1": ["a","a","b","b","a","b"],
        "g2": ["x","y","x","y","x","y"],
        "v": [1.,2.,4.,7.,5.,8.],
    })
    out, _, _ = two_way_demean(
        d[["v"]].to_numpy(), d["g1"].to_numpy(), d["g2"].to_numpy(),
        tol=1e-12, max_iter=1000,
    )
    z = pd.DataFrame({"v": out[:,0], "g1": d["g1"], "g2": d["g2"]})
    assert abs(z.groupby("g1")["v"].mean()).max() < 1e-9
    assert abs(z.groupby("g2")["v"].mean()).max() < 1e-9


def test_focal_novice_design_is_present():
    s = pd.Series(["novice", "established"])
    x = category_dummies(
        s,
        categories=["novice", "established", "veteran"],
        reference="established",
    )
    assert "novice" in x.columns


def test_v041_solver_hotfix_preserves_tolerance():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(
        (root / "config/phase5m_experience_cross_clock_v04.yaml").read_text(encoding="utf-8")
    )
    assert float(cfg["inference"]["demean_tolerance"]) == 1.0e-10
    assert int(cfg["inference"]["demean_max_iter"]) == 10000
