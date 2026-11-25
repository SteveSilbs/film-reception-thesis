import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v07 import (
    basis_values,
    bh_adjust,
    metrics,
    predict_creator_baseline,
    within_creator_transform,
)


def test_basis_four_columns():
    spec = {
        "lower_clip": 0.0,
        "upper_clip": 100.0,
        "center": 50.0,
        "scale_iqr": 50.0,
        "knots": [25.0, 50.0, 75.0],
    }
    B = basis_values([0, 25, 50, 75, 100], spec)
    assert B.shape == (5, 4)


def test_within_creator_means_zero():
    y = np.array([1., 3., 10., 14.])
    X = np.array([[1.], [3.], [2.], [6.]])
    creators = ["a", "a", "b", "b"]
    yr, Xr = within_creator_transform(y, X, creators)
    d = pd.DataFrame({"creator": creators, "yr": yr, "xr": Xr[:,0]})
    assert abs(d.groupby("creator")["yr"].mean()).max() < 1e-12
    assert abs(d.groupby("creator")["xr"].mean()).max() < 1e-12


def test_creator_baseline_uses_train_only():
    train = pd.DataFrame({
        "person_id": ["a", "a", "b", "b"],
        "y": [1.0, 3.0, 10.0, 14.0],
    })
    test = pd.DataFrame({"person_id": ["a", "b"]})
    pred, means = predict_creator_baseline(train, test, outcome="y")
    assert np.allclose(pred, [2.0, 12.0])


def test_metrics():
    y = [0.0, 1.0]
    p = [0.0, 0.0]
    m = metrics(y, p, r2_reference_mean=0.5)
    assert np.isclose(m["mae"], 0.5)
    assert np.isclose(m["rmse"], np.sqrt(0.5))


def test_bh_bounds():
    q = bh_adjust([0.001, 0.02, 0.2, 0.9])
    assert np.all((q >= 0) & (q <= 1))
