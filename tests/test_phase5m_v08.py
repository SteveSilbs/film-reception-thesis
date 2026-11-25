import numpy as np
import pandas as pd

from dmc_thesis.phase5m_v08 import (
    bh_adjust,
    metric_block,
)


def test_bh_bounds():
    q = bh_adjust([0.001, 0.02, 0.2, 0.9])
    assert np.all((q >= 0) & (q <= 1))


def test_metric_block():
    g = pd.DataFrame({
        "abs_error__m1": [1.0, 3.0],
        "sq_error__m1": [1.0, 9.0],
        "abs_error__m2": [2.0, 2.0],
        "sq_error__m2": [4.0, 4.0],
    })
    rows = metric_block(g, ["m1", "m2"])
    d = {r["model"]: r for r in rows}
    assert np.isclose(d["m1"]["mae"], 2.0)
    assert np.isclose(d["m1"]["rmse"], np.sqrt(5.0))
    assert np.isclose(d["m2"]["mae"], 2.0)
    assert np.isclose(d["m2"]["rmse"], 2.0)


def test_metric_block_counts_rows():
    g = pd.DataFrame({
        "abs_error__m": [1.0, 2.0, 3.0],
        "sq_error__m": [1.0, 4.0, 9.0],
    })
    r = metric_block(g, ["m"])[0]
    assert r["n_rows"] == 3
