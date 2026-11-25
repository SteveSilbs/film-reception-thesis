import numpy as np

from dmc_thesis.phase5m_v05 import (
    aggregate_randomization_effect,
    fractional_tail_weights,
    gini_mean_difference,
    permutation_variance_stage_contrast,
    permutation_variance_stage_share,
)


def test_fractional_best_tie():
    scores = [90, 90, 80, 70]
    w = fractional_tail_weights(scores, k=1, upper=True)
    assert np.allclose(w, [0.5, 0.5, 0.0, 0.0])
    assert np.isclose(w.sum(), 1.0)


def test_fractional_top2_boundary_tie():
    scores = [100, 90, 90, 80]
    w = fractional_tail_weights(scores, k=2, upper=True)
    assert np.allclose(w, [1.0, 0.5, 0.5, 0.0])
    assert np.isclose(w.sum(), 2.0)


def test_fractional_bottom_tie():
    scores = [10, 10, 20, 30]
    w = fractional_tail_weights(scores, k=1, upper=False)
    assert np.allclose(w, [0.5, 0.5, 0.0, 0.0])


def test_stage_share_randomization_variance_simple():
    stage = [True, False]
    w = [1.0, 0.0]
    # Random stage share is Bernoulli(.5), variance .25.
    assert np.isclose(permutation_variance_stage_share(stage, w), 0.25)


def test_asymmetry_variance_positive():
    stage = [True, True, False, False]
    upper = [1.0, 0.0, 0.0, 0.0]
    lower = [0.0, 0.0, 0.0, 1.0]
    v = permutation_variance_stage_contrast(stage, upper, lower)
    assert v > 0


def test_gini_mean_difference():
    assert np.isclose(gini_mean_difference([0.0, 1.0]), 1.0)
    assert np.isclose(gini_mean_difference([0.0, 1.0, 2.0]), 4.0 / 3.0)


def test_aggregate_randomization_effect_zero():
    out = aggregate_randomization_effect([0.0, 0.0], [0.1, 0.2])
    assert out["mean_effect"] == 0.0
    assert out["p_value"] == 1.0
