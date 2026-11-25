import numpy as np

from dmc_thesis.phase5m_v06 import (
    basis_values,
    film_fold,
    role_clock_spec,
)


def test_film_fold_is_deterministic():
    a = film_fold("tt123", salt="abc", n_folds=5)
    b = film_fold("tt123", salt="abc", n_folds=5)
    assert a == b
    assert 0 <= a < 5


def test_film_fold_salt_matters_for_some_keys():
    vals1 = [film_fold(f"tt{i}", salt="a", n_folds=5) for i in range(100)]
    vals2 = [film_fold(f"tt{i}", salt="b", n_folds=5) for i in range(100)]
    assert vals1 != vals2


def test_role_clock_spec_and_basis_four_parameters():
    x = np.arange(1, 101, dtype=float)
    spec = role_clock_spec(
        x, lower_q=0.01, upper_q=0.99, knot_qs=[0.25, 0.50, 0.75]
    )
    B = basis_values(x, spec)
    assert B.shape == (100, 4)
    assert np.linalg.matrix_rank(B) == 4


def test_basis_clips_extremes():
    train = np.arange(1, 101, dtype=float)
    spec = role_clock_spec(
        train, lower_q=0.01, upper_q=0.99, knot_qs=[0.25, 0.50, 0.75]
    )
    B1 = basis_values([-1000.0], spec)
    B2 = basis_values([spec["lower_clip"]], spec)
    assert np.allclose(B1, B2)
