import numpy as np
import pandas as pd

from dmc_thesis.phase5k_v05 import (
    calibrate_bounded_entropy_weights,
    effective_sample_size,
)


def _fixture():
    # Exact real matched-set geometry: 25x1 + 25x2 + 11x3 + 1x4 = 112 controls.
    sizes = [1] * 25 + [2] * 25 + [3] * 11 + [4]
    assert len(sizes) == 62
    assert sum(sizes) == 112

    rows = []
    target = np.array([5.0, 12.0, 8.0, 14.0, 1.0], dtype=float)

    for e, m in enumerate(sizes):
        event = f"E{e:03d}"
        # Add event-level variation so pooled SDs are positive even for singleton-heavy geometry.
        event_shift = (e - 30.5) / 20.0
        wvals = target + np.array(
            [0.3*event_shift, 0.8*event_shift, 0.4*event_shift, event_shift, 0.1*event_shift]
        )

        rows.append(
            {
                "unit_id": f"{event}__winner",
                "event_id": event,
                "unit_type": "winner",
                "balance_weight": 1.0,
                "control_count_in_event": m,
                "pre_window_acting_film_count": wvals[0],
                "canonical_prior_acting_film_count": wvals[1],
                "canonical_prior_active_year_count": wvals[2],
                "canonical_career_tenure_years": wvals[3],
                "prior_oscar_acting_nominations_1974plus": wvals[4],
            }
        )

        if m == 1:
            shifts = [0.0]
        elif m == 2:
            shifts = [-1.0, 1.0]
        elif m == 3:
            shifts = [-1.0, 0.0, 1.0]
        else:
            shifts = [-1.5, -0.5, 0.5, 1.5]

        for j, shift in enumerate(shifts):
            vals = wvals + shift * np.array([0.4, 1.0, 0.6, 1.2, 0.15])
            rows.append(
                {
                    "unit_id": f"{event}__control__{j}",
                    "event_id": event,
                    "unit_type": "control",
                    "balance_weight": 1.0 / m,
                    "control_count_in_event": m,
                    "pre_window_acting_film_count": vals[0],
                    "canonical_prior_acting_film_count": vals[1],
                    "canonical_prior_active_year_count": vals[2],
                    "canonical_career_tenure_years": vals[3],
                    "prior_oscar_acting_nominations_1974plus": vals[4],
                }
            )
    return pd.DataFrame(rows)


def test_effective_sample_size_equal_weights():
    assert np.isclose(effective_sample_size([1, 1, 1, 1]), 4.0)


def test_symmetric_fixture_stays_at_base_weights():
    d = _fixture()
    result, _, _, _, _, base = calibrate_bounded_entropy_weights(d)
    assert result.feasible
    assert result.optimizer_success
    assert np.allclose(result.weights, base, atol=1e-7)


def test_bounded_solution_respects_event_sums():
    d = _fixture()
    result, _, controls, _, _, _ = calibrate_bounded_entropy_weights(d)
    x = controls.copy()
    x["w"] = result.weights
    assert np.allclose(x.groupby("event_id")["w"].sum().to_numpy(dtype=float), 1.0)


def test_multi_control_bounds_hold():
    d = _fixture()
    result, _, controls, _, _, base = calibrate_bounded_entropy_weights(d)
    m = controls["control_count_in_event"].astype(int).to_numpy()
    mask = m > 1
    assert (result.weights[mask] <= 0.80 + 1e-8).all()
    assert ((result.weights[mask] / base[mask]) >= 0.20 - 1e-8).all()
    assert np.allclose(result.weights[~mask], 1.0, atol=1e-10)
