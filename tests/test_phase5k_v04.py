import numpy as np
import pandas as pd

from dmc_thesis.phase5k_v04 import standardized_mean_difference, summarize_balance

COVS = (
    "pre_window_acting_film_count",
    "canonical_prior_acting_film_count",
    "canonical_prior_active_year_count",
    "canonical_career_tenure_years",
    "prior_oscar_acting_nominations_1974plus",
)


def test_smd_zero_for_identical_distributions():
    x = pd.Series([1.0, 2.0, 3.0])
    w = pd.Series([1.0, 1.0, 1.0])
    mw, mc, smd = standardized_mean_difference(x, w, x, w)
    assert mw == mc
    assert smd == 0.0


def test_event_weighted_control_mean_not_row_weighted():
    df = pd.DataFrame([
        {"unit_type": "winner", "balance_weight": 1.0, "event_id": "a"},
        {"unit_type": "winner", "balance_weight": 1.0, "event_id": "b"},
        {"unit_type": "control", "balance_weight": 1.0, "event_id": "a"},
        {"unit_type": "control", "balance_weight": 0.5, "event_id": "b"},
        {"unit_type": "control", "balance_weight": 0.5, "event_id": "b"},
    ])
    for col in COVS:
        df[col] = [0, 10, 0, 10, 10]
    out = summarize_balance(df)
    row = out[out["covariate"].eq("pre_window_acting_film_count")].iloc[0]
    assert np.isclose(row["winner_event_weighted_mean"], 5.0)
    assert np.isclose(row["control_event_weighted_mean"], 5.0)


def test_balance_summary_has_five_predeclared_covariates():
    rows = []
    for kind, values in (("winner", [1, 2]), ("control", [1, 2])):
        for i, v in enumerate(values):
            row = {"unit_type": kind, "balance_weight": 1.0, "event_id": str(i)}
            for col in COVS:
                row[col] = v
            rows.append(row)
    out = summarize_balance(pd.DataFrame(rows))
    assert len(out) == 5
    assert (~out["abs_smd_ge_0_10_flag"]).all()


def test_smd_sign_is_winner_minus_control():
    w = pd.Series([3.0, 4.0, 5.0])
    c = pd.Series([1.0, 2.0, 3.0])
    wt = pd.Series([1.0, 1.0, 1.0])
    _, _, smd = standardized_mean_difference(w, wt, c, wt)
    assert smd > 0
