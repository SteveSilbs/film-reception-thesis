import pandas as pd

from dmc_thesis.phase5m_v13 import (
    matched_target_support,
    trigger_rows,
)


def test_trigger_rows():
    d = pd.DataFrame({
        "den_prediction_clip_share": [0.05, 0.11, 0.50]
    })
    out = trigger_rows(d, 0.10)
    assert out["triggered_bounded_model_sensitivity"].tolist() == [False, True, True]


def test_matched_target_support():
    d = pd.DataFrame({
        "role": ["actor", "actor", "director", "writer"],
        "person_id": ["a", "a", "d", "w"],
        "film_key": ["f1", "f2", "f3", "f4"],
        "experience_stage": ["novice", "established", "novice", "established"],
        "v12_primary_target_row": [True, True, True, True],
    })
    out = matched_target_support(d)
    actor = out[out["role"] == "actor"].iloc[0]
    assert actor["target_rows"] == 2
    assert actor["target_creators"] == 1
    assert actor["novice_rows"] == 1
    assert actor["established_rows"] == 1


def test_support_ignores_non_target_rows():
    d = pd.DataFrame({
        "role": ["actor", "actor"],
        "person_id": ["a", "a"],
        "film_key": ["f1", "f2"],
        "experience_stage": ["novice", "established"],
        "v12_primary_target_row": [True, False],
    })
    out = matched_target_support(d)
    actor = out[out["role"] == "actor"].iloc[0]
    assert actor["target_rows"] == 1
    assert actor["established_rows"] == 0
