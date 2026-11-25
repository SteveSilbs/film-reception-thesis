import numpy as np
import pandas as pd

from dmc_thesis.config import get_project_config
from dmc_thesis.labels import (
    AUDIENCE_HIGHER,
    AUDIENCE_POSITIVE_CRITICS_NEGATIVE,
    BOTH_NEGATIVE,
    BOTH_POSITIVE,
    CRITIC_HIGHER,
    CRITICS_POSITIVE_AUDIENCE_NEGATIVE,
    SIMILAR_RECEPTION,
    add_configured_target_columns,
    classify_gap_direction,
    classify_polarity,
    polarization_direction,
)


def test_classify_gap_threshold_10():
    gaps = np.array([-20, -10, -9.9, 0, 9.9, 10, 20])
    labels = classify_gap_direction(gaps, threshold=10)
    assert labels.tolist() == [
        CRITIC_HIGHER,
        SIMILAR_RECEPTION,
        SIMILAR_RECEPTION,
        SIMILAR_RECEPTION,
        SIMILAR_RECEPTION,
        SIMILAR_RECEPTION,
        AUDIENCE_HIGHER,
    ]


def test_polarity_60_boundary():
    audience = np.array([60, 59, 60, 59])
    critic = np.array([60, 59, 59, 60])
    labels = classify_polarity(audience, critic, positive_threshold=60)
    assert labels.tolist() == [
        BOTH_POSITIVE,
        BOTH_NEGATIVE,
        AUDIENCE_POSITIVE_CRITICS_NEGATIVE,
        CRITICS_POSITIVE_AUDIENCE_NEGATIVE,
    ]


def test_polarization_direction():
    polarity = np.array([
        BOTH_POSITIVE,
        BOTH_NEGATIVE,
        AUDIENCE_POSITIVE_CRITICS_NEGATIVE,
        CRITICS_POSITIVE_AUDIENCE_NEGATIVE,
    ], dtype=object)
    out = polarization_direction(polarity)
    assert out.tolist() == [
        "not_polarized",
        "not_polarized",
        AUDIENCE_POSITIVE_CRITICS_NEGATIVE,
        CRITICS_POSITIVE_AUDIENCE_NEGATIVE,
    ]


def test_large_gap_does_not_imply_polarization():
    config = get_project_config()
    df = pd.DataFrame({"critic_score": [28, 40], "audience_score": [59, 75]})
    out = add_configured_target_columns(df, config)
    assert out.loc[0, "gap_direction_class"] == AUDIENCE_HIGHER
    assert out.loc[0, "polarity_class"] == BOTH_NEGATIVE
    assert not bool(out.loc[0, "is_polarized"])
    assert out.loc[1, "polarity_class"] == AUDIENCE_POSITIVE_CRITICS_NEGATIVE
    assert bool(out.loc[1, "is_polarized"])


def test_configured_targets_include_all_sensitivity_columns():
    config = get_project_config()
    df = pd.DataFrame({"critic_score": [20, 50, 80], "audience_score": [80, 50, 20]})
    out = add_configured_target_columns(df, config)
    for threshold in config["target"]["sensitivity_gap_thresholds_points"]:
        assert f"gap_direction_t{threshold}" in out.columns
    primary = config["target"]["primary_gap_threshold_points"]
    assert out["gap_direction_class"].tolist() == out[f"gap_direction_t{primary}"].tolist()
