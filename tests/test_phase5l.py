import pandas as pd
import pytest

from dmc_thesis.phase5l import (
    age_band_label,
    assert_outcome_blind_columns,
    creator_support_table,
    normalize_role_classes,
)


def test_role_actor():
    assert normalize_role_classes("actor", actor_tokens=["actor","actress","cast"], director_tokens=["director"], writer_tokens=["writer"]) == ["actor"]


def test_role_actress_maps_actor():
    assert normalize_role_classes("actress", actor_tokens=["actor","actress"], director_tokens=["director"], writer_tokens=["writer"]) == ["actor"]


def test_role_director_writer_combined():
    assert normalize_role_classes(
        "director / writer",
        actor_tokens=["actor","actress"],
        director_tokens=["director"],
        writer_tokens=["writer"],
    ) == ["director", "writer"]


@pytest.mark.parametrize(
    "age,label",
    [(0,"<25"),(24,"<25"),(25,"25-29"),(34,"30-34"),(35,"35-39"),
     (49,"45-49"),(50,"50-54"),(69,"65-69"),(70,"70+"),(100,"70+")],
)
def test_age_bands(age, label):
    assert age_band_label(age) == label


def test_invalid_age_bands():
    assert age_band_label(-1) is None
    assert age_band_label(101) is None
    assert age_band_label(None) is None


def test_outcome_blind_columns_reject_scores():
    with pytest.raises(AssertionError):
        assert_outcome_blind_columns(["film_id", "critic_score"], ["critic_score", "audience_score"])


def test_creator_support_freeze():
    df = pd.DataFrame({
        "person_id": ["nm1"] * 5,
        "role": ["director"] * 5,
        "film_key": ["a","b","c","d","e"],
        "release_year": [2000,2003,2006,2009,2010],
        "age_at_release": [30,33,36,39,40],
        "age_band": ["30-34","30-34","35-39","35-39","40-44"],
        "person_name": ["X"] * 5,
        "birth_year": [1970] * 5,
    })
    s = creator_support_table(
        df,
        primary_min_films=5,
        primary_min_span_years=10,
        primary_min_age_bands=2,
        stayer_min_films=8,
        stayer_min_span_years=15,
        stayer_min_age_bands=3,
    )
    assert bool(s.loc[0, "primary_support_eligible"]) is True
    assert bool(s.loc[0, "stayer_support_eligible"]) is False
