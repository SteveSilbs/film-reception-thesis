import pandas as pd

from dmc_thesis.phase5m_v17 import (
    build_film_mapping,
    normalize_title,
)


def test_normalize_title():
    assert normalize_title("Alien: Resurrection!") == "alien resurrection"


def test_direct_mapping_preferred():
    bridge = pd.DataFrame({
        "film_key": ["tt1"],
        "film_title": ["Movie"],
        "release_year": [2000],
    })
    master = pd.DataFrame({
        "imdb_id": ["tt1"],
        "title": ["Different title"],
        "release_year": [2000],
    })
    audit, _ = build_film_mapping(bridge, master)
    assert audit.iloc[0]["mapped_imdb_id"] == "tt1"
    assert audit.iloc[0]["mapping_method"] == "direct_film_key_equals_imdb_id"


def test_unique_title_year_fallback():
    bridge = pd.DataFrame({
        "film_key": ["other"],
        "film_title": ["The Movie!"],
        "release_year": [2000],
    })
    master = pd.DataFrame({
        "imdb_id": ["tt9"],
        "title": ["the movie"],
        "release_year": [2000],
    })
    audit, _ = build_film_mapping(bridge, master)
    assert audit.iloc[0]["mapped_imdb_id"] == "tt9"
    assert audit.iloc[0]["mapping_method"] == "unique_normalized_title_year_fallback"


def test_ambiguous_title_year_not_fallback():
    bridge = pd.DataFrame({
        "film_key": ["other"],
        "film_title": ["Same"],
        "release_year": [2000],
    })
    master = pd.DataFrame({
        "imdb_id": ["tt1", "tt2"],
        "title": ["Same", "Same"],
        "release_year": [2000, 2000],
    })
    audit, _ = build_film_mapping(bridge, master)
    assert not bool(audit.iloc[0]["mapped"])
