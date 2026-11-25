from __future__ import annotations

import pandas as pd
import pytest

from dmc_thesis.phase1a import (
    PHASE1A_V01_VERSION,
    aggregate_imdb_person_links_v01,
    assert_phase1a_v01_target_free_columns,
    attach_phase0_safe_metadata_v01,
    build_imdb_person_links_v01,
    build_phase1a_metadata_backbone_v01,
    normalize_mpa_rating,
    phase1a_v01_conflict_summary,
    phase1a_v01_quarantined_fields,
    principal_cast_to_person_links,
    release_season,
    title_crew_to_person_links,
)


def _phase0() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "film_id": ["f1", "f2"],
            "title": ["Film One", "Film Two"],
            "mpa_rating_raw": ["PG13", None],
            "rating_contents_raw": ["['Language', 'Peril']", None],
            "release_date_theaters": pd.to_datetime(["2019-06-14", "2020-01-03"]),
            "runtime_minutes": [101.0, 88.0],
            "genres_raw": ["Drama, Romance", "Comedy"],
            "original_language_raw": ["English", "French (France)"],
            "director_raw": ["Dir One", "Dir Two"],
            "writer_raw": ["Writer One,Writer Two", "Writer Three"],
            "distributor_raw": ["Dist A", None],
            "sound_mix_raw": ["Dolby", None],
            # Targets and quarantined source metadata exist in Phase 0 but must not be attached.
            "critic_score": [70.0, 80.0],
            "audience_score": [65.0, 82.0],
            "box_office_raw": ["$1M", "$2M"],
            "release_date_streaming": pd.to_datetime(["2019-09-01", "2020-03-01"]),
        }
    )


def _scope() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "film_id": ["f1", "f2"],
            "title": ["Film One", "Film Two"],
            "release_date_theaters": pd.to_datetime(["2019-06-14", "2020-01-03"]),
            "runtime_minutes": [101.0, 88.0],
            "genres_raw": ["Drama, Romance", "Comedy"],
            "original_language_raw": ["English", "French (France)"],
            "director_raw": ["Dir One", "Dir Two"],
            "writer_raw": ["Writer One,Writer Two", "Writer Three"],
            "phase0b_v082_effective_imdb_id": ["tt0000001", "tt0000002"],
            "phase0b_v082_provisional_in_scope": [True, True],
            "phase0b_v082_identity_source": ["auto", "auto"],
            "phase0b_v082_identity_override_applied": [False, False],
            "phase0b_v082_feature_status": ["feature_confirmed_imdb_movie_gt40"] * 2,
            "phase0b_v082_tmdb_release_status": ["us_theatrical_documented_tmdb_type_2_or_3"] * 2,
            "phase0b_v082_imdb_start_year": [2019, 2020],
            "phase0b_v082_imdb_runtime_minutes": [100.0, 88.0],
            "phase0b_v082_imdb_genres": ["Drama,Romance", "Comedy"],
            "phase0b_v082_imdb_primary_title": ["Film One", "Film Two"],
            "phase0b_v082_imdb_original_title": ["Film One", "Film Two"],
            "phase0b_v082_tmdb_movie_id": [11, 22],
            "phase0b_v082_tmdb_first_us_theatrical_date": ["2019-06-14", "2020-01-10"],
            "phase0b_v082_tmdb_us_limited_theatrical_count": [0, 1],
            "phase0b_v082_tmdb_us_wide_theatrical_count": [1, 0],
        }
    )


def _person_links() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "film_id": ["f1", "f1", "f1", "f2"],
            "imdb_id": ["tt0000001", "tt0000001", "tt0000001", "tt0000002"],
            "person_id": ["nm1", "nm2", "nm3", "nm4"],
            "person_name": ["Director One", "Writer One", "Actor One", "Director Two"],
            "credit_role": ["director", "writer", "principal_cast", "director"],
            "credit_category": ["director", "writer", "actor", "director"],
            "credit_order": [1, 1, 1, 1],
            "birth_year": pd.array([1970, 1980, 1990, 1960], dtype="Int64"),
            "death_year": pd.array([None, None, None, None], dtype="Int64"),
            "primary_professions": ["director", "writer", "actor", "director"],
            "phase1a_person_link_version": [PHASE1A_V01_VERSION] * 4,
        }
    )


def test_phase1a_target_guard_rejects_outcomes_and_postrelease_fields():
    with pytest.raises(ValueError):
        assert_phase1a_v01_target_free_columns(["runtime_minutes", "critic_score"])
    with pytest.raises(ValueError):
        assert_phase1a_v01_target_free_columns(["genre", "box_office_raw"])
    with pytest.raises(ValueError):
        assert_phase1a_v01_target_free_columns(["release_date_streaming"])


def test_phase1a_target_guard_allows_safe_metadata():
    assert_phase1a_v01_target_free_columns(
        ["runtime_minutes_primary", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_count"]
    )


def test_attach_phase0_safe_metadata_never_attaches_targets_or_quarantined_fields():
    got = attach_phase0_safe_metadata_v01(_scope(), _phase0())
    assert "critic_score" not in got.columns
    assert "audience_score" not in got.columns
    assert "box_office_raw" not in got.columns
    assert "release_date_streaming" not in got.columns
    assert got["mpa_rating_raw"].tolist()[0] == "PG13"


def test_attach_phase0_safe_metadata_stops_on_conflicting_preexisting_source_field():
    scope = _scope()
    scope.loc[0, "runtime_minutes"] = 999
    with pytest.raises(ValueError, match="runtime_minutes disagrees"):
        attach_phase0_safe_metadata_v01(scope, _phase0())


def test_mpa_and_season_normalization():
    assert normalize_mpa_rating("PG13") == "PG-13"
    assert normalize_mpa_rating("unrated") == "NR"
    assert normalize_mpa_rating(None) == "<missing>"
    assert release_season(1) == "winter"
    assert release_season(6) == "summer"
    assert release_season(10) == "fall"


def test_title_crew_and_principal_links_are_role_explicit():
    crew = pd.DataFrame(
        {"tconst": ["tt1"], "directors": ["nm1,nm2"], "writers": ["nm3"]}
    )
    crew_links = title_crew_to_person_links(crew)
    assert crew_links["credit_role"].tolist() == ["director", "director", "writer"]
    assert crew_links["credit_order"].tolist() == [1, 2, 1]

    principals = pd.DataFrame(
        {"tconst": ["tt1"], "ordering": [1], "nconst": ["nm4"], "category": ["actor"]}
    )
    cast_links = principal_cast_to_person_links(principals)
    assert cast_links.loc[0, "credit_role"] == "principal_cast"
    assert cast_links.loc[0, "credit_category"] == "actor"


def test_build_imdb_person_links_maps_film_and_names():
    scope = pd.DataFrame(
        {"film_id": ["f1"], "phase0b_v082_effective_imdb_id": ["tt1"]}
    )
    crew = pd.DataFrame({"tconst": ["tt1"], "directors": ["nm1"], "writers": ["nm2"]})
    principals = pd.DataFrame(
        {"tconst": ["tt1"], "ordering": [1], "nconst": ["nm3"], "category": ["actor"]}
    )
    names = pd.DataFrame(
        {
            "person_id": ["nm1", "nm2", "nm3"],
            "person_name": ["D", "W", "A"],
            "birth_year": pd.array([1970, 1980, 1990], dtype="Int64"),
            "death_year": pd.array([None, None, None], dtype="Int64"),
            "primary_professions": ["director", "writer", "actor"],
        }
    )
    got = build_imdb_person_links_v01(scope, crew, principals, names)
    assert len(got) == 3
    assert set(got["film_id"]) == {"f1"}
    assert set(got["person_name"]) == {"D", "W", "A"}


def test_person_link_aggregation_counts_roles_and_known_birth_years():
    agg = aggregate_imdb_person_links_v01(_person_links())
    f1 = agg.set_index("film_id").loc["f1"]
    assert f1["imdb_director_count"] == 1
    assert f1["imdb_writer_count"] == 1
    assert f1["imdb_principal_cast_count"] == 1
    assert f1["imdb_principal_cast_birth_year_known_count"] == 1


def test_phase1a_backbone_is_one_row_per_film_and_target_free():
    scope_rt = attach_phase0_safe_metadata_v01(_scope(), _phase0())
    got = build_phase1a_metadata_backbone_v01(scope_rt, _person_links())
    assert len(got) == 2
    assert got["film_id"].is_unique
    assert got["imdb_id"].is_unique
    assert got.loc[got["film_id"].eq("f1"), "runtime_minutes_primary"].iloc[0] == 100
    assert got.loc[got["film_id"].eq("f1"), "mpa_rating"].iloc[0] == "PG-13"
    assert got.loc[got["film_id"].eq("f2"), "tmdb_us_theatrical_pattern"].iloc[0] == "limited_only"
    assert not any("critic_score" in c for c in got.columns)
    assert not any("audience_score" in c for c in got.columns)
    assert not any("box_office" in c for c in got.columns)


def test_cross_source_conflict_queue_flags_only_severe_thresholds():
    scope_rt = attach_phase0_safe_metadata_v01(_scope(), _phase0())
    backbone = build_phase1a_metadata_backbone_v01(scope_rt, _person_links())
    summary, queue = phase1a_v01_conflict_summary(backbone)
    assert set(summary["diagnostic"]) == {
        "runtime_abs_diff_minutes",
        "release_year_abs_diff",
        "release_date_rt_minus_tmdb_days",
    }
    # f2 has a seven-day RT/TMDB difference, equal to (not above) the moderate threshold.
    assert queue.empty


def test_quarantine_registry_explicitly_lists_box_office_and_targets():
    q = phase1a_v01_quarantined_fields()
    values = " ".join(q["field_or_family"].astype(str).tolist()).casefold()
    assert "critic_score" in values
    assert "audience_score" in values
    assert "box_office_raw" in values
    assert "release_date_streaming" in values
