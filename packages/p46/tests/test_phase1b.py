from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase1b import (
    PHASE1B_V01_VERSION,
    build_corpus_relative_person_features_v01,
    build_phase1b_core_predictor_matrix_v01,
    build_phase1b_feature_candidates_v01,
    build_predictor_eligibility_registry_v01,
    genre_feature_map,
    normalize_language_base,
    normalize_mpa_group,
)


def _backbone() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "film_id": ["f1", "f2", "f3", "f4"],
            "imdb_id": ["tt1", "tt2", "tt3", "tt4"],
            "release_date_us_rt": pd.to_datetime(
                ["2000-01-01", "2001-06-15", "2001-06-15", "2005-12-01"]
            ),
            "release_date_us_tmdb_first": pd.to_datetime(
                ["2025-10-12", "2001-06-15", "2001-06-15", "2005-12-01"]
            ),
            "runtime_minutes_primary": [90.0, 100.0, 110.0, 120.0],
            "genres_rt": ["Drama|Romance", "Comedy", "Drama|Comedy", "Horror"],
            "genre_count_rt": pd.array([2, 1, 2, 1], dtype="Int64"),
            "original_language": ["English", "French (France)", "<missing>", "English (UK)"],
            "mpa_rating": ["PG-13", "<missing>", "TVMA", "R"],
            "rating_contents": ["Language|Peril", "", "Violence|Drug Use", "Sexual Content|Nudity"],
            "rating_contents_count": pd.array([2, 0, 2, 2], dtype="Int64"),
            "distributor": ["Dist A", "<missing>", "Dist B", "Dist A"],
            "tmdb_us_theatrical_pattern": [
                "theatrical_only",
                "limited_only",
                "limited_and_theatrical",
                "theatrical_only",
            ],
            "imdb_director_count": pd.array([1, 1, 1, 1], dtype="Int64"),
            "imdb_writer_count": pd.array([1, 1, 0, 1], dtype="Int64"),
            "imdb_principal_cast_count": pd.array([2, 2, 1, 2], dtype="Int64"),
            # Phase 1A target guard should allow these safe diagnostics to coexist in input.
            "sound_mix": ["Dolby", "<missing>", "Stereo", "Dolby"],
            "phase1a_metadata_version": ["v"] * 4,
        }
    )


def _links() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "film_id": [
                "f1", "f1", "f1", "f1",
                "f2", "f2", "f2", "f2",
                "f3", "f3",
                "f4", "f4", "f4", "f4",
            ],
            "imdb_id": [
                "tt1", "tt1", "tt1", "tt1",
                "tt2", "tt2", "tt2", "tt2",
                "tt3", "tt3",
                "tt4", "tt4", "tt4", "tt4",
            ],
            "person_id": [
                "d1", "w1", "a1", "a2",
                "d1", "w2", "a1", "a3",
                "d1", "a1",
                "d1", "w1", "a1", "a4",
            ],
            "person_name": ["x"] * 14,
            "credit_role": [
                "director", "writer", "principal_cast", "principal_cast",
                "director", "writer", "principal_cast", "principal_cast",
                "director", "principal_cast",
                "director", "writer", "principal_cast", "principal_cast",
            ],
            "credit_category": [
                "director", "writer", "actor", "actress",
                "director", "writer", "actor", "actor",
                "director", "actor",
                "director", "writer", "actor", "actor",
            ],
            "credit_order": [1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2],
            "birth_year": pd.array(
                [1970, 1975, 1980, None, 1970, 1980, 1980, 1990, 1970, 1980, 1970, 1975, 1980, 1995],
                dtype="Int64",
            ),
            "death_year": pd.array([None] * 14, dtype="Int64"),
            "primary_professions": ["x"] * 14,
            "phase1a_person_link_version": ["v"] * 14,
        }
    )


def test_language_normalization_strips_only_trailing_region():
    assert normalize_language_base("English (UK)") == "English"
    assert normalize_language_base("French (France)") == "French"
    assert normalize_language_base("Japanese") == "Japanese"
    assert normalize_language_base(None) == "<missing>"


def test_mpa_group_preserves_standard_levels_and_groups_anomalies():
    assert normalize_mpa_group("PG13") == "PG-13"
    assert normalize_mpa_group("NC17") == "NC-17"
    assert normalize_mpa_group("R") == "R"
    assert normalize_mpa_group("TVMA") == "other"
    assert normalize_mpa_group("<missing>") == "unrated_or_missing"


def test_genre_feature_map_is_deterministic_and_multilabel():
    mapping = genre_feature_map(_backbone())
    assert mapping["genre_comedy"] == "Comedy"
    assert mapping["genre_drama"] == "Drama"
    assert mapping["genre_romance"] == "Romance"
    assert list(mapping) == sorted(mapping, key=lambda c: (mapping[c].casefold(), mapping[c]))


def test_temporal_prior_features_count_only_strictly_earlier_releases():
    got = build_corpus_relative_person_features_v01(_backbone(), _links()).set_index("film_id")
    # d1 directs all four films. f1 has no prior film; f2 and f3 are same-day ties and both
    # see only f1; f4 sees f1, f2, and f3.
    assert got.loc["f1", "director_prior_corpus_films_max"] == 0
    assert got.loc["f2", "director_prior_corpus_films_max"] == 1
    assert got.loc["f3", "director_prior_corpus_films_max"] == 1
    assert got.loc["f4", "director_prior_corpus_films_max"] == 3


def test_adding_future_credit_does_not_change_earlier_career_features():
    base = build_corpus_relative_person_features_v01(_backbone(), _links()).set_index("film_id")
    extra = _backbone().iloc[[0]].copy()
    extra.loc[:, "film_id"] = "f5"
    extra.loc[:, "imdb_id"] = "tt5"
    extra.loc[:, "release_date_us_rt"] = pd.Timestamp("2010-01-01")
    extra.loc[:, "release_date_us_tmdb_first"] = pd.Timestamp("2030-01-01")
    future_backbone = pd.concat([_backbone(), extra], ignore_index=True)
    future_links = pd.concat(
        [
            _links(),
            pd.DataFrame(
                {
                    "film_id": ["f5"],
                    "imdb_id": ["tt5"],
                    "person_id": ["d1"],
                    "person_name": ["x"],
                    "credit_role": ["director"],
                    "credit_category": ["director"],
                    "credit_order": [1],
                    "birth_year": pd.array([1970], dtype="Int64"),
                    "death_year": pd.array([None], dtype="Int64"),
                    "primary_professions": ["x"],
                    "phase1a_person_link_version": ["v"],
                }
            ),
        ],
        ignore_index=True,
    )
    got = build_corpus_relative_person_features_v01(future_backbone, future_links).set_index("film_id")
    for film_id in ["f1", "f2", "f3", "f4"]:
        assert got.loc[film_id, "director_prior_corpus_films_max"] == base.loc[
            film_id, "director_prior_corpus_films_max"
        ]


def test_feature_candidates_use_rt_analysis_timing_and_are_target_free():
    got = build_phase1b_feature_candidates_v01(_backbone(), _links()).set_index("film_id")
    # TMDB carries a 2025 rerelease for f1, but modeling chronology remains the RT 2000 date.
    assert got.loc["f1", "release_year_us"] == 2000
    assert got.loc["f2", "language_base"] == "French"
    assert bool(got.loc["f3", "genre_drama"])
    assert bool(got.loc["f3", "rating_content_violence"])
    assert bool(got.loc["f3", "rating_content_substance"])
    assert got.loc["f3", "mpa_rating_group"] == "other"
    assert "sound_mix" not in got.columns
    assert not any("critic_score" in c for c in got.columns)
    assert not any("audience_score" in c for c in got.columns)
    assert not any("box_office" in c for c in got.columns)


def test_feature_candidates_have_one_row_per_film_and_version():
    got = build_phase1b_feature_candidates_v01(_backbone(), _links())
    assert len(got) == 4
    assert got["film_id"].is_unique
    assert got["imdb_id"].is_unique
    assert got["phase1b_feature_version"].eq(PHASE1B_V01_VERSION).all()


def test_registry_keeps_sound_mix_out_and_quarantines_targets():
    candidates = build_phase1b_feature_candidates_v01(_backbone(), _links())
    registry = build_predictor_eligibility_registry_v01(candidates).set_index("feature")
    assert registry.loc["sound_mix", "modeling_status"] == "sensitivity_only"
    assert not bool(registry.loc["sound_mix", "candidate_frame_column"])
    assert registry.loc["critic_score", "modeling_status"] == "prohibited"
    assert registry.loc["box_office_raw", "modeling_status"] == "prohibited"


def test_registry_requires_fold_aware_distributor_encoding():
    candidates = build_phase1b_feature_candidates_v01(_backbone(), _links())
    registry = build_predictor_eligibility_registry_v01(candidates).set_index("feature")
    assert registry.loc["distributor", "modeling_status"] == "secondary_predictor"
    assert registry.loc["distributor", "preprocessing_fit_scope"] == "training_fold_only"
    assert registry.loc["language_base", "preprocessing_fit_scope"] == "training_fold_only"


def test_career_history_and_age_are_secondary_not_core():
    candidates = build_phase1b_feature_candidates_v01(_backbone(), _links())
    registry = build_predictor_eligibility_registry_v01(candidates).set_index("feature")
    assert registry.loc["director_prior_corpus_films_mean", "modeling_status"] == "secondary_predictor"
    assert registry.loc["principal_cast_age_mean_years", "modeling_status"] == "secondary_predictor"
    assert not bool(registry.loc["director_prior_corpus_films_mean", "core_matrix_column"])


def test_core_matrix_contains_only_registry_approved_core_and_ids():
    candidates = build_phase1b_feature_candidates_v01(_backbone(), _links())
    registry = build_predictor_eligibility_registry_v01(candidates)
    core = build_phase1b_core_predictor_matrix_v01(candidates, registry)
    expected = set(registry.loc[registry["core_matrix_column"], "feature"])
    assert set(core.columns) == expected
    assert "film_id" in core.columns and "imdb_id" in core.columns
    assert "distributor" not in core.columns
    assert "director_prior_corpus_films_mean" not in core.columns
    assert "runtime_minutes" in core.columns
    assert "genre_drama" in core.columns


def test_career_age_known_share_reflects_missing_birth_years():
    got = build_corpus_relative_person_features_v01(_backbone(), _links()).set_index("film_id")
    # f1 cast has a1 known and a2 unknown.
    assert np.isclose(got.loc["f1", "principal_cast_age_known_share"], 0.5)
    assert np.isclose(got.loc["f1", "principal_cast_age_mean_years"], 20.0)


def test_missing_canonical_release_date_is_fatal_for_temporal_features():
    backbone = _backbone()
    backbone.loc[0, "release_date_us_rt"] = pd.NaT
    with pytest.raises(ValueError, match="missing canonical RT"):
        build_corpus_relative_person_features_v01(backbone, _links())
