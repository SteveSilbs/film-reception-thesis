from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase6ar import (
    CONDITIONING_TIERS,
    apply_cleaning_to_film_docs_v01,
    clean_review_text_for_term_sensitivity_v01,
    compare_original_and_cleaned_terms_v01,
    conditioned_direction_persistence_v01,
    conditioned_feature_contrasts_v01,
    critic_score_bin_v01,
    prepare_conditioning_frame_v01,
    validate_phase6ar_handoff_v01,
)


def test_phase6ar_cleaning_removes_archive_boilerplate_html_entities_and_numbers():
    text = "Great &#8217; movie. [Full Review in Spanish] Content Review: PG-13 in the 70s. 44 46 https://example.test <b>Bold</b>"
    cleaned = clean_review_text_for_term_sensitivity_v01(text)
    low = cleaned.casefold()
    assert "8217" not in low
    assert "review in spanish" not in low
    assert "full review" not in low
    assert "content review" not in low
    assert "44" not in low and "46" not in low
    assert "pg13" in low
    assert "70s" in low
    assert "http" not in low
    assert "<b>" not in low


def test_phase6ar_cleaning_audit_is_outcome_blind_and_preserves_rows():
    docs = pd.DataFrame({"film_id": ["f1", "f2"], "all_review_text": ["Fine 44", "Fine"]})
    out, audit = apply_cleaning_to_film_docs_v01(docs)
    assert out["film_id"].tolist() == ["f1", "f2"]
    assert audit["film_rows"] == 2
    assert audit["films_text_changed_by_cleaning"] == 1
    assert audit["outcome_dependent_term_blacklist_used"] is False


def test_critic_score_bins_cover_100_and_validate_width():
    assert critic_score_bin_v01(0, 10) == "00-09"
    assert critic_score_bin_v01(89.9, 10) == "80-89"
    assert critic_score_bin_v01(90, 10) == "90-100"
    assert critic_score_bin_v01(100, 10) == "90-100"
    assert critic_score_bin_v01(100, 5) == "95-100"
    with pytest.raises(ValueError):
        critic_score_bin_v01(50, 0)


def _conditioning_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    meta = []
    # Construct two matched strata with equal critic-score bins/era/support/genre.
    specs = [
        ("a", 72, 2005, 12, "Drama", "PG-13", "wide_or_standard_only"),
        ("b", 74, 2006, 14, "Drama", "PG-13", "wide_or_standard_only"),
        ("c", 82, 2012, 25, "Comedy", "R", "limited_only"),
        ("d", 85, 2013, 26, "Comedy", "R", "limited_only"),
    ]
    for stem, score, year, nrev, genre, mpa, pattern in specs:
        for group, offset in [("critic_higher", 0.0), ("audience_higher", 2.0)]:
            fid = f"{stem}_{group}"
            rows.append({
                "film_id": fid,
                "critic_score": score,
                "gap_direction_class": group,
                "release_year": year,
                "nonempty_review_text_count": nrev,
                "all_sentiment_balance_per_1000_words": 1.0 + offset,
                "all_theme_visual_style_rate_per_1000_words": 0.5 + offset,
            })
            meta.append({
                "film_id": fid,
                "genre_primary_rt": genre,
                "mpa_rating": mpa,
                "tmdb_us_theatrical_pattern": pattern,
            })
    return pd.DataFrame(rows), pd.DataFrame(meta)


def test_prepare_conditioning_frame_has_frozen_composition_fields():
    features, metadata = _conditioning_inputs()
    out = prepare_conditioning_frame_v01(features, metadata, critic_score_bin_width=10, min_reviews=5)
    assert set(CONDITIONING_TIERS["plus_primary_genre"]).issubset(out.columns)
    assert set(out["critic_score_bin"]) == {"70-79", "80-89"}
    assert out["genre_primary_rt"].isna().sum() == 0


def test_conditioned_contrasts_recover_known_within_stratum_difference():
    features, metadata = _conditioning_inputs()
    result, coverage = conditioned_feature_contrasts_v01(
        features,
        metadata,
        ["all_sentiment_balance_per_1000_words", "all_theme_visual_style_rate_per_1000_words"],
        critic_score_bin_width=10,
        min_reviews=5,
        bootstrap_replicates=40,
        random_seed=123,
    )
    assert set(result["conditioning_tier"]) == set(CONDITIONING_TIERS)
    assert set(coverage["conditioning_tier"]) == set(CONDITIONING_TIERS)
    primary = result.loc[
        result["conditioning_tier"].eq("plus_primary_genre")
        & result["feature"].eq("all_sentiment_balance_per_1000_words")
    ].iloc[0]
    assert np.isclose(primary["audience_higher_minus_critic_higher_conditioned_difference"], 2.0)
    assert bool(primary["ci_excludes_zero"])
    cov = coverage.loc[coverage["conditioning_tier"].eq("plus_primary_genre")].iloc[0]
    assert int(cov["matched_strata"]) == 2


def test_conditioned_direction_persistence_reports_attenuation():
    conditioned = pd.DataFrame({
        "conditioning_tier": ["plus_primary_genre"],
        "feature": ["f"],
        "audience_higher_minus_critic_higher_conditioned_difference": [1.0],
    })
    unconditioned = pd.DataFrame({
        "feature": ["f"],
        "unconditioned_audience_higher_minus_critic_higher_mean_difference": [2.0],
    })
    out = conditioned_direction_persistence_v01(conditioned, unconditioned)
    assert bool(out.iloc[0]["same_direction_as_unconditioned"])
    assert np.isclose(out.iloc[0]["absolute_attenuation_ratio"], 0.5)


def test_term_persistence_handles_empty_replication_tables():
    disc = pd.DataFrame({"term": ["portrait"], "passes_discovery_gate": [True]})
    clean_disc = pd.DataFrame({"term": ["portrait", "bland"], "passes_discovery_gate": [True, True]})
    out = compare_original_and_cleaned_terms_v01(disc, pd.DataFrame(), clean_disc, pd.DataFrame())
    assert set(out["term"]) == {"portrait", "bland"}
    assert not out["original_temporally_replicated"].any()
    assert not out["cleaned_temporally_replicated"].any()


def test_phase6ar_handoff_requires_frozen_zero_fit_phase6a():
    summary = {"estimator_model_fits_performed": 0, "model_v2_specs_changed": False}
    compliance = {
        "phase5_model_development_reopened": False,
        "model_v1_modified": False,
        "model_v2_modified": False,
        "post_outcome_review_language_used_as_predictor": False,
        "review_text_claimed_pre_release": False,
        "2019_2023_claimed_as_new_independent_v2_test": False,
    }
    validate_phase6ar_handoff_v01(summary, compliance)
    bad = dict(summary); bad["estimator_model_fits_performed"] = 1
    with pytest.raises(ValueError):
        validate_phase6ar_handoff_v01(bad, compliance)
