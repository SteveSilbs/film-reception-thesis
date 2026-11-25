import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase5er import (
    SUPPORT_THRESHOLDS,
    SENSITIVITY_THRESHOLDS,
    atlas_top_tables_v01,
    entity_film_bridge_v01,
    era_adjusted_film_scores_v01,
    film_outcome_frame_v01,
    normalize_person_links_v01,
    reception_rankings_v01,
    source_audit_table_v01,
)


def _synthetic_inputs(n=30):
    film_ids = [f"f{i:03d}" for i in range(n)]
    metadata = pd.DataFrame({
        "film_id": film_ids,
        "release_year": [1990 + (i % 30) for i in range(n)],
        "genres_rt": ["Drama|Comedy" if i % 2 == 0 else "Drama|Horror" for i in range(n)],
    })
    outcomes = pd.DataFrame({
        "film_id": film_ids,
        "critic_score": np.linspace(30, 90, n),
        "audience_score": np.linspace(35, 85, n) + np.where(np.arange(n) % 2 == 0, 10, -10),
    })
    outcomes.loc[:9, "audience_score"] = outcomes.loc[:9, "audience_score"] + 15
    outcomes["score_gap"] = outcomes["audience_score"] - outcomes["critic_score"]
    people = []
    for i, fid in enumerate(film_ids):
        people.extend([
            {"film_id": fid, "person_id": "a1", "person_name": "Actor One", "credit_role": "principal_cast"},
            {"film_id": fid, "person_id": "w1", "person_name": "Writer One", "credit_role": "writer"},
            {"film_id": fid, "person_id": "d1", "person_name": "Director One", "credit_role": "director"},
        ])
        if i < 10:
            people.append({"film_id": fid, "person_id": "a2", "person_name": "Actor Two", "credit_role": "principal_cast"})
    person_links = pd.DataFrame(people)
    companies = pd.DataFrame({
        "film_id": film_ids,
        "tmdb_company_id": [1] * n,
        "production_company_name": ["Company One"] * n,
    })
    return metadata, outcomes, person_links, companies


def test_support_thresholds_are_predeclared_and_sensitivity_contains_principal():
    assert SUPPORT_THRESHOLDS == {"actor": 5, "genre": 25, "writer": 4, "director": 4, "production_company": 5}
    for key, threshold in SUPPORT_THRESHOLDS.items():
        assert threshold in SENSITIVITY_THRESHOLDS[key]


def test_entity_bridge_uses_principal_cast_genres_and_tmdb_company_not_distributor():
    metadata, _, people, companies = _synthetic_inputs()
    bridge = entity_film_bridge_v01(metadata, people, companies)
    assert set(bridge.entity_type) == set(SUPPORT_THRESHOLDS)
    assert "production_company" in set(bridge.entity_type)
    assert not bridge.entity_source.astype(str).str.contains("distributor", case=False).any()
    assert bridge.loc[bridge.entity_type.eq("actor"), "entity_name"].eq("Actor One").any()


def test_film_outcome_frame_derives_absolute_gap_and_era():
    metadata, outcomes, _, _ = _synthetic_inputs()
    out = film_outcome_frame_v01(metadata, outcomes)
    assert np.allclose(out.absolute_gap, np.abs(out.score_gap))
    assert out.era.notna().all()


def test_era_adjustment_preserves_global_means():
    metadata, outcomes, _, _ = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    adj = era_adjusted_film_scores_v01(films)
    assert adj.era_adjusted_critic_score.mean() == pytest.approx(films.critic_score.mean())
    assert adj.era_adjusted_audience_score.mean() == pytest.approx(films.audience_score.mean())


def test_rankings_produce_all_five_entity_types_and_three_rank_families():
    metadata, outcomes, people, companies = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, people, companies)
    rankings, sensitivity, support = reception_rankings_v01(films, bridge, bootstrap_replicates=30, seed=3)
    assert set(rankings.entity_type) == set(SUPPORT_THRESHOLDS)
    assert rankings.principal_support_eligible.all()
    for entity_type in SUPPORT_THRESHOLDS:
        work = rankings.loc[rankings.entity_type.eq(entity_type)]
        assert work.divisiveness_rank.min() == 1
        assert work.highest_joint_rank.min() == 1
        assert work.lowest_joint_rank.min() == 1
    assert set(sensitivity.ranking_family) == {"divisiveness", "highest_joint_reception", "lowest_joint_reception"}
    assert set(support.entity_type) == set(SUPPORT_THRESHOLDS)


def test_shrinkage_moves_small_sample_actor_toward_global_absolute_gap():
    metadata, outcomes, people, companies = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, people, companies)
    rankings, _, _ = reception_rankings_v01(films, bridge, bootstrap_replicates=20, seed=4)
    a2 = rankings.loc[rankings.entity_id.eq("a2")].iloc[0]
    global_abs = films.absolute_gap.mean()
    assert abs(a2.adjusted_mean_absolute_gap - global_abs) < abs(a2.mean_absolute_gap - global_abs)


def test_top_tables_return_all_entity_ranking_combinations():
    metadata, outcomes, people, companies = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, people, companies)
    rankings, _, _ = reception_rankings_v01(films, bridge, bootstrap_replicates=10, seed=5)
    tables = atlas_top_tables_v01(rankings, top_n=3)
    assert len(tables) == 15


def test_source_audit_marks_production_company_post_freeze_without_distributor_substitution():
    metadata, _, people, companies = _synthetic_inputs()
    out = source_audit_table_v01(metadata, people, companies)
    pc = out.loc[out.entity_type.eq("production_company")].iloc[0]
    assert bool(pc.post_freeze_enrichment)
    assert not bool(pc.distributor_substitution)


def test_adjusted_bootstrap_intervals_use_complete_corpus_prior_and_requested_strength():
    metadata, outcomes, people, companies = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, people, companies)
    rankings, _, _ = reception_rankings_v01(
        films, bridge, bootstrap_replicates=40, seed=44, prior_strength=1000.0
    )
    a2 = rankings.loc[rankings.entity_id.eq("a2")].iloc[0]
    global_abs = films.absolute_gap.mean()
    # With a 1000-film-equivalent prior and only ten Actor Two films, the adjusted
    # bootstrap interval must be tightly concentrated near the complete-corpus prior.
    assert abs(a2.adjusted_absolute_gap_ci_low - global_abs) < 1.0
    assert abs(a2.adjusted_absolute_gap_ci_high - global_abs) < 1.0


def test_rankings_report_adjusted_uncertainty_for_all_three_ranking_families():
    metadata, outcomes, people, companies = _synthetic_inputs()
    films = film_outcome_frame_v01(metadata, outcomes)
    bridge = entity_film_bridge_v01(metadata, people, companies)
    rankings, _, _ = reception_rankings_v01(films, bridge, bootstrap_replicates=10, seed=45)
    required = {
        "adjusted_absolute_gap_ci_low", "adjusted_absolute_gap_ci_high",
        "adjusted_joint_min_ci_low", "adjusted_joint_min_ci_high",
        "adjusted_joint_mean_ci_low", "adjusted_joint_mean_ci_high",
    }
    assert required.issubset(rankings.columns)
    assert rankings[list(required)].notna().all().all()


def test_duplicate_film_person_role_rows_are_canonicalized_not_rejected_or_double_counted():
    metadata, outcomes, people, companies = _synthetic_inputs()
    duplicate = people.iloc[[0]].copy()
    duplicated_people = pd.concat([people, duplicate], ignore_index=True)
    normalized = normalize_person_links_v01(duplicated_people)
    assert len(normalized) == len(people)
    assert not normalized.duplicated(["film_id", "person_id", "credit_role"]).any()
    bridge = entity_film_bridge_v01(metadata, duplicated_people, companies)
    actor_one_film_count = bridge.loc[bridge["entity_id"].eq("a1"), "film_id"].nunique()
    assert actor_one_film_count == len(metadata)
