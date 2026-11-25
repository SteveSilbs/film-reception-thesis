import pandas as pd
import pytest

from dmc_thesis.phase0b import (
    add_phase0b_screening_columns,
    assert_phase0b_input_contract,
    build_phase0b_match_seed,
    normalize_match_title,
    phase0b_preflight_summary,
)


def _frame(n=2):
    return pd.DataFrame(
        {
            "film_id": [f"f{i}" for i in range(n)],
            "title": ["The Café & Bar", "An Example"][:n],
            "critic_score": [75.0, 60.0][:n],
            "audience_score": [80.0, 55.0][:n],
            "release_date_theaters": ["2000-01-01", "2001-02-03"][:n],
            "release_year": [2000, 2001][:n],
            "runtime_minutes": [100.0, 40.0][:n],
            "director_raw": ["A Director", "B Director"][:n],
            "original_language_raw": ["English", "English"][:n],
            "phase0_manual_review_required": [False, False][:n],
        }
    )


def test_title_normalization_is_deterministic():
    assert normalize_match_title("The Café & Bar!") == "the cafe and bar"


def test_phase0b_contract_rejects_duplicate_ids():
    frame = _frame()
    frame.loc[1, "film_id"] = "f0"
    with pytest.raises(ValueError, match="unique film_id"):
        assert_phase0b_input_contract(frame, expected_rows=2)


def test_screening_does_not_make_final_scope_decisions():
    frame = _frame()
    assert_phase0b_input_contract(frame, expected_rows=2)
    out = add_phase0b_screening_columns(frame)
    assert out.loc[0, "phase0b_runtime_screening_status"] == "passes_gt40"
    assert out.loc[1, "phase0b_runtime_screening_status"] == "fails_le40"
    assert set(out["phase0b_scope_status"]) == {"pending_external_evidence"}
    assert set(out["phase0b_us_theatrical_status"]) == {"pending_country_specific_evidence"}


def test_match_seed_excludes_target_scores():
    out = add_phase0b_screening_columns(_frame())
    seed = build_phase0b_match_seed(out)
    assert "critic_score" not in seed.columns
    assert "audience_score" not in seed.columns
    assert "phase0b_match_title_normalized" in seed.columns


def test_preflight_summary_counts_runtime_boundary():
    out = add_phase0b_screening_columns(_frame())
    summary = phase0b_preflight_summary(out)
    assert summary["runtime_gt40_rows"] == 1
    assert summary["runtime_le40_rows"] == 1
    assert summary["target_columns_used_for_record_linkage"] is False


def test_imdb_basics_candidate_generation_is_target_blind():
    from dmc_thesis.phase0b import imdb_basics_candidates_for_chunk

    screened = add_phase0b_screening_columns(_frame())
    seed = build_phase0b_match_seed(screened)
    basics = pd.DataFrame(
        {
            "tconst": ["tt0000001", "tt0000002", "tt0000003"],
            "titleType": ["movie", "movie", "short"],
            "primaryTitle": ["The Cafe & Bar", "Example", "The Cafe & Bar"],
            "originalTitle": ["The Cafe & Bar", "An Example", "The Cafe & Bar"],
            "startYear": [2000, 2001, 2000],
            "runtimeMinutes": [101, 40, 10],
        }
    )
    got = imdb_basics_candidates_for_chunk(seed, basics)
    assert set(got["imdb_id"]) == {"tt0000001", "tt0000002"}
    assert "critic_score" not in got.columns
    assert "audience_score" not in got.columns


def _seed_for_resolution(rows):
    return pd.DataFrame(rows)


def _candidate(
    film_id,
    imdb_id,
    *,
    title="Example Film",
    release_year=2000,
    runtime_minutes=100,
    imdb_primary_title="Example Film",
    imdb_original_title="Example Film",
    imdb_start_year=2000,
    imdb_runtime_minutes=100,
):
    return {
        "film_id": film_id,
        "title": title,
        "release_year": release_year,
        "runtime_minutes": runtime_minutes,
        "release_date_theaters": f"{release_year}-01-01",
        "director_raw": "Director",
        "original_language_raw": "English",
        "imdb_id": imdb_id,
        "imdb_primary_title": imdb_primary_title,
        "imdb_original_title": imdb_original_title,
        "imdb_start_year": imdb_start_year,
        "imdb_runtime_minutes": imdb_runtime_minutes,
    }


def test_resolution_rejects_target_columns():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
            "critic_score": [90],
        }
    )
    candidates = pd.DataFrame([_candidate("f1", "tt1")])
    with pytest.raises(ValueError, match="prohibits target/outcome columns"):
        resolve_imdb_matches(seed, candidates)


def test_singleton_exact_year_auto_accepts():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    candidates = pd.DataFrame([_candidate("f1", "tt1", imdb_runtime_minutes=102)])
    resolution, ranked = resolve_imdb_matches(seed, candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "high_confidence_auto_match"
    assert row["accepted_imdb_id"] == "tt1"
    assert row["proposed_imdb_id"] == "tt1"
    assert ranked.iloc[0]["phase0b_candidate_rank"] == 1


def test_singleton_severe_runtime_conflict_requires_manual_review():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    candidates = pd.DataFrame([_candidate("f1", "tt1", imdb_runtime_minutes=150)])
    resolution, _ = resolve_imdb_matches(seed, candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "manual_review"
    assert pd.isna(row["accepted_imdb_id"])
    assert "severe_runtime_conflict" in row["phase0b_manual_review_reason"]


def test_multi_candidate_clear_winner_can_auto_accept():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    candidates = pd.DataFrame(
        [
            _candidate("f1", "tt1", imdb_runtime_minutes=100),
            _candidate("f1", "tt2", imdb_start_year=2001, imdb_runtime_minutes=118),
        ]
    )
    resolution, ranked = resolve_imdb_matches(seed, candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "high_confidence_auto_match"
    assert row["accepted_imdb_id"] == "tt1"
    assert row["phase0b_top_score_margin"] >= 15
    assert ranked.iloc[0]["imdb_id"] == "tt1"


def test_multi_candidate_small_margin_is_ambiguous():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    candidates = pd.DataFrame(
        [
            _candidate("f1", "tt1", imdb_runtime_minutes=100),
            _candidate("f1", "tt2", imdb_runtime_minutes=101),
        ]
    )
    resolution, ranked = resolve_imdb_matches(seed, candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "ambiguous_manual_review"
    assert bool(row["phase0b_manual_review_required"])
    assert pd.isna(row["accepted_imdb_id"])
    # Deterministic final tiebreaker is IMDb ID.
    assert ranked.iloc[0]["imdb_id"] == "tt1"


def test_phase0_manual_flag_overrides_auto_accept():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [True],
        }
    )
    candidates = pd.DataFrame([_candidate("f1", "tt1")])
    resolution, _ = resolve_imdb_matches(seed, candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "manual_review"
    assert pd.isna(row["accepted_imdb_id"])
    assert "phase0_identity_conflict_flag" in row["phase0b_manual_review_reason"]


def test_no_candidate_goes_to_second_pass_not_manual_acceptance():
    from dmc_thesis.phase0b import resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    empty_candidates = pd.DataFrame(
        columns=[
            "film_id",
            "title",
            "release_year",
            "runtime_minutes",
            "imdb_id",
            "imdb_primary_title",
            "imdb_original_title",
            "imdb_start_year",
            "imdb_runtime_minutes",
        ]
    )
    resolution, _ = resolve_imdb_matches(seed, empty_candidates)
    row = resolution.iloc[0]
    assert row["phase0b_match_resolution_status"] == "unmatched_second_pass"
    assert row["phase0b_resolution_action"] == "second_pass_candidate_search"
    assert not bool(row["phase0b_manual_review_required"])
    assert pd.isna(row["accepted_imdb_id"])


def test_resolution_summary_preserves_target_blind_claim():
    from dmc_thesis.phase0b import phase0b_imdb_resolution_summary, resolve_imdb_matches

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "title": ["Example Film"],
            "release_year": [2000],
            "runtime_minutes": [100],
            "phase0_manual_review_required": [False],
        }
    )
    candidates = pd.DataFrame([_candidate("f1", "tt1")])
    resolution, ranked = resolve_imdb_matches(seed, candidates)
    summary = phase0b_imdb_resolution_summary(resolution, ranked)
    assert summary["target_scores_used"] is False
    assert summary["accepted_imdb_ids"] == 1

# ---------------------------------------------------------------------------
# Phase 0B v0.3 — AKA-assisted second-pass tests
# ---------------------------------------------------------------------------


def _v02_resolution_v03():
    return pd.DataFrame(
        {
            "film_id": ["frozen", "open"],
            "title": ["Frozen Match", "Alternate Name"],
            "release_year": [2000, 2001],
            "runtime_minutes": [100, 101],
            "release_date_theaters": ["2000-01-01", "2001-01-01"],
            "director_raw": ["Director A", "Director B"],
            "original_language_raw": ["English", "French"],
            "phase0_manual_review_required": [False, False],
            "phase0b_match_resolution_status": [
                "high_confidence_auto_match",
                "unmatched_second_pass",
            ],
            "proposed_imdb_id": ["tt0001", pd.NA],
            "accepted_imdb_id": ["tt0001", pd.NA],
        }
    )


def _v03_candidate(
    film_id="open",
    imdb_id="tt0002",
    *,
    title="Alternate Name",
    release_year=2001,
    runtime_minutes=101,
    imdb_primary_title="Nom Original",
    imdb_original_title="Nom Original",
    imdb_start_year=2001,
    imdb_runtime_minutes=101,
    aka_exact=True,
    aka_us=True,
    aka_article=False,
):
    return {
        "film_id": film_id,
        "title": title,
        "release_year": release_year,
        "runtime_minutes": runtime_minutes,
        "release_date_theaters": f"{release_year}-01-01",
        "director_raw": "Director B",
        "original_language_raw": "French",
        "imdb_id": imdb_id,
        "imdb_primary_title": imdb_primary_title,
        "imdb_original_title": imdb_original_title,
        "imdb_start_year": imdb_start_year,
        "imdb_runtime_minutes": imdb_runtime_minutes,
        "phase0b_v03_aka_exact_full": aka_exact,
        "phase0b_v03_aka_us_region": aka_us,
        "phase0b_v03_aka_imdb_display": False,
        "phase0b_v03_aka_article_stripped": aka_article,
        "phase0b_v03_primary_article_match": False,
        "phase0b_v03_original_article_match": False,
        "phase0b_v03_matched_aka_titles": title,
        "phase0b_v03_aka_regions": "US" if aka_us else "FR",
    }


def test_v03_unresolved_seed_excludes_frozen_v02_accepts():
    from dmc_thesis.phase0b import build_phase0b_v03_unresolved_seed

    got = build_phase0b_v03_unresolved_seed(_v02_resolution_v03())
    assert got["film_id"].tolist() == ["open"]
    assert "accepted_imdb_id" not in got.columns


def test_v03_aka_chunk_detects_exact_us_identity_evidence():
    from dmc_thesis.phase0b import build_phase0b_v03_unresolved_seed, imdb_aka_evidence_for_chunk

    seed = build_phase0b_v03_unresolved_seed(_v02_resolution_v03())
    akas = pd.DataFrame(
        {
            "titleId": ["tt0002", "tt9999"],
            "ordering": [1, 1],
            "title": ["Alternate Name", "Different Film"],
            "region": ["US", "US"],
            "language": ["en", "en"],
            "types": ["imdbDisplay", "imdbDisplay"],
            "attributes": [pd.NA, pd.NA],
            "isOriginalTitle": [0, 0],
        }
    )
    got = imdb_aka_evidence_for_chunk(seed, akas)
    assert got["imdb_id"].tolist() == ["tt0002"]
    assert bool(got.iloc[0]["phase0b_v03_aka_exact_full"])
    assert bool(got.iloc[0]["phase0b_v03_aka_us_region"])


def test_v03_article_stripped_aka_is_candidate_evidence_only():
    from dmc_thesis.phase0b import imdb_aka_evidence_for_chunk

    seed = pd.DataFrame(
        {
            "film_id": ["f1"],
            "phase0b_match_title_normalized": ["the example"],
            "phase0b_match_title_article_stripped": ["example"],
        }
    )
    akas = pd.DataFrame(
        {
            "titleId": ["tt1"],
            "ordering": [1],
            "title": ["Example"],
            "region": ["US"],
            "language": ["en"],
            "types": [pd.NA],
            "attributes": [pd.NA],
            "isOriginalTitle": [0],
        }
    )
    got = imdb_aka_evidence_for_chunk(seed, akas)
    assert bool(got.iloc[0]["phase0b_v03_aka_article_stripped"])
    assert not bool(got.iloc[0]["phase0b_v03_aka_exact_full"])


def test_v03_exact_aka_singleton_can_auto_accept_without_direct_title_match():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    final, ranked = resolve_phase0b_v03_second_pass(
        _v02_resolution_v03(), pd.DataFrame([_v03_candidate()])
    )
    open_row = final.set_index("film_id").loc["open"]
    assert open_row["phase0b_v03_resolution_status"] == "high_confidence_second_pass_auto_match"
    assert open_row["accepted_imdb_id"] == "tt0002"
    assert bool(open_row["phase0b_v03_newly_accepted"])
    assert ranked.iloc[0]["imdb_id"] == "tt0002"


def test_v03_frozen_v02_id_is_unchanged():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    candidates = pd.DataFrame(
        [
            _v03_candidate(),
            _v03_candidate(
                film_id="frozen",
                imdb_id="ttWRONG",
                title="Frozen Match",
                release_year=2000,
                runtime_minutes=100,
                imdb_start_year=2000,
                imdb_runtime_minutes=100,
            ),
        ]
    )
    final, _ = resolve_phase0b_v03_second_pass(_v02_resolution_v03(), candidates)
    frozen = final.set_index("film_id").loc["frozen"]
    assert frozen["accepted_imdb_id"] == "tt0001"
    assert frozen["phase0b_v03_resolution_status"] == "frozen_v02_high_confidence_match"


def test_v03_year_difference_two_never_auto_accepts_even_with_low_threshold():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    candidate = _v03_candidate(imdb_start_year=2003)
    final, _ = resolve_phase0b_v03_second_pass(
        _v02_resolution_v03(),
        pd.DataFrame([candidate]),
        singleton_min_score=0,
    )
    row = final.set_index("film_id").loc["open"]
    assert pd.isna(row["accepted_imdb_id"])
    assert bool(row["phase0b_v03_manual_review_required"])
    assert "year_difference_2_requires_review" in row["phase0b_v03_manual_review_reason"]


def test_v03_article_only_never_auto_accepts():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    candidate = _v03_candidate(aka_exact=False, aka_article=True, aka_us=True)
    final, _ = resolve_phase0b_v03_second_pass(
        _v02_resolution_v03(),
        pd.DataFrame([candidate]),
        singleton_min_score=0,
    )
    row = final.set_index("film_id").loc["open"]
    assert pd.isna(row["accepted_imdb_id"])
    assert bool(row["phase0b_v03_manual_review_required"])
    assert "article_stripped_evidence_only" in row["phase0b_v03_manual_review_reason"]


def test_v03_preexisting_phase0_manual_flag_blocks_auto_accept():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    v02 = _v02_resolution_v03()
    v02.loc[v02["film_id"].eq("open"), "phase0_manual_review_required"] = True
    final, _ = resolve_phase0b_v03_second_pass(v02, pd.DataFrame([_v03_candidate()]))
    row = final.set_index("film_id").loc["open"]
    assert pd.isna(row["accepted_imdb_id"])
    assert "phase0_identity_conflict_flag" in row["phase0b_v03_manual_review_reason"]


def test_v03_resolver_rejects_target_columns():
    from dmc_thesis.phase0b import resolve_phase0b_v03_second_pass

    v02 = _v02_resolution_v03()
    v02["critic_score"] = 99
    with pytest.raises(ValueError, match="prohibits target/outcome columns"):
        resolve_phase0b_v03_second_pass(v02, pd.DataFrame([_v03_candidate()]))


def test_v03_summary_reconciles_and_is_target_blind():
    from dmc_thesis.phase0b import phase0b_v03_resolution_summary, resolve_phase0b_v03_second_pass

    final, ranked = resolve_phase0b_v03_second_pass(
        _v02_resolution_v03(), pd.DataFrame([_v03_candidate()])
    )
    summary = phase0b_v03_resolution_summary(final, ranked)
    assert summary["frozen_v02_accepted_matches"] == 1
    assert summary["second_pass_new_auto_matches"] == 1
    assert summary["total_accepted_imdb_ids_after_v03"] == 2
    assert summary["frozen_v02_ids_changed"] == 0
    assert summary["target_scores_used"] is False

# ---------------------------------------------------------------------------
# Phase 0B v0.4 — crew-assisted disambiguation / residual recovery tests
# ---------------------------------------------------------------------------


def _v03_resolution_v04():
    return pd.DataFrame(
        {
            "film_id": ["frozen", "manual", "residual"],
            "title": ["Frozen Film", "Example Film", "Lost Title"],
            "release_year": [2000, 2001, 2002],
            "runtime_minutes": [100, 101, 99],
            "director_raw": ["Director A", "Jane Director", "John Finder"],
            "phase0_manual_review_required": [False, False, False],
            "accepted_imdb_id": ["tt0001", pd.NA, pd.NA],
            "phase0b_v03_resolution_status": [
                "frozen_v02_high_confidence_match",
                "manual_review_after_second_pass",
                "unmatched_after_second_pass",
            ],
            "phase0b_v03_manual_review_required": [False, True, False],
            "phase0b_v03_candidate_count": [0, 1, 0],
            "phase0b_v03_proposed_imdb_id": [pd.NA, "tt0002", pd.NA],
            "phase0b_v03_acceptance_version": ["v0.2", pd.NA, pd.NA],
        }
    )


def test_v04_person_normalization_and_split():
    from dmc_thesis.phase0b import normalize_person_name, split_rt_people

    assert normalize_person_name("José Smith, Jr.") == "jose smith"
    assert split_rt_people("Jane Director; John Writer & Alex Person") == [
        "jane director", "john writer", "alex person"
    ]


def test_v04_unresolved_seed_restores_writer_without_targets():
    from dmc_thesis.phase0b import build_phase0b_v04_unresolved_seed

    phase0_identity = pd.DataFrame(
        {"film_id": ["frozen", "manual", "residual"], "writer_raw": ["A", "Writer B", "Writer C"]}
    )
    got = build_phase0b_v04_unresolved_seed(_v03_resolution_v04(), phase0_identity)
    assert got["film_id"].tolist() == ["manual", "residual"]
    assert got.set_index("film_id").loc["manual", "writer_raw"] == "Writer B"


def test_v04_identity_frame_rejects_target_columns():
    from dmc_thesis.phase0b import build_phase0b_v04_unresolved_seed

    identity = pd.DataFrame(
        {"film_id": ["frozen", "manual", "residual"], "writer_raw": ["A", "B", "C"], "critic_score": [1, 2, 3]}
    )
    with pytest.raises(ValueError, match="must not receive target/outcome columns"):
        build_phase0b_v04_unresolved_seed(_v03_resolution_v04(), identity)


def test_v04_exact_rt_name_maps_to_imdb_nconst_and_marks_ambiguity():
    from dmc_thesis.phase0b import imdb_name_matches_for_chunk

    rt_people = pd.DataFrame(
        {
            "film_id": ["f1"],
            "phase0b_v04_rt_person_role": ["director"],
            "phase0b_v04_rt_person_normalized": ["jane director"],
        }
    )
    names = pd.DataFrame(
        {
            "nconst": ["nm1", "nm2", "nm3"],
            "primaryName": ["Jane Director", "Jane Director", "Other Person"],
        }
    )
    got = imdb_name_matches_for_chunk(rt_people, names)
    assert set(got["imdb_person_id"]) == {"nm1", "nm2"}
    assert not got["phase0b_v04_name_mapping_unambiguous"].any()


def test_v04_residual_director_link_is_candidate_only():
    from dmc_thesis.phase0b import residual_director_title_links_for_chunk

    residual = pd.DataFrame({"film_id": ["f1"]})
    names = pd.DataFrame(
        {
            "film_id": ["f1"],
            "phase0b_v04_rt_person_role": ["director"],
            "imdb_person_id": ["nm1"],
            "phase0b_v04_name_mapping_unambiguous": [True],
            "phase0b_v04_rt_person_normalized": ["jane director"],
        }
    )
    crew = pd.DataFrame(
        {"tconst": ["tt1", "tt2"], "directors": ["nm1", "nm9"], "writers": ["nm3", "nm4"]}
    )
    got = residual_director_title_links_for_chunk(residual, names, crew)
    assert got[["film_id", "imdb_id"]].to_dict("records") == [{"film_id": "f1", "imdb_id": "tt1"}]
    assert got.iloc[0]["phase0b_v04_candidate_origin"] == "residual_exact_director_recovery"


def _v04_candidate(
    film_id="manual",
    imdb_id="tt0002",
    *,
    title="Example Film",
    release_year=2001,
    runtime_minutes=101,
    imdb_primary_title="Example Film",
    imdb_original_title="Example Film",
    imdb_start_year=2001,
    imdb_runtime_minutes=101,
    origin="existing_v03_candidate",
    imdb_directors="nm10",
    imdb_writers="nm20",
    v03_score=90,
):
    return {
        "film_id": film_id,
        "imdb_id": imdb_id,
        "title": title,
        "release_year": release_year,
        "runtime_minutes": runtime_minutes,
        "imdb_primary_title": imdb_primary_title,
        "imdb_original_title": imdb_original_title,
        "imdb_start_year": imdb_start_year,
        "imdb_runtime_minutes": imdb_runtime_minutes,
        "imdb_directors": imdb_directors,
        "imdb_writers": imdb_writers,
        "phase0b_v04_candidate_origin": origin,
        "phase0b_v03_identity_score": v03_score,
        "phase0_manual_review_required": False,
    }


def _v04_name_matches(film_id="manual", *, ambiguous=False, include_writer=True):
    rows = [
        {
            "film_id": film_id,
            "phase0b_v04_rt_person_role": "director",
            "imdb_person_id": "nm10",
            "phase0b_v04_name_mapping_unambiguous": not ambiguous,
        }
    ]
    if include_writer:
        rows.append(
            {
                "film_id": film_id,
                "phase0b_v04_rt_person_role": "writer",
                "imdb_person_id": "nm20",
                "phase0b_v04_name_mapping_unambiguous": True,
            }
        )
    return pd.DataFrame(rows)


def test_v04_crew_evidence_can_auto_accept_existing_manual_candidate():
    from dmc_thesis.phase0b import annotate_phase0b_v04_crew_evidence, resolve_phase0b_v04_crew_residual

    candidates = pd.DataFrame([_v04_candidate()])
    annotated = annotate_phase0b_v04_crew_evidence(candidates, _v04_name_matches())
    final, _ = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    row = final.set_index("film_id").loc["manual"]
    assert row["phase0b_v04_resolution_status"] == "high_confidence_crew_auto_match"
    assert row["accepted_imdb_id"] == "tt0002"


def test_v04_ambiguous_director_name_never_auto_accepts():
    from dmc_thesis.phase0b import annotate_phase0b_v04_crew_evidence, resolve_phase0b_v04_crew_residual

    annotated = annotate_phase0b_v04_crew_evidence(
        pd.DataFrame([_v04_candidate()]), _v04_name_matches(ambiguous=True)
    )
    final, _ = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    row = final.set_index("film_id").loc["manual"]
    assert pd.isna(row["accepted_imdb_id"])
    assert row["phase0b_v04_resolution_status"] == "manual_review_after_crew"
    assert "director_name_mapping_ambiguous" in row["phase0b_v04_manual_review_reason"]


def test_v04_residual_recovery_requires_strong_title_and_year_agreement():
    from dmc_thesis.phase0b import annotate_phase0b_v04_crew_evidence, resolve_phase0b_v04_crew_residual

    c = _v04_candidate(
        film_id="residual", imdb_id="tt0099", title="Lost Title", release_year=2002,
        runtime_minutes=99, imdb_primary_title="Lost Title", imdb_original_title="Lost Title",
        imdb_start_year=2002, imdb_runtime_minutes=100, origin="residual_exact_director_recovery",
        v03_score=0,
    )
    names = _v04_name_matches("residual")
    annotated = annotate_phase0b_v04_crew_evidence(pd.DataFrame([c]), names)
    final, _ = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    row = final.set_index("film_id").loc["residual"]
    assert row["accepted_imdb_id"] == "tt0099"
    assert row["phase0b_v04_acceptance_version"] == "v0.4"


def test_v04_year_difference_gt1_never_auto_accepts():
    from dmc_thesis.phase0b import annotate_phase0b_v04_crew_evidence, resolve_phase0b_v04_crew_residual

    c = _v04_candidate(imdb_start_year=2003, v03_score=200)
    annotated = annotate_phase0b_v04_crew_evidence(pd.DataFrame([c]), _v04_name_matches())
    final, _ = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    row = final.set_index("film_id").loc["manual"]
    assert pd.isna(row["accepted_imdb_id"])
    assert "release_year_difference_gt1" in row["phase0b_v04_manual_review_reason"]


def test_v04_frozen_v03_id_is_preserved():
    from dmc_thesis.phase0b import annotate_phase0b_v04_crew_evidence, resolve_phase0b_v04_crew_residual

    annotated = annotate_phase0b_v04_crew_evidence(
        pd.DataFrame([_v04_candidate()]), _v04_name_matches()
    )
    final, _ = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    assert final.set_index("film_id").loc["frozen", "accepted_imdb_id"] == "tt0001"


def test_v04_summary_is_target_blind():
    from dmc_thesis.phase0b import (
        annotate_phase0b_v04_crew_evidence,
        phase0b_v04_resolution_summary,
        resolve_phase0b_v04_crew_residual,
    )

    annotated = annotate_phase0b_v04_crew_evidence(
        pd.DataFrame([_v04_candidate()]), _v04_name_matches()
    )
    final, ranked = resolve_phase0b_v04_crew_residual(_v03_resolution_v04(), annotated)
    summary = phase0b_v04_resolution_summary(final, ranked)
    assert summary["target_scores_used"] is False
    assert summary["frozen_v03_ids_changed"] == 0

# ---------------------------------------------------------------------------
# Phase 0B v0.5 — cast-assisted manual-review triage tests
# ---------------------------------------------------------------------------


def _v04_resolution_v05():
    return pd.DataFrame(
        {
            "film_id": ["frozen", "manual", "unmatched"],
            "title": ["Frozen Film", "Example Film", "Writer Film"],
            "release_year": [2000, 2001, 2002],
            "runtime_minutes": [100, 101, 99],
            "director_raw": ["Director A", "Jane Director", "Other Director"],
            "phase0_manual_review_required": [False, False, False],
            "accepted_imdb_id": ["tt0001", pd.NA, pd.NA],
            "phase0b_v04_resolution_status": [
                "frozen_v03_accepted_match",
                "manual_review_after_crew",
                "unmatched_after_residual_recovery",
            ],
            "phase0b_v04_manual_review_required": [False, True, False],
            "phase0b_v04_acceptance_version": ["v0.3", pd.NA, pd.NA],
        }
    )


def test_v05_principal_rows_filter_cast_categories_and_ordering():
    from dmc_thesis.phase0b import imdb_principal_cast_rows_for_chunk

    chunk = pd.DataFrame(
        {
            "tconst": ["tt1", "tt1", "tt1", "tt2"],
            "ordering": [1, 2, 12, 1],
            "nconst": ["nm1", "nm2", "nm3", "nm4"],
            "category": ["actor", "director", "actress", "actor"],
        }
    )
    got = imdb_principal_cast_rows_for_chunk({"tt1"}, chunk, max_ordering=10)
    assert got[["imdb_id", "imdb_person_id"]].to_dict("records") == [
        {"imdb_id": "tt1", "imdb_person_id": "nm1"}
    ]


def test_v05_cast_aggregation_is_deterministic_and_ordered():
    from dmc_thesis.phase0b import aggregate_imdb_principal_cast

    principal = pd.DataFrame(
        {
            "imdb_id": ["tt1", "tt1", "tt1"],
            "ordering": [2, 1, 3],
            "imdb_person_id": ["nm2", "nm1", "nm3"],
            "category": ["actor", "actress", "self"],
        }
    )
    names = pd.DataFrame(
        {
            "imdb_person_id": ["nm1", "nm2", "nm3"],
            "imdb_person_name": ["Alice A", "Bob B", "Carol C"],
        }
    )
    got = aggregate_imdb_principal_cast(principal, names, top_n=2).iloc[0]
    assert got["phase0b_v05_cast_names"] == "Alice A|Bob B"
    assert got["phase0b_v05_cast_nconsts"] == "nm1|nm2"
    assert got["phase0b_v05_cast_count"] == 2


def test_v05_writer_residual_link_is_candidate_retrieval_only():
    from dmc_thesis.phase0b import residual_writer_title_links_for_chunk

    residual = pd.DataFrame({"film_id": ["f1"]})
    names = pd.DataFrame(
        {
            "film_id": ["f1"],
            "phase0b_v04_rt_person_role": ["writer"],
            "imdb_person_id": ["nm20"],
            "phase0b_v04_name_mapping_unambiguous": [True],
            "phase0b_v04_rt_person_normalized": ["writer person"],
        }
    )
    crew = pd.DataFrame(
        {
            "tconst": ["tt1", "tt2"],
            "directors": ["nm10", "nm11"],
            "writers": ["nm20", "nm99"],
        }
    )
    got = residual_writer_title_links_for_chunk(residual, names, crew)
    assert got[["film_id", "imdb_id"]].drop_duplicates().to_dict("records") == [
        {"film_id": "f1", "imdb_id": "tt1"}
    ]
    assert got.iloc[0]["phase0b_v05_candidate_origin"] == "residual_exact_writer_recovery"


def _v05_candidate(
    film_id="unmatched",
    imdb_id="tt0099",
    *,
    origin="residual_exact_writer_recovery",
    title="Writer Film",
    release_year=2002,
    runtime_minutes=99,
    imdb_primary_title="Writer Film",
    imdb_original_title="Writer Film",
    imdb_start_year=2002,
    imdb_runtime_minutes=100,
    writer_unambiguous=True,
    director_unambiguous=False,
    v04_score=90,
    cast_names="Actor One|Actor Two",
):
    return {
        "film_id": film_id,
        "imdb_id": imdb_id,
        "title": title,
        "release_year": release_year,
        "runtime_minutes": runtime_minutes,
        "director_raw": "Other Director",
        "writer_raw": "Writer Person",
        "genres_raw": "Drama",
        "imdb_primary_title": imdb_primary_title,
        "imdb_original_title": imdb_original_title,
        "imdb_start_year": imdb_start_year,
        "imdb_runtime_minutes": imdb_runtime_minutes,
        "imdb_genres": "Drama",
        "phase0b_v05_candidate_origin": origin,
        "phase0b_v04_director_match": director_unambiguous,
        "phase0b_v04_writer_match": writer_unambiguous,
        "phase0b_v04_unambiguous_director_match": director_unambiguous,
        "phase0b_v04_unambiguous_writer_match": writer_unambiguous,
        "phase0b_v04_title_similarity": 1.0,
        "phase0b_v04_year_diff": abs(release_year - imdb_start_year),
        "phase0b_v04_runtime_diff": abs(runtime_minutes - imdb_runtime_minutes),
        "phase0b_v04_runtime_evidence_missing": False,
        "phase0b_v04_severe_runtime_conflict": False,
        "phase0b_v04_identity_score": v04_score,
        "phase0b_v05_cast_names": cast_names,
        "phase0b_v05_cast_nconsts": "nm30|nm31",
        "phase0b_v05_cast_categories": "actor|actress",
        "phase0b_v05_cast_count": 2,
        "phase0b_v05_genre_overlap_count": 1,
        "phase0b_v05_genre_jaccard": 1.0,
        "phase0b_v05_identity_score": v04_score + 23,
    }


def test_v05_strict_writer_residual_can_auto_accept():
    from dmc_thesis.phase0b import resolve_phase0b_v05_cast_triage

    final, _ = resolve_phase0b_v05_cast_triage(
        _v04_resolution_v05(), pd.DataFrame([_v05_candidate()])
    )
    row = final.set_index("film_id").loc["unmatched"]
    assert row["accepted_imdb_id"] == "tt0099"
    assert row["phase0b_v05_acceptance_version"] == "v0.5"


def test_v05_cast_context_alone_never_auto_accepts_existing_manual():
    from dmc_thesis.phase0b import resolve_phase0b_v05_cast_triage

    c = _v05_candidate(
        film_id="manual",
        imdb_id="tt0002",
        origin="existing_v04_candidate",
        title="Example Film",
        release_year=2001,
        runtime_minutes=101,
        imdb_primary_title="Example Film",
        imdb_original_title="Example Film",
        imdb_start_year=2001,
        imdb_runtime_minutes=101,
        writer_unambiguous=True,
        director_unambiguous=True,
        v04_score=250,
        cast_names="Famous Actor|Famous Actress",
    )
    final, _ = resolve_phase0b_v05_cast_triage(_v04_resolution_v05(), pd.DataFrame([c]))
    row = final.set_index("film_id").loc["manual"]
    assert pd.isna(row["accepted_imdb_id"])
    assert row["phase0b_v05_resolution_status"] == "manual_review_cast_assisted"


def test_v05_writer_residual_year_offset_is_not_auto_accepted():
    from dmc_thesis.phase0b import resolve_phase0b_v05_cast_triage

    c = _v05_candidate(imdb_start_year=2003, v04_score=300)
    final, _ = resolve_phase0b_v05_cast_triage(_v04_resolution_v05(), pd.DataFrame([c]))
    assert pd.isna(final.set_index("film_id").loc["unmatched", "accepted_imdb_id"])


def test_v05_frozen_v04_id_is_preserved():
    from dmc_thesis.phase0b import resolve_phase0b_v05_cast_triage

    final, _ = resolve_phase0b_v05_cast_triage(
        _v04_resolution_v05(), pd.DataFrame([_v05_candidate()])
    )
    assert final.set_index("film_id").loc["frozen", "accepted_imdb_id"] == "tt0001"


def test_v05_triage_prioritizes_near_auto_and_unmatched():
    from dmc_thesis.phase0b import build_phase0b_v05_manual_review_triage

    final = _v04_resolution_v05().copy()
    final["phase0b_v05_candidate_count"] = [0, 1, 0]
    final["phase0b_v05_top_title_similarity"] = [pd.NA, 0.99, pd.NA]
    final["phase0b_v05_top_year_diff"] = [pd.NA, 0, pd.NA]
    final["phase0b_v05_top_runtime_diff"] = [pd.NA, 2, pd.NA]
    final["phase0b_v05_top_score_margin"] = [pd.NA, pd.NA, pd.NA]
    final["phase0b_v05_top_director_match"] = [False, True, False]
    final["phase0b_v05_top_writer_match"] = [False, False, False]
    final["phase0b_v05_proposed_cast_names"] = [pd.NA, "Actor One|Actor Two", pd.NA]
    final["phase0b_v05_proposed_imdb_id"] = [pd.NA, "tt0002", pd.NA]
    final.loc[final["film_id"].eq("manual"), "accepted_imdb_id"] = pd.NA
    triage = build_phase0b_v05_manual_review_triage(final).set_index("film_id")
    assert triage.loc["manual", "phase0b_v05_review_priority_rank"] == 1
    assert triage.loc["unmatched", "phase0b_v05_review_priority_rank"] == 4
    assert {"manual_decision", "manual_imdb_id", "manual_notes"}.issubset(triage.columns)


def test_v05_summary_is_target_blind_and_reconciles():
    from dmc_thesis.phase0b import (
        build_phase0b_v05_manual_review_triage,
        phase0b_v05_resolution_summary,
        resolve_phase0b_v05_cast_triage,
    )

    final, ranked = resolve_phase0b_v05_cast_triage(
        _v04_resolution_v05(), pd.DataFrame([_v05_candidate()])
    )
    triage = build_phase0b_v05_manual_review_triage(final)
    summary = phase0b_v05_resolution_summary(final, ranked, triage)
    assert summary["frozen_v04_accepted_matches"] == 1
    assert summary["v05_new_high_confidence_auto_matches"] == 1
    assert summary["total_accepted_imdb_ids_after_v05"] == 2
    assert summary["frozen_v04_ids_changed"] == 0
    assert summary["target_scores_used"] is False
    assert summary["rt_cast_field_available"] is False


def test_v05_cast_context_rejects_target_columns():
    from dmc_thesis.phase0b import annotate_phase0b_v05_context

    candidate = pd.DataFrame([_v05_candidate()])
    candidate["critic_score"] = 88
    cast = pd.DataFrame(
        {
            "imdb_id": ["tt0099"],
            "phase0b_v05_cast_names": ["Actor One"],
            "phase0b_v05_cast_nconsts": ["nm30"],
            "phase0b_v05_cast_categories": ["actor"],
            "phase0b_v05_cast_count": [1],
        }
    )
    with pytest.raises(ValueError, match="prohibits target/outcome columns"):
        annotate_phase0b_v05_context(candidate, cast)


def test_v05_resolution_handles_existing_v04_top_evidence_without_column_collision():
    from dmc_thesis.phase0b import resolve_phase0b_v05_cast_triage

    base = _v04_resolution_v05().copy()
    base["phase0b_v04_title_similarity"] = [1.0, 0.9, pd.NA]
    base["phase0b_v04_year_diff"] = [0, 0, pd.NA]
    base["phase0b_v04_runtime_diff"] = [0, 3, pd.NA]
    base["phase0b_v04_director_match"] = [True, True, False]
    base["phase0b_v04_writer_match"] = [True, False, False]
    final, _ = resolve_phase0b_v05_cast_triage(base, pd.DataFrame([_v05_candidate()]))
    assert "phase0b_v05_top_title_similarity" in final.columns
    assert not any(c.endswith("_x") or c.endswith("_y") for c in final.columns)

# ---------------------------------------------------------------------------
# Phase 0B v0.6 — Structured manual adjudication & identity freeze
# ---------------------------------------------------------------------------


def _v06_fixture():
    v05 = pd.DataFrame(
        {
            "film_id": ["auto", "candidate", "external", "unresolved"],
            "title": ["Auto Film", "Candidate Film", "External Film", "Lost Film"],
            "release_year": [2000, 2001, 2002, 2003],
            "runtime_minutes": [100, 101, 102, 103],
            "director_raw": ["Auto Dir", "Cand Dir", "Ext Dir", "Lost Dir"],
            "writer_raw": ["Auto W", "Cand W", "Ext W", "Lost W"],
            "accepted_imdb_id": ["tt0000001", pd.NA, pd.NA, pd.NA],
            "phase0b_v05_acceptance_version": ["v0.4", pd.NA, pd.NA, pd.NA],
        }
    )
    triage = pd.DataFrame(
        {
            "film_id": ["candidate", "external", "unresolved"],
            "title": ["Candidate Film", "External Film", "Lost Film"],
            "release_year": [2001, 2002, 2003],
            "runtime_minutes": [101, 102, 103],
            "director_raw": ["Cand Dir", "Ext Dir", "Lost Dir"],
            "phase0b_v05_review_priority_rank": [1, 3, 4],
            "phase0b_v05_review_priority": [
                "priority_1_near_auto_singleton",
                "priority_3_weak_or_complex_evidence",
                "priority_4_unmatched_research",
            ],
            "phase0b_v05_review_reason": [
                "single_candidate|director_support|cast_context_available",
                "single_candidate|cast_context_available",
                "no_imdb_candidate",
            ],
            "phase0b_v05_candidate_count": [2, 1, 0],
            "phase0b_v05_proposed_imdb_id": ["tt0000002", "tt0000004", pd.NA],
            "phase0b_v05_proposed_imdb_primary_title": ["Candidate Film", "External-ish Film", pd.NA],
            "phase0b_v05_proposed_imdb_start_year": [2001, 2002, pd.NA],
            "phase0b_v05_proposed_imdb_runtime_minutes": [101, 110, pd.NA],
            "phase0b_v05_proposed_cast_names": ["Actor A|Actor B", "Actor C", pd.NA],
            "manual_decision": ["", "", ""],
            "manual_imdb_id": ["", "", ""],
            "manual_notes": ["", "", ""],
        }
    )
    candidates = pd.DataFrame(
        {
            "film_id": ["candidate", "candidate", "external"],
            "title": ["Candidate Film", "Candidate Film", "External Film"],
            "release_year": [2001, 2001, 2002],
            "runtime_minutes": [101, 101, 102],
            "director_raw": ["Cand Dir", "Cand Dir", "Ext Dir"],
            "writer_raw": ["Cand W", "Cand W", "Ext W"],
            "phase0b_v05_candidate_rank": [1, 2, 1],
            "imdb_id": ["tt0000002", "tt0000003", "tt0000004"],
            "imdb_primary_title": ["Candidate Film", "Candidate Film Alt", "External-ish Film"],
            "imdb_original_title": ["Candidate Film", "Candidate Film Alt", "External-ish Film"],
            "imdb_start_year": [2001, 2001, 2002],
            "imdb_runtime_minutes": [101, 130, 110],
            "imdb_genres": ["Drama", "Drama", "Comedy"],
            "phase0b_v04_director_match": [True, False, False],
            "phase0b_v04_writer_match": [False, False, False],
            "phase0b_v04_title_similarity": [1.0, 0.90, 0.80],
            "phase0b_v04_year_diff": [0, 0, 0],
            "phase0b_v04_runtime_diff": [0, 29, 8],
            "phase0b_v05_identity_score": [110, 70, 65],
            "phase0b_v05_cast_names": ["Actor A|Actor B", "Actor X", "Actor C"],
            "phase0b_v05_cast_categories": ["actor|actress", "actor", "actor"],
        }
    )
    return v05, triage, candidates


def _complete_v06_sheet(sheet: pd.DataFrame) -> pd.DataFrame:
    out = sheet.copy()
    idx = out.set_index("film_id").index
    out = out.set_index("film_id")
    # Known candidate acceptance.
    out.loc["candidate", "manual_decision"] = "accept_candidate"
    out.loc["candidate", "manual_imdb_id"] = "tt0000002"
    out.loc["candidate", "manual_reviewer"] = "Reviewer"
    out.loc["candidate", "manual_review_date"] = "2026-08-31"
    out.loc["candidate", "manual_confidence"] = "high"
    out.loc["candidate", "manual_notes"] = "Candidate 1 matches title/year/director."
    # Externally researched non-candidate.
    out.loc["external", "manual_decision"] = "accept_external"
    out.loc["external", "manual_imdb_id"] = "tt0000099"
    out.loc["external", "manual_reviewer"] = "Reviewer"
    out.loc["external", "manual_review_date"] = "2026-08-31"
    out.loc["external", "manual_confidence"] = "medium"
    out.loc["external", "manual_evidence_url_1"] = "https://www.imdb.com/title/tt0000099/"
    out.loc["external", "manual_notes"] = "External research resolved the title."
    # Explicit unresolved terminal state.
    out.loc["unresolved", "manual_decision"] = "unresolved"
    out.loc["unresolved", "manual_reviewer"] = "Reviewer"
    out.loc["unresolved", "manual_review_date"] = "2026-08-31"
    out.loc["unresolved", "manual_confidence"] = "low"
    out.loc["unresolved", "manual_notes"] = "No defensible IMDb identity found."
    return out.reset_index()


def test_v06_adjudication_sheet_is_target_blind_and_contains_only_unresolved():
    from dmc_thesis.phase0b import build_phase0b_v06_adjudication_sheet

    v05, triage, candidates = _v06_fixture()
    sheet = build_phase0b_v06_adjudication_sheet(
        v05, triage, candidates, top_n=3, batch_size=2, expected_unresolved_rows=3
    )
    assert sheet["film_id"].tolist() == ["candidate", "external", "unresolved"]
    assert "candidate_1_imdb_url" in sheet.columns
    assert "manual_reviewer" in sheet.columns
    assert "phase0b_v06_context_sha256" in sheet.columns
    assert sheet["manual_decision"].eq("").all()
    assert not {"critic_score", "audience_score", "score_gap"}.intersection(sheet.columns)


def test_v06_adjudication_sheet_rejects_target_columns():
    from dmc_thesis.phase0b import build_phase0b_v06_adjudication_sheet

    v05, triage, candidates = _v06_fixture()
    triage["critic_score"] = 90
    with pytest.raises(ValueError, match="prohibits target/outcome columns"):
        build_phase0b_v06_adjudication_sheet(v05, triage, candidates)


def test_v06_validation_accepts_known_candidate_external_and_unresolved():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    validated, report = validate_phase0b_v06_adjudication(
        completed, expected, candidates, require_complete=True
    )
    assert len(validated) == 3
    assert report["completed_rows"] == 3
    assert report["pending_rows"] == 0
    assert report["target_scores_used"] is False


def test_v06_validation_allows_partial_progress_when_not_freezing():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    partial = expected.copy()
    row = partial["film_id"].eq("candidate")
    partial.loc[row, "manual_decision"] = "accept_candidate"
    partial.loc[row, "manual_imdb_id"] = "tt0000002"
    partial.loc[row, "manual_reviewer"] = "Reviewer"
    partial.loc[row, "manual_review_date"] = "2026-08-31"
    partial.loc[row, "manual_confidence"] = "high"
    _, report = validate_phase0b_v06_adjudication(partial, expected, candidates, require_complete=False)
    assert report["completed_rows"] == 1
    assert report["pending_rows"] == 2


def test_v06_freeze_rejects_pending_rows():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        freeze_phase0b_v06_identity,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    with pytest.raises(ValueError, match="requires every row to be adjudicated"):
        freeze_phase0b_v06_identity(v05, expected, expected, candidates)


def test_v06_accept_candidate_must_be_known_candidate():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    completed.loc[completed["film_id"].eq("candidate"), "manual_imdb_id"] = "tt0000088"
    with pytest.raises(ValueError, match="is not a known v0.5 candidate"):
        validate_phase0b_v06_adjudication(completed, expected, candidates, require_complete=True)


def test_v06_accept_external_requires_evidence_and_notes():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    mask = completed["film_id"].eq("external")
    completed.loc[mask, "manual_evidence_url_1"] = ""
    completed.loc[mask, "manual_notes"] = ""
    with pytest.raises(ValueError, match="accept_external requires manual_evidence_url_1"):
        validate_phase0b_v06_adjudication(completed, expected, candidates, require_complete=True)


def test_v06_unresolved_requires_blank_imdb_id_and_notes():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    mask = completed["film_id"].eq("unresolved")
    completed.loc[mask, "manual_imdb_id"] = "tt0000077"
    with pytest.raises(ValueError, match="unresolved decision must leave manual_imdb_id blank"):
        validate_phase0b_v06_adjudication(completed, expected, candidates, require_complete=True)


def test_v06_detects_noneditable_context_tampering():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    tampered = expected.copy()
    tampered.loc[tampered["film_id"].eq("candidate"), "title"] = "Wrong Title"
    with pytest.raises(ValueError, match="non-editable review context was modified"):
        validate_phase0b_v06_adjudication(tampered, expected, candidates)


def test_v06_identity_freeze_preserves_auto_and_applies_manual_decisions():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        freeze_phase0b_v06_identity,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    identity, summary, collisions = freeze_phase0b_v06_identity(v05, completed, expected, candidates)
    got = identity.set_index("film_id")
    assert got.loc["auto", "final_imdb_id"] == "tt0000001"
    assert got.loc["candidate", "final_imdb_id"] == "tt0000002"
    assert got.loc["external", "final_imdb_id"] == "tt0000099"
    assert pd.isna(got.loc["unresolved", "final_imdb_id"])
    assert got["phase0b_v06_identity_frozen"].all()
    assert summary["frozen_v05_ids_changed"] == 0
    assert summary["final_imdb_ids_populated"] == 3
    assert summary["manual_unresolved_rows"] == 1
    assert summary["target_scores_used"] is False
    assert collisions.empty


def test_v06_duplicate_final_imdb_ids_are_reported_not_silently_deduped():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        freeze_phase0b_v06_identity,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    # Use an external decision to map another RT row to the already frozen auto identity.
    mask = completed["film_id"].eq("external")
    completed.loc[mask, "manual_imdb_id"] = "tt0000001"
    identity, summary, collisions = freeze_phase0b_v06_identity(v05, completed, expected, candidates)
    assert len(identity) == 4
    assert summary["duplicate_imdb_identity_ids"] == 1
    assert set(collisions["film_id"]) == {"auto", "external"}


def test_v06_validation_rejects_invalid_imdb_id_format():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    completed.loc[completed["film_id"].eq("external"), "manual_imdb_id"] = "12345"
    with pytest.raises(ValueError, match="requires a valid tt"):
        validate_phase0b_v06_adjudication(completed, expected, candidates, require_complete=True)


def test_v06_adjudication_survives_csv_string_roundtrip(tmp_path):
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        validate_phase0b_v06_adjudication,
    )
    from dmc_thesis.reproducibility import write_csv_deterministic

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    path = tmp_path / "adjudication.csv"
    write_csv_deterministic(expected, path)
    observed = pd.read_csv(path, dtype=str, keep_default_na=False)
    _, report = validate_phase0b_v06_adjudication(observed, expected, candidates, require_complete=False)
    assert report["pending_rows"] == 3


def test_v07_working_identity_uses_auto_and_only_completed_manual_accepts():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        build_phase0b_v07_working_identity,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    partial = expected.copy()
    mask = partial["film_id"].eq("candidate")
    partial.loc[mask, "manual_decision"] = "accept_candidate"
    partial.loc[mask, "manual_imdb_id"] = "tt0000002"
    partial.loc[mask, "manual_reviewer"] = "Reviewer"
    partial.loc[mask, "manual_review_date"] = "2026-08-31"
    partial.loc[mask, "manual_confidence"] = "high"
    working, summary = build_phase0b_v07_working_identity(
        v05, adjudication=partial, expected_sheet=expected, candidate_sheet=candidates
    )
    got = working.set_index("film_id")
    assert got.loc["auto", "phase0b_v07_working_imdb_id"] == "tt0000001"
    assert got.loc["candidate", "phase0b_v07_working_imdb_id"] == "tt0000002"
    assert pd.isna(got.loc["external", "phase0b_v07_working_imdb_id"])
    assert pd.isna(got.loc["unresolved", "phase0b_v07_working_imdb_id"])
    assert summary["frozen_v05_auto_accepted_rows"] == 1
    assert summary["completed_manual_accepts_incorporated"] == 1
    assert summary["identity_rows_pending_or_unresolved"] == 2
    assert summary["target_scores_used"] is False


def test_v07_working_identity_preserves_explicit_unresolved_as_missing():
    from dmc_thesis.phase0b import (
        build_phase0b_v06_adjudication_sheet,
        build_phase0b_v07_working_identity,
    )

    v05, triage, candidates = _v06_fixture()
    expected = build_phase0b_v06_adjudication_sheet(v05, triage, candidates, expected_unresolved_rows=3)
    completed = _complete_v06_sheet(expected)
    working, _ = build_phase0b_v07_working_identity(
        v05, adjudication=completed, expected_sheet=expected, candidate_sheet=candidates
    )
    got = working.set_index("film_id")
    assert got.loc["external", "phase0b_v07_working_imdb_id"] == "tt0000099"
    assert pd.isna(got.loc["unresolved", "phase0b_v07_working_imdb_id"])
    assert got.loc["unresolved", "phase0b_v07_identity_state"] == "identity_explicitly_unresolved"


def test_v07_feature_scope_prefers_imdb_runtime_and_flags_non_movie():
    from dmc_thesis.phase0b import classify_phase0b_v07_feature_scope

    working = pd.DataFrame({
        "film_id": ["a", "b", "c", "d", "e"],
        "phase0b_v07_working_imdb_id": ["tt1", "tt2", "tt3", "tt4", pd.NA],
        "runtime_minutes": [100, 100, 90, 80, 120],
    })
    meta = pd.DataFrame({
        "imdb_id": ["tt1", "tt2", "tt3", "tt4"],
        "imdb_title_type": ["movie", "movie", "short", "movie"],
        "imdb_runtime_minutes": [95, 35, 15, pd.NA],
    })
    out, summary = classify_phase0b_v07_feature_scope(working, meta, feature_minutes=40)
    got = out.set_index("film_id")
    assert got.loc["a", "phase0b_v07_feature_status"] == "feature_confirmed_imdb_movie_gt40"
    assert got.loc["b", "phase0b_v07_feature_status"] == "review_imdb_movie_runtime_le40"
    assert got.loc["c", "phase0b_v07_feature_status"] == "review_non_movie_imdb_title_type"
    assert got.loc["d", "phase0b_v07_feature_status"] == "feature_provisional_rt_runtime_fallback_gt40"
    assert got.loc["e", "phase0b_v07_feature_status"] == "identity_pending"
    assert summary["final_exclusions_made"] == 0


def test_v07_tmdb_release_payload_requires_us_type_2_or_3():
    from dmc_thesis.phase0b import summarize_tmdb_us_release_payload

    payload = {
        "results": [
            {"iso_3166_1": "GB", "release_dates": [{"type": 3, "release_date": "2000-01-01T00:00:00.000Z"}]},
            {"iso_3166_1": "US", "release_dates": [
                {"type": 1, "release_date": "2000-01-02T00:00:00.000Z"},
                {"type": 2, "release_date": "2000-02-01T00:00:00.000Z"},
                {"type": 3, "release_date": "2000-03-01T00:00:00.000Z"},
            ]},
        ]
    }
    row = summarize_tmdb_us_release_payload(
        imdb_id="tt1", tmdb_movie_id=10, find_result_count=1, release_dates_payload=payload
    )
    assert row["phase0b_v07_tmdb_release_status"] == "us_theatrical_documented_tmdb_type_2_or_3"
    assert row["tmdb_us_theatrical_release_count"] == 2
    assert row["tmdb_us_limited_theatrical_count"] == 1
    assert row["tmdb_us_wide_theatrical_count"] == 1
    assert row["tmdb_first_us_theatrical_date"] == "2000-02-01"


def test_v07_tmdb_absence_is_review_state_not_final_exclusion():
    from dmc_thesis.phase0b import summarize_tmdb_us_release_payload

    payload = {"results": [{"iso_3166_1": "US", "release_dates": [{"type": 4, "release_date": "2001-01-01"}]}]}
    row = summarize_tmdb_us_release_payload(
        imdb_id="tt2", tmdb_movie_id=11, find_result_count=1, release_dates_payload=payload
    )
    assert row["phase0b_v07_tmdb_release_status"] == "us_release_entries_but_no_tmdb_type_2_or_3"


def test_v07_provisional_scope_only_marks_feature_plus_us_theatrical_in_scope():
    from dmc_thesis.phase0b import build_phase0b_v07_provisional_scope

    feature = pd.DataFrame({
        "film_id": ["in", "no_us", "feature_review", "pending"],
        "phase0b_v07_working_imdb_id": ["tt1", "tt2", "tt3", pd.NA],
        "phase0b_v07_feature_status": [
            "feature_confirmed_imdb_movie_gt40",
            "feature_confirmed_imdb_movie_gt40",
            "review_imdb_movie_runtime_le40",
            "identity_pending",
        ],
        "phase0b_v07_feature_usable_provisionally": [True, True, False, False],
    })
    evidence = pd.DataFrame({
        "imdb_id": ["tt1", "tt2", "tt3"],
        "phase0b_v07_tmdb_release_status": [
            "us_theatrical_documented_tmdb_type_2_or_3",
            "no_us_release_entries_in_tmdb_payload",
            "us_theatrical_documented_tmdb_type_2_or_3",
        ],
    })
    out, summary = build_phase0b_v07_provisional_scope(feature, evidence)
    got = out.set_index("film_id")
    assert bool(got.loc["in", "phase0b_v07_provisional_in_scope"])
    assert got.loc["no_us", "phase0b_v07_provisional_scope_status"] == "us_theatrical_not_documented_in_tmdb_review"
    assert got.loc["feature_review", "phase0b_v07_provisional_scope_status"] == "feature_scope_review"
    assert got.loc["pending", "phase0b_v07_provisional_scope_status"] == "identity_pending"
    assert summary["scope_is_final"] is False
    assert summary["final_exclusions_made"] == 0


def _v08_fixture():
    return pd.DataFrame({
        "film_id": ["a", "b", "c", "d", "e"],
        "title": ["A", "B", "C", "D", "E"],
        "release_date_theaters": ["1979-01-01", "1985-02-01", "1986-03-01", "2001-04-01", "2022-05-01"],
        "release_year": [1979, 1985, 1986, 2001, 2022],
        "genres_raw": ["Drama, Mystery", "Comedy", "Comedy, Drama", "Action", None],
        "original_language_raw": ["English", "English", "French", "English", None],
        "critic_score": [80, 60, 40, 90, 20],
        "audience_score": [75, 70, 65, 85, 10],
        "phase0b_v07_working_imdb_id": ["tt1", "tt2", "tt2", "tt4", pd.NA],
        "phase0b_v07_identity_state": [
            "available_for_provisional_scope",
            "available_for_provisional_scope",
            "available_for_provisional_scope",
            "available_for_provisional_scope",
            "identity_pending",
        ],
        "phase0b_v07_identity_source": [
            "v05_auto_accepted", "v05_auto_accepted", "v05_auto_accepted",
            "v06_completed_accept_candidate_provisional", "v06_manual_pending",
        ],
        "phase0b_v07_feature_status": [
            "feature_confirmed_imdb_movie_gt40",
            "feature_confirmed_imdb_movie_gt40",
            "feature_confirmed_imdb_movie_gt40",
            "review_imdb_movie_runtime_le40",
            "identity_pending",
        ],
        "phase0b_v07_feature_usable_provisionally": [True, True, True, False, False],
        "phase0b_v07_tmdb_release_status": [
            "us_theatrical_documented_tmdb_type_2_or_3",
            "us_theatrical_documented_tmdb_type_2_or_3",
            "no_us_release_entries_in_tmdb_payload",
            "us_theatrical_documented_tmdb_type_2_or_3",
            pd.NA,
        ],
        "tmdb_us_limited_theatrical_count": [0, 1, 0, 0, pd.NA],
        "tmdb_us_wide_theatrical_count": [1, 0, 0, 1, pd.NA],
        "phase0b_v07_provisional_scope_status": [
            "provisional_in_scope",
            "provisional_in_scope",
            "us_theatrical_not_documented_in_tmdb_review",
            "feature_scope_review",
            "identity_pending",
        ],
        "phase0b_v07_provisional_in_scope": [True, True, False, False, False],
    })


def test_v08_audit_preserves_v07_scope_and_adds_observable_groups():
    from dmc_thesis.phase0b import add_phase0b_v08_audit_columns

    src = _v08_fixture()
    before = src["phase0b_v07_provisional_in_scope"].copy()
    out = add_phase0b_v08_audit_columns(src)
    pd.testing.assert_series_equal(out["phase0b_v07_provisional_in_scope"], before)
    got = out.set_index("film_id")
    assert got.loc["a", "phase0b_v08_release_decade_label"] == "1970s"
    assert got.loc["a", "phase0b_v08_primary_genre"] == "Drama"
    assert got.loc["b", "phase0b_v08_tmdb_theatrical_type_bucket"] == "type_2_limited_only"
    assert got.loc["a", "phase0b_v08_tmdb_theatrical_type_bucket"] == "type_3_theatrical_only"
    assert got.loc["e", "phase0b_v08_scope_group"] == "retained_pending_review"


def test_v08_refuses_to_repair_inconsistent_v07_status_and_flag():
    from dmc_thesis.phase0b import add_phase0b_v08_audit_columns

    src = _v08_fixture()
    src.loc[src["film_id"].eq("a"), "phase0b_v07_provisional_in_scope"] = False
    with pytest.raises(ValueError, match="inconsistent v0.7 scope status/flag"):
        add_phase0b_v08_audit_columns(src)


def test_v08_group_scope_rates_reconcile_to_seed():
    from dmc_thesis.phase0b import add_phase0b_v08_audit_columns, phase0b_v08_group_scope_rates

    audited = add_phase0b_v08_audit_columns(_v08_fixture())
    table = phase0b_v08_group_scope_rates(audited, "phase0b_v08_release_decade_label")
    assert int(table["seed_rows"].sum()) == 5
    assert int(table["provisional_in_scope_rows"].sum()) == 2
    assert int(table["retained_pending_review_rows"].sum()) == 3


def test_v08_duplicate_working_imdb_ids_are_flagged_not_deduped():
    from dmc_thesis.phase0b import add_phase0b_v08_audit_columns, phase0b_v08_duplicate_imdb_id_rows

    audited = add_phase0b_v08_audit_columns(_v08_fixture())
    dup = phase0b_v08_duplicate_imdb_id_rows(audited)
    assert len(dup) == 2
    assert set(dup["film_id"]) == {"b", "c"}
    assert set(dup["phase0b_v07_working_imdb_id"]) == {"tt2"}
    assert set(dup["duplicate_rt_row_count"].astype(int)) == {2}


def test_v08_target_diagnostics_are_post_hoc_and_do_not_change_scope():
    from dmc_thesis.phase0b import build_phase0b_v08_scope_audit

    src = _v08_fixture()
    audited1, tables1, summary1 = build_phase0b_v08_scope_audit(src)
    changed = src.copy()
    changed["critic_score"] = [1, 2, 3, 4, 5]
    changed["audience_score"] = [99, 98, 97, 96, 95]
    audited2, tables2, summary2 = build_phase0b_v08_scope_audit(changed)
    pd.testing.assert_series_equal(
        audited1["phase0b_v07_provisional_in_scope"],
        audited2["phase0b_v07_provisional_in_scope"],
    )
    pd.testing.assert_frame_equal(tables1["status_counts"], tables2["status_counts"])
    assert summary1["provisional_in_scope_rows"] == summary2["provisional_in_scope_rows"] == 2
    assert summary1["target_scores_used_to_define_scope"] is False
    assert summary1["target_scores_used_post_hoc_for_selection_diagnostics"] is True
    assert not tables1["target_selection_comparison"].equals(tables2["target_selection_comparison"])


def test_v08_build_audit_reconciles_and_reports_duplicate_id_count():
    from dmc_thesis.phase0b import build_phase0b_v08_scope_audit

    audited, tables, summary = build_phase0b_v08_scope_audit(_v08_fixture())
    assert len(audited) == 5
    assert summary["seed_rows"] == 5
    assert summary["provisional_in_scope_rows"] == 2
    assert summary["retained_pending_review_rows"] == 3
    assert summary["duplicate_working_imdb_ids"] == 1
    assert summary["duplicate_rt_rows_involved"] == 2
    assert summary["scope_assignment_copied_from_v07_without_reclassification"] is True
    assert summary["final_thesis_exclusions_made"] == 0
    assert int(tables["status_counts"]["film_count"].sum()) == 5


def test_v08_target_selection_diagnostics_include_gap_and_polarization():
    from dmc_thesis.phase0b import add_phase0b_v08_audit_columns, phase0b_v08_target_selection_diagnostics

    audited = add_phase0b_v08_audit_columns(_v08_fixture())
    groups, compare = phase0b_v08_target_selection_diagnostics(audited)
    assert set(groups["scope_group"]) == {"provisional_in_scope", "retained_pending_review"}
    assert {"critic_score", "audience_score", "score_gap", "polarized_60"}.issubset(
        set(compare["variable"])
    )
    assert compare["interpretation"].eq(
        "post_scope_selection_diagnostic_only_not_an_inclusion_input"
    ).all()


def test_v081_attach_phase0_targets_to_scope_without_targets_preserves_scope():
    from dmc_thesis.phase0b import attach_phase0_targets_for_v08

    full = _v08_fixture()
    scope = full.drop(columns=["critic_score", "audience_score"])
    phase0 = full[["film_id", "critic_score", "audience_score"]].copy()
    out = attach_phase0_targets_for_v08(scope, phase0)
    assert len(out) == len(scope) == 5
    assert out["film_id"].tolist() == scope["film_id"].tolist()
    pd.testing.assert_series_equal(
        out["phase0b_v07_provisional_in_scope"],
        scope["phase0b_v07_provisional_in_scope"],
        check_names=True,
    )
    pd.testing.assert_series_equal(out["critic_score"], phase0["critic_score"], check_names=True)
    pd.testing.assert_series_equal(out["audience_score"], phase0["audience_score"], check_names=True)


def test_v081_attach_phase0_targets_rejects_missing_scope_ids_in_phase0():
    from dmc_thesis.phase0b import attach_phase0_targets_for_v08

    full = _v08_fixture()
    scope = full.drop(columns=["critic_score", "audience_score"])
    phase0 = full.loc[full["film_id"].ne("e"), ["film_id", "critic_score", "audience_score"]].copy()
    with pytest.raises(ValueError, match="absent from canonical Phase 0"):
        attach_phase0_targets_for_v08(scope, phase0)


def test_v081_attach_phase0_targets_rejects_disagreeing_preexisting_targets():
    from dmc_thesis.phase0b import attach_phase0_targets_for_v08

    scope = _v08_fixture()
    phase0 = scope[["film_id", "critic_score", "audience_score"]].copy()
    phase0.loc[phase0["film_id"].eq("a"), "critic_score"] = 1
    with pytest.raises(ValueError, match="pre-existing critic_score disagrees"):
        attach_phase0_targets_for_v08(scope, phase0)


def _v082_override_fixture():
    return pd.DataFrame({
        "film_id": ["b"],
        "prior_working_imdb_id": ["tt2"],
        "corrected_imdb_id": ["tt22"],
        "correction_reason": ["documented duplicate audit correction"],
        "evidence_url_1": ["https://www.imdb.com/title/tt22/"],
        "evidence_url_2": ["https://example.com/evidence"],
        "reviewed_by": ["project_research_audit"],
        "review_date": ["2026-08-31"],
        "correction_version": ["v0.8.2"],
    })


def _v082_metadata_fixture():
    return pd.DataFrame({
        "imdb_id": ["tt22"],
        "imdb_title_type": ["movie"],
        "imdb_primary_title": ["Correct B"],
        "imdb_original_title": ["Correct B"],
        "imdb_start_year": [1985],
        "imdb_runtime_minutes": [100],
        "imdb_genres": ["Documentary"],
    })


def _v082_tmdb_fixture():
    return pd.DataFrame({
        "imdb_id": ["tt22"],
        "tmdb_movie_id": [222],
        "tmdb_find_movie_result_count": [1],
        "tmdb_us_release_entry_count": [1],
        "tmdb_us_theatrical_release_count": [1],
        "tmdb_us_limited_theatrical_count": [1],
        "tmdb_us_wide_theatrical_count": [0],
        "tmdb_first_us_theatrical_date": ["1985-02-01"],
        "tmdb_us_theatrical_dates": ["1985-02-01"],
        "phase0b_v07_tmdb_release_status": ["us_theatrical_documented_tmdb_type_2_or_3"],
        "tmdb_retrieved_at_utc": ["2026-08-31T00:00:00+00:00"],
    })


def test_v082_genre_repair_attaches_canonical_phase0_genre_strictly():
    from dmc_thesis.phase0b import attach_phase0_genre_for_v082

    scope = _v08_fixture().drop(columns=["genres_raw"])
    phase0 = _v08_fixture()[["film_id", "genres_raw"]].copy()
    out = attach_phase0_genre_for_v082(scope, phase0)
    assert out["genres_raw"].tolist()[:4] == ["Drama, Mystery", "Comedy", "Comedy, Drama", "Action"]
    assert pd.isna(out.loc[out["film_id"].eq("e"), "genres_raw"]).all()


def test_v082_genre_repair_rejects_disagreeing_existing_genre():
    from dmc_thesis.phase0b import attach_phase0_genre_for_v082

    scope = _v08_fixture().copy()
    phase0 = scope[["film_id", "genres_raw"]].copy()
    phase0.loc[phase0["film_id"].eq("a"), "genres_raw"] = "Comedy"
    with pytest.raises(ValueError, match="genres_raw disagrees"):
        attach_phase0_genre_for_v082(scope, phase0)


def test_v082_override_validation_requires_exact_frozen_prior_identity():
    from dmc_thesis.phase0b import validate_phase0b_v082_identity_overrides

    scope = _v08_fixture()
    overrides = _v082_override_fixture()
    got = validate_phase0b_v082_identity_overrides(scope, overrides)
    assert got.loc[0, "corrected_imdb_id"] == "tt22"
    bad = overrides.copy()
    bad.loc[0, "prior_working_imdb_id"] = "tt999"
    with pytest.raises(ValueError, match="does not match frozen v0.7 identity"):
        validate_phase0b_v082_identity_overrides(scope, bad)


def test_v082_effective_scope_preserves_v07_history_and_changes_only_override_layer():
    from dmc_thesis.phase0b import build_phase0b_v082_effective_scope

    scope = _v08_fixture().copy()
    scope["runtime_minutes"] = [90, 100, 100, 30, 80]
    # Supply minimal v0.7 IMDb metadata columns used as effective defaults.
    scope["imdb_title_type"] = ["movie", "movie", "movie", "movie", pd.NA]
    scope["imdb_primary_title"] = ["A", "Wrong B", "C", "D", pd.NA]
    scope["imdb_original_title"] = scope["imdb_primary_title"]
    scope["imdb_start_year"] = scope["release_year"]
    scope["imdb_runtime_minutes"] = [90, 100, 100, 30, pd.NA]
    scope["imdb_genres"] = ["Drama", "Comedy", "Comedy", "Action", pd.NA]
    scope["tmdb_movie_id"] = [1, 2, 2, 4, pd.NA]
    scope["tmdb_find_movie_result_count"] = [1, 1, 1, 1, pd.NA]
    scope["tmdb_us_release_entry_count"] = [1, 1, 0, 1, pd.NA]
    scope["tmdb_us_theatrical_release_count"] = [1, 1, 0, 1, pd.NA]
    scope["tmdb_first_us_theatrical_date"] = ["1979-01-01", "1985-02-01", pd.NA, "2001-04-01", pd.NA]
    scope["tmdb_us_theatrical_dates"] = scope["tmdb_first_us_theatrical_date"]
    scope["tmdb_retrieved_at_utc"] = "2026-08-31T00:00:00+00:00"

    out, audit, summary = build_phase0b_v082_effective_scope(
        scope, _v082_override_fixture(), _v082_metadata_fixture(), _v082_tmdb_fixture()
    )
    got = out.set_index("film_id")
    assert got.loc["b", "phase0b_v07_working_imdb_id"] == "tt2"
    assert got.loc["b", "phase0b_v082_effective_imdb_id"] == "tt22"
    assert got.loc["b", "phase0b_v082_prior_working_imdb_id"] == "tt2"
    assert bool(got.loc["b", "phase0b_v082_identity_override_applied"])
    assert got.loc["b", "phase0b_v082_imdb_primary_title"] == "Correct B"
    assert got.loc["b", "phase0b_v082_tmdb_release_status"] == "us_theatrical_documented_tmdb_type_2_or_3"
    assert bool(got.loc["b", "phase0b_v082_provisional_in_scope"])
    # Row a is not overridden and must remain byte-for-byte equivalent in scope decision.
    assert got.loc["a", "phase0b_v082_effective_imdb_id"] == got.loc["a", "phase0b_v07_working_imdb_id"]
    assert bool(got.loc["a", "phase0b_v082_provisional_in_scope"]) == bool(got.loc["a", "phase0b_v07_provisional_in_scope"])
    assert summary["non_override_scope_changes"] == 0
    assert len(audit) == 1


def test_v082_effective_scope_can_change_only_documented_override_scope_status():
    from dmc_thesis.phase0b import build_phase0b_v082_effective_scope

    scope = _v08_fixture().copy()
    scope["runtime_minutes"] = [90, 100, 100, 30, 80]
    scope["imdb_title_type"] = ["movie", "movie", "movie", "movie", pd.NA]
    scope["imdb_primary_title"] = ["A", "Wrong B", "C", "D", pd.NA]
    scope["imdb_original_title"] = scope["imdb_primary_title"]
    scope["imdb_start_year"] = scope["release_year"]
    scope["imdb_runtime_minutes"] = [90, 100, 100, 30, pd.NA]
    scope["imdb_genres"] = ["Drama", "Comedy", "Comedy", "Action", pd.NA]
    # Make b incorrectly pending in the frozen source to verify only the override can repair it.
    scope.loc[scope["film_id"].eq("b"), "phase0b_v07_provisional_scope_status"] = "us_theatrical_not_documented_in_tmdb_review"
    scope.loc[scope["film_id"].eq("b"), "phase0b_v07_provisional_in_scope"] = False
    scope.loc[scope["film_id"].eq("b"), "phase0b_v07_tmdb_release_status"] = "no_us_release_entries_in_tmdb_payload"
    out, _, summary = build_phase0b_v082_effective_scope(
        scope, _v082_override_fixture(), _v082_metadata_fixture(), _v082_tmdb_fixture()
    )
    got = out.set_index("film_id")
    assert bool(got.loc["b", "phase0b_v082_provisional_in_scope"])
    assert bool(got.loc["b", "phase0b_v082_scope_changed_from_v07"])
    assert summary["scope_changes_due_to_documented_overrides"] == 1
    assert summary["non_override_scope_changes"] == 0


def test_v082_audit_uses_repaired_genre_and_effective_identity_for_duplicates():
    from dmc_thesis.phase0b import (
        build_phase0b_v082_effective_scope,
        build_phase0b_v082_scope_audit,
    )

    scope = _v08_fixture().copy()
    scope["runtime_minutes"] = [90, 100, 100, 30, 80]
    scope["imdb_title_type"] = ["movie", "movie", "movie", "movie", pd.NA]
    scope["imdb_primary_title"] = ["A", "Wrong B", "C", "D", pd.NA]
    scope["imdb_original_title"] = scope["imdb_primary_title"]
    scope["imdb_start_year"] = scope["release_year"]
    scope["imdb_runtime_minutes"] = [90, 100, 100, 30, pd.NA]
    scope["imdb_genres"] = ["Drama", "Comedy", "Comedy", "Action", pd.NA]
    effective, _, _ = build_phase0b_v082_effective_scope(
        scope, _v082_override_fixture(), _v082_metadata_fixture(), _v082_tmdb_fixture()
    )
    audited, tables, summary = build_phase0b_v082_scope_audit(effective)
    genres = tables["by_primary_genre"].set_index("group_value")
    assert int(genres.loc["Drama", "seed_rows"]) == 1
    assert int(genres.loc["Comedy", "seed_rows"]) == 2
    assert summary["primary_genre_nonmissing_rows"] == 4
    # b moves off tt2, so the duplicate between b and c disappears.
    assert tables["duplicate_imdb_ids"].empty
    assert summary["duplicate_effective_imdb_ids"] == 0
    assert len(audited) == 5
