import numpy as np
import pandas as pd
import pytest

from dmc_thesis.reviews import (
    RAW_REVIEW_COLUMNS,
    aggregate_critic_review_support,
    attach_critic_review_reliability,
    wilson_interval,
)


def _review_row(**overrides):
    row = {c: None for c in RAW_REVIEW_COLUMNS}
    row.update({
        "id": "film_a",
        "reviewId": "r1",
        "creationDate": "2023-01-01",
        "criticName": "Critic A",
        "isTopCritic": False,
        "originalScore": "3/4",
        "reviewState": "fresh",
        "publicatioName": "Paper A",
        "reviewText": "Good.",
        "scoreSentiment": "POSITIVE",
        "reviewUrl": "https://example.com/r1",
    })
    row.update(overrides)
    return row


def test_review_aggregate_deduplicates_exact_review_ids(tmp_path):
    rows = [
        _review_row(),
        _review_row(),  # exact duplicate reviewId: should collapse
        _review_row(reviewId="r2", reviewState="rotten", scoreSentiment="NEGATIVE", criticName="Critic B"),
        _review_row(id="film_b", reviewId="r3", isTopCritic=True, criticName="Critic C"),
    ]
    path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    agg, audit = aggregate_critic_review_support(path, chunksize=2)
    a = agg.set_index("film_id").loc["film_a"]
    assert audit["raw_review_rows"] == 4
    assert audit["distinct_review_ids"] == 3
    assert audit["redundant_review_rows"] == 1
    assert audit["conflicting_review_ids"] == 0
    assert a["archived_critic_review_count"] == 2
    assert a["archived_fresh_critic_review_count"] == 1
    assert a["archived_rotten_critic_review_count"] == 1
    assert a["archived_distinct_critic_count"] == 2


def test_review_aggregate_rejects_conflicting_review_ids(tmp_path):
    rows = [
        _review_row(),
        _review_row(reviewState="rotten", scoreSentiment="NEGATIVE"),
    ]
    path = tmp_path / "reviews.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="conflicting repeated reviewId"):
        aggregate_critic_review_support(path, chunksize=1)


def test_wilson_interval_narrows_with_more_reviews():
    low5, high5 = wilson_interval(np.array([3]), np.array([5]))
    low100, high100 = wilson_interval(np.array([60]), np.array([100]))
    assert (high100 - low100)[0] < (high5 - low5)[0]


def test_attach_review_reliability_preserves_stored_critic_score():
    films = pd.DataFrame({"film_id": ["a"], "critic_score": [70]})
    support = pd.DataFrame({
        "film_id": ["a"],
        "archived_critic_review_count": [10],
        "archived_fresh_critic_review_count": [7],
        "archived_rotten_critic_review_count": [3],
        "archived_top_critic_review_count": [2],
        "archived_distinct_critic_count": [10],
        "archived_distinct_publication_count": [8],
        "archived_review_first_date": [pd.Timestamp("2023-01-01")],
        "archived_review_last_date": [pd.Timestamp("2023-01-10")],
    })
    out = attach_critic_review_reliability(
        films,
        support,
        film_id_col="film_id",
        critic_score_col="critic_score",
        support_band_edges=[5, 10, 20, 40, 80, 160],
    )
    assert out.loc[0, "critic_score"] == 70
    assert out.loc[0, "archived_tomatometer_reconstructed_rounded"] == 70
    assert out.loc[0, "archived_tomatometer_abs_error_pp"] == 0
    assert out.loc[0, "archived_critic_review_count_band"] == "10-19"


def test_review_support_fields_are_rejected_as_primary_features():
    from dmc_thesis.features import assert_no_known_leakage
    with pytest.raises(ValueError):
        assert_no_known_leakage(["runtime_minutes", "archived_critic_review_count"])
