"""No raw film data required. Tests never touch original DMC CSV/Parquet."""
from __future__ import annotations
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_phase6s_preflight_v01 import (  # noqa: E402
    sentiment_clean_v01, verdict_label, polarity_label, textblob_class,
    vader_class, scan_reviews, model_fixture_checks,
)


def test_clean_preserves_negation_caps_punctuation():
    assert sentiment_clean_v01("  NOT&nbsp;good!!! \r\n") == "NOT good!!!"
    assert sentiment_clean_v01("it's   not  good,  actually.") == "it's not good, actually."
    assert sentiment_clean_v01("I &#39;love&#39; it &amp; hated it.") == "I 'love' it & hated it."


def test_binary_reference_mapping():
    assert verdict_label("Fresh") == "positive"
    assert verdict_label("rotten") == "negative"
    assert polarity_label("positive") == "positive"
    assert polarity_label("positive-negative") is None
    assert verdict_label("unknown") is None


def test_prespecified_thresholds():
    assert textblob_class(-0.05) == "neutral"
    assert textblob_class(0.05) == "neutral"
    assert textblob_class(0.051) == "positive"
    assert vader_class(-0.05) == "negative"
    assert vader_class(0.05) == "positive"
    assert vader_class(0) == "neutral"


def _write_csv(path, rows):
    columns = ["id", "reviewId", "creationDate", "criticName", "isTopCritic",
               "originalScore", "reviewState", "publicatioName", "reviewText", "scoreSentiment", "reviewUrl"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**dict.fromkeys(columns, ""), **row})


def test_stream_join_duplicate_and_labels(tmp_path):
    csv_path = tmp_path / "fake.csv"
    records = [
        dict(id="filmA", reviewId="r1", reviewText="  NOT&nbsp;bad!!!  ", reviewState="fresh", scoreSentiment="POSITIVE", creationDate="2022-09-01", isTopCritic="true"),
        dict(id="filmA", reviewId="r1", reviewText="  NOT&nbsp;bad!!!  ", reviewState="fresh", scoreSentiment="POSITIVE", creationDate="2022-09-01", isTopCritic="true"),
        dict(id="filmB", reviewId="r2", reviewText="Horrible movie", reviewState="rotten", scoreSentiment="negative", creationDate="1800-01-01"),
        dict(id="filmX", reviewId="r3", reviewText="Great movie", reviewState="fresh", scoreSentiment="positive", creationDate="2022-09-01"),
        dict(id="filmB", reviewId="r4", reviewText="  ", reviewState="rotten", scoreSentiment="negative", creationDate="2020-02-01"),
    ]
    _write_csv(csv_path, records)
    report = scan_reviews(csv_path, {"filmA", "filmB", "filmC"})
    assert report["counts"]["raw_rows"] == 5
    assert report["counts"]["duplicate_review_ids"] == 1
    assert report["counts"].get("conflicting_duplicate_ids", 0) == 0
    assert report["counts"]["distinct_review_rows"] == 4
    assert report["canonical_counts"]["score_eligible_review_rows"] == 2
    assert report["canonical_films_with_text"] == 2
    assert report["canonical_films_without_text"] == 1
    assert report["canonical_counts"]["date_1800_01_01_rows"] == 1
    assert report["canonical_counts"]["top_critic_score_eligible_rows"] == 1


def test_conflicting_duplicate_detection(tmp_path):
    csv_path = tmp_path / "fake.csv"
    _write_csv(csv_path, [
        dict(id="filmA", reviewId="r1", reviewText="Very good"),
        dict(id="filmA", reviewId="r1", reviewText="Very bad"),
    ])
    report = scan_reviews(csv_path, {"filmA"})
    assert report["counts"]["conflicting_duplicate_ids"] == 1
    assert report["counts"]["distinct_review_rows"] == 1


def test_model_fixtures_when_libraries_installed():
    from importlib.util import find_spec
    import pytest
    if find_spec("vaderSentiment") is None or find_spec("textblob") is None:
        pytest.skip("Install both sentiment libraries before full fixture run")
    result = model_fixture_checks()
    assert result["ready"], result


def test_preflight_holds_and_writes_aggregate_report_when_library_absent(monkeypatch, tmp_path):
    import json
    import build_phase6s_preflight_v01 as phase
    root = tmp_path
    config_dir = root / "config"
    config_dir.mkdir()
    (root / "reports" / "phase6a_sentiment_readiness_v01").mkdir(parents=True)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "processed").mkdir(parents=True)
    config = {
        "source": {
            "review_csv_relative_path": "data/raw/rotten_tomatoes_movie_reviews.csv",
            "master_relative_path": "data/processed/master.parquet",
            "expected_sha256": "testhash", "expected_rows": 1,
            "expected_distinct_reviews": 1, "expected_duplicate_ids": 0,
            "expected_conflicting_duplicates": 0, "expected_nonempty_text_reviews": 1,
            "expected_canonical_films": 1, "expected_canonical_films_with_text": 1,
            "expected_canonical_films_ge5_text_reviews": 0,
            "expected_canonical_films_ge3_top_critic_text_reviews": 0,
        }
    }
    (config_dir / "phase6s_design_freeze_v01.json").write_text(json.dumps(config))
    (root / "reports" / "phase6a_sentiment_readiness_v01" / "audit.json").write_text(
        json.dumps({"review_dataset": {"sha256": "testhash"},
                    "canonical_master": {"rows": 1},
                    "phase6a_source_inventory": {"files": []}}))
    _write_csv(root / "data" / "raw" / "rotten_tomatoes_movie_reviews.csv", [
        dict(id="filmA", reviewId="r1", reviewText="Great movie", reviewState="fresh", scoreSentiment="positive")
    ])
    (root / "data" / "processed" / "master.parquet").write_bytes(b"dummy")
    monkeypatch.setattr(phase, "load_master_ids", lambda p: ({"filmA"},
                        {"row_count": 1, "unique_film_id_count": 1, "blank_film_id_count": 0}))
    monkeypatch.setattr(phase, "sha256_file", lambda p: "testhash")
    monkeypatch.setattr(phase, "verify_prior_code", lambda root, audit: {"files": [], "all_present_and_unchanged": True})
    monkeypatch.setattr(phase, "model_fixture_checks", lambda: {"ready": False, "missing_packages": ["vaderSentiment"]})
    exit_code = phase.main(["--root", str(root)])
    assert exit_code == 1
    data = json.loads((root / "reports" / "phase6s" / "v01_preflight" / "report.json").read_text())
    assert data["status"] == "HOLD_FIX_PREFLIGHT_BLOCKERS"
    assert data["failed_checks"] == ["both_sentiment_libraries_ready"]
    assert data["review_diagnostics"]["canonical_counts"]["score_eligible_review_rows"] == 1
    assert "Great movie" not in json.dumps(data)
