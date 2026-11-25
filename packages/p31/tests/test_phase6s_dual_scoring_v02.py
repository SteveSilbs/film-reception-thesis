"""Synthetic-data tests only. No production critic text is embedded in this package."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_phase6s_dual_scoring_v02 import (
    CSV_COLUMNS, FilmAggregate, classify_textblob, classify_vader, describe,
    execute, film_records, normalize, score_one, sha256_file, verdict, sentiment_label,
    top_critic, validate_preflight, review_schema,
)


class FakeTextBlob:
    def __init__(self, text):
        if "excellent" in text.lower():
            self.sentiment = SimpleNamespace(polarity=0.8, subjectivity=0.75)
        elif "terrible" in text.lower():
            self.sentiment = SimpleNamespace(polarity=-0.8, subjectivity=0.75)
        else:
            self.sentiment = SimpleNamespace(polarity=0.0, subjectivity=0.0)


class FakeVader:
    def polarity_scores(self, text):
        if "excellent" in text.lower():
            return dict(compound=0.8, pos=0.8, neu=0.2, neg=0.0)
        if "terrible" in text.lower():
            return dict(compound=-0.8, pos=0.0, neu=0.2, neg=0.8)
        return dict(compound=0.0, pos=0.0, neu=1.0, neg=0.0)


def test_normalization_retains_vader_signals():
    assert normalize("  NOT&nbsp;terrible!!!\r\n ") == "NOT terrible!!!"
    assert normalize("  He&#39;s &amp; he&#8217;s  here  ") == "He's & he’s here"


def test_reference_labels_are_not_independent_ground_truths():
    assert verdict("Fresh") == "positive"
    assert verdict("Rotten") == "negative"
    assert sentiment_label("negative") == "negative"
    assert sentiment_label("fresh") is None
    assert top_critic("TRUE") is True
    assert top_critic("false") is False


def test_threshold_boundaries_from_frozen_design():
    assert classify_textblob(-0.05, .05) == "neutral"
    assert classify_textblob(+0.05, .05) == "neutral"
    assert classify_textblob(-0.051, .05) == "negative"
    assert classify_vader(-0.05, .05) == "negative"
    assert classify_vader(+0.05, .05) == "positive"
    assert classify_vader(0.0, .05) == "neutral"


def test_dual_scores_and_precision():
    a = score_one("This film is excellent", FakeTextBlob, FakeVader(), .05, .05)
    assert a["textblob_polarity"] == a["vader_compound"] == .8
    assert a["methods_same_class"] is True
    assert a["textblob_subjectivity"] == .75
    b = score_one("This film is terrible", FakeTextBlob, FakeVader(), .05, .05)
    assert b["textblob_class"] == b["vader_class"] == "negative"
    c = score_one("A description of a movie", FakeTextBlob, FakeVader(), .05, .05)
    assert c["textblob_class"] == c["vader_class"] == "neutral"


def test_nonfinite_scores_rejected():
    class BadVader:
        def polarity_scores(self, _):
            return {"compound": float('nan'), "pos": 0, "neu": 1, "neg": 0}
    with pytest.raises(ValueError, match="Nonfinite"):
        score_one("film", FakeTextBlob, BadVader(), .05, .05)


def test_vader_zero_mass_lexicon_edge_case_is_recordable():
    class ZeroVader:
        def polarity_scores(self, _):
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0}
    assert score_one("...", FakeTextBlob, ZeroVader(), .05, .05)["vader_class"] == "neutral"


def test_film_aggregation_preserves_empty_films():
    fa = FilmAggregate()
    for k, val in enumerate([.8, -.8]):
        fa.add({"textblob_polarity": val, "vader_compound": val,
                "textblob_subjectivity": .5, "methods_same_class": True,
                "textblob_class": "positive" if k == 0 else "negative",
                "vader_class": "positive" if k == 0 else "negative",
                "reference_label": "positive" if k == 0 else "negative",
                "is_top_critic": k == 0})
    out = list(film_records(["a", "b"], {"a": fa}))
    assert len(out) == 2
    assert out[0]["review_count"] == 2
    assert out[0]["mean_vader_compound"] == 0
    assert out[0]["top_critic_review_count"] == 1
    assert out[0]["other_critic_review_count"] == 1
    assert out[1]["review_count"] == 0
    assert out[1]["mean_vader_compound"] is None
    assert describe([]) == (None, None, None, None)
    assert describe([.8])[1] is None


def test_schema_does_not_export_prohibited_columns():
    pa = pytest.importorskip("pyarrow")
    names = set(review_schema(pa).names)
    assert {"film_id", "review_key_sha256", "vader_compound", "textblob_polarity"} <= names
    assert names.isdisjoint({"reviewText", "reviewId", "reviewUrl", "criticName", "publicatioName", "originalScore"})


def test_synthetic_end_to_end(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    import csv
    root = tmp_path
    for d in ("data/raw", "data/processed", "config", "reports/phase6s/v01_preflight"):
        (root / d).mkdir(parents=True, exist_ok=True)
    master = root / "data/processed/master.parquet"
    pd.DataFrame({"film_id": ["fA", "fB", "fC"]}).to_parquet(master, index=False)
    raw = root / "data/raw/reviews.csv"
    review_rows = [
        ("fA", "r1", "This film was excellent", "fresh", "positive", "true"),
        ("fA", "r1", "This film was excellent", "fresh", "positive", "true"),
        ("fA", "r2", "This film was terrible", "rotten", "negative", "false"),
        ("fB", "r3", "  ", "fresh", "positive", "false"),
        ("fB", "r4", "Nothing specific", "fresh", "positive", "true"),
        ("fX", "r5", "This film was excellent", "fresh", "positive", "true"),
    ]
    with raw.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for film_id, rid, txt, state, sentiment, top in review_rows:
            w.writerow({"id": film_id, "reviewId": rid, "reviewText": txt,
                        "reviewState": state, "scoreSentiment": sentiment,
                        "isTopCritic": top, "creationDate": "1800-01-01" if rid == 'r4' else "2022-01-01"})
    review_digest = sha256_file(raw)
    design = {"source": {"review_csv_relative_path": "data/raw/reviews.csv",
                         "master_relative_path": "data/processed/master.parquet",
                         "expected_sha256": review_digest,
                         "expected_rows": 6, "expected_distinct_reviews": 5,
                         "expected_duplicate_ids": 1},
              "required_models": {
                  "textblob": {"primary_polarity_bins": {"neutral_inclusive": [-.05, .05]}},
                  "vader": {"primary_compound_bins": {"positive_if_greater_than_or_equal": .05}}}}
    config = root / "config/phase6s_design_freeze_v01.json"
    config.write_text(json.dumps(design))
    pre = {"status": "GO_FOR_V02_DUAL_SCORING", "failed_checks": [], "checks": {"all": True},
           "design_config_sha256": sha256_file(config), "review_source_sha256": review_digest,
           "canonical_master": {"row_count": 3},
           "review_diagnostics": {"canonical_counts": {"score_eligible_review_rows": 3}},
           "prior_phase6a_source_verification": {"all_present_and_unchanged": True, "files": []}}
    prepath = root / "reports/phase6s/v01_preflight/report.json"
    prepath.write_text(json.dumps(pre))
    spec = {"frozen_design_config_sha256": sha256_file(config),
            "frozen_raw_review_sha256": review_digest,
            "required_preflight_status": "GO_FOR_V02_DUAL_SCORING",
            "expected_canonical_review_rows_including_missing_text": 4,
            "expected_canonical_score_eligible_rows": 3,
            "expected_canonical_missing_text_rows": 1,
            "expected_canonical_top_critic_eligible_rows": 2,
            "expected_canonical_review_date_placeholder_rows": 1,
            "expected_unique_films": 3,
            "expected_films_with_text": 2, "expected_films_ge5": 0,
            "expected_films_top_ge3": 0,
            "processing": {"review_batch_size": 2},
            "outputs": {
                "review_parquet": "data/processed/test_v02_reviews.parquet",
                "film_parquet": "data/processed/test_v02_films.parquet",
                "report_json": "reports/phase6s/v02_dual_scoring/report.json",
                "summary_txt": "reports/phase6s/v02_dual_scoring/summary.txt"}}
    (root / "config/phase6s_v02_scoring_spec.json").write_text(json.dumps(spec))
    original_sha = sha256_file(raw)
    assert execute(root, spec, design, pre, config, prepath, {"mocked": "yes"}, FakeTextBlob, FakeVader()) == 0
    reviews = pd.read_parquet(root / spec["outputs"]["review_parquet"])
    films = pd.read_parquet(root / spec["outputs"]["film_parquet"])
    assert len(reviews) == 3
    assert len(films) == 3
    assert films.set_index("film_id").loc["fC", "review_count"] == 0
    assert int(reviews["is_top_critic"].sum()) == 2
    assert set(reviews["review_key_sha256"]) == {hashlib.sha256(x.encode()).hexdigest() for x in ['r1','r2','r4']}
    assert sha256_file(raw) == original_sha
    report = json.loads((root / spec["outputs"]["report_json"]).read_text())
    assert report["status"] == "PASS_V02_DUAL_SCORING"
    assert report["counts"]["score_eligible_review_rows"] == 3
    from verify_phase6s_v02_outputs import verify
    assert verify(root)["status"] == "PASS_V02_VERIFY"
    with pytest.raises(FileExistsError):
        execute(root, spec, design, pre, config, prepath, {"mocked": "yes"}, FakeTextBlob, FakeVader())


def test_preflight_gate_rejects_frozen_config_change(tmp_path):
    config = tmp_path / "freeze.json"
    config.write_text('{"different":true}')
    pre = {"status": "GO_FOR_V02_DUAL_SCORING", "failed_checks": [], "checks": {"x": True},
           "design_config_sha256": "previous"}
    spec = {"frozen_design_config_sha256": "previous", "required_preflight_status": "GO_FOR_V02_DUAL_SCORING"}
    with pytest.raises(ValueError, match="config"):
        validate_preflight(tmp_path, spec, {}, pre, config, tmp_path / "report.json")
