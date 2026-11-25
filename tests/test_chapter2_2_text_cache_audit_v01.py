"""Synthetic-only QA for Chapter 2.2 cache audit. No real movie text needed."""
import importlib.util
from pathlib import Path
import json
import gzip

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_chapter2_2_text_cache_audit_v01.py"
spec = importlib.util.spec_from_file_location("text_cache_audit", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_identifiers():
    assert audit.string_id("  tt000001 ") == "tt000001"
    assert audit.string_id(None) is None
    assert audit.numeric_id("125.0") == "125"
    assert audit.numeric_id("abc") is None


def test_text_validation():
    assert not audit.usable_description("N/A")[0]
    assert not audit.usable_description("  ")[0]
    assert not audit.usable_description("A short film.", 10)[0]
    ok, count, msg = audit.usable_description("A novice investigates a strange village after discovering a secret in the forest.")
    assert ok and count >= 10 and msg == "usable"


def test_omdb_payload_id_success():
    text = "A novice investigates a strange village after discovering a secret in the forest."
    payload = {"imdbID": "tt1234567", "Plot": text, "Response": "True"}
    result, err = audit.source_candidate(payload, Path("tt1234567.json"), {"tt1234567": "f1"}, {}, 10)
    assert err is None and result["film_id"] == "f1" and result["source"] == "omdb_plot"
    assert result["identity"] == "payload_id" and result["usable"]


def test_omdb_filename_only_provisional():
    payload = {"Plot": "A detective investigates a series of mysteries and discovers a hidden truth."}
    result, err = audit.source_candidate(payload, Path("tt1234567.json"), {"tt1234567": "f1"}, {}, 10)
    assert err is None and result["identity"] == "filename_only"


def test_omdb_mismatched_identity_rejected():
    p = {"Plot": "A long and evocative story about some characters and their journey.", "imdbID": "tt7654321"}
    candidate, err = audit.source_candidate(p, Path("tt1234567.json"), {"tt1234567": "f1", "tt7654321": "f2"}, {}, 10)
    assert candidate is None and err == "omdb_filename_payload_id_conflict"


def test_omdb_api_failure_rejected():
    candidate, err = audit.source_candidate({"imdbID": "tt1234567", "Plot": "N/A", "Response": "False"}, Path("tt1234567.json"), {"tt1234567": "f1"}, {}, 10)
    assert candidate is None and err == "omdb_api_failure"


def test_omdb_unknown_film_rejected():
    candidate, err = audit.source_candidate({"imdbID": "tt1234567", "Plot": "A long film description with at least ten words and more.", "Response": "True"}, Path("tt1234567.json"), {}, {}, 10)
    assert candidate is None and err == "omdb_not_in_canonical"


def test_tmdb_overview_matched_by_id_not_title():
    payload = {"id": 45, "title": "A Film", "overview": "Two siblings travel across the ocean to find their missing family together."}
    candidate, err = audit.source_candidate(payload, Path("45.json"), {}, {"45": "f2"}, 10)
    assert err is None and candidate["film_id"] == "f2" and candidate["usable"]


def test_tmdb_unmatched_rejected():
    candidate, err = audit.source_candidate({"id": 48, "title": "X", "overview": "A story about a trip across the country with many friends."}, Path("48.json"), {}, {"45": "f2"}, 10)
    assert candidate is None and err == "tmdb_not_in_canonical"


def test_nested_unlinked_overview_not_accepted():
    candidate, err = audit.source_candidate({"overview": "Some long text", "results": []}, Path("results.json"), {}, {"45": "f2"}, 10)
    assert candidate is None and err == "unrecognized_text_bearing_json"


def test_keyword_hint_is_not_automatic_rejection():
    p = {"id": 45, "title": "X", "overview": "A film about the editors of Rotten Tomatoes who travel to the moon in disguise."}
    candidate, err = audit.source_candidate(p, Path("45.json"), {}, {"45": "f2"}, 10)
    assert candidate["leakage_hint"] and candidate["usable"] and err is None


def test_json_gz_parser(tmp_path):
    path = tmp_path / "tt1234567.json.gz"
    with gzip.open(path, "wt", encoding="utf8") as f:
        json.dump({"imdbID": "tt1234567", "Plot": "N/A"}, f)
    docs = list(audit.read_json_documents(path, 100000))
    assert len(docs) == 1 and docs[0]["Plot"] == "N/A"


def test_jsonl_parser(tmp_path):
    path = tmp_path / "multiple.jsonl"
    path.write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
    assert [d["id"] for d in audit.read_json_documents(path, 100000)] == [1,2]


def test_size_safety(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"a":"1234567890"}')
    with pytest.raises(ValueError, match="json_decompressed_exceeds_limit"):
        list(audit.read_json_documents(path, 10))


def test_split_missing(tmp_path):
    mapping, info = audit.split_values(tmp_path / "missing.parquet", {"f1"})
    assert mapping == {} and info["reason"] == "split_file_not_found"


def test_integration_synthetic(tmp_path):
    pytest.importorskip("pyarrow")
    import pandas as pd
    root = tmp_path
    master = root / audit.DEFAULT_MASTER
    master.parent.mkdir(parents=True)
    pd.DataFrame([
        {"film_id": "f1", "imdb_id": "tt1234567", "tmdb_movie_id": 1, "tmdb_movie_id_release": 1, "critic_score": 75, "audience_score": 85},
        {"film_id": "f2", "imdb_id": "tt7654321", "tmdb_movie_id": 2, "tmdb_movie_id_release": 2, "critic_score": 40, "audience_score": 25},
        {"film_id": "f3", "imdb_id": "tt1111111", "tmdb_movie_id": 3, "tmdb_movie_id_release": 3, "critic_score": 60, "audience_score": 55}
    ]).to_parquet(master, index=False)
    split = root / audit.DEFAULT_SPLITS
    pd.DataFrame({"film_id": ["f1", "f2", "f3"], "selected_split": ["train", "validation", "test"]}).to_parquet(split, index=False)
    omdb = root / "data/raw/omdb"
    omdb.mkdir(parents=True)
    (omdb / "tt1234567.json").write_text(json.dumps({"imdbID": "tt1234567", "Plot": "Two people embark on a long journey to find the keys to an ancient city."}))
    (omdb / "tt7654321.json").write_text(json.dumps({"imdbID": "tt7654321", "Plot": "N/A"}))
    tmdb = root / "data/raw/tmdb"
    tmdb.mkdir(parents=True)
    (tmdb / "2.json").write_text(json.dumps({"id": 2, "title": "The Story", "overview": "A new teacher finds a mysterious book and solves a puzzle with her classmates."}))
    res = audit.run(root, expected_films=3)
    assert res["counts"]["master_films"] == 3
    assert res["counts"]["omdb_usable_films"] == 1
    assert res["counts"]["tmdb_usable_films"] == 1
    assert res["counts"]["either_usable_films"] == 2
    assert res["counts"]["films_without_verified_usable_text"] == 1
    assert res["split_info"]["available"]
    assert (root / audit.DEFAULT_OUT / "film_text_coverage.csv").exists()
