import json
from pathlib import Path

import pandas as pd
import pytest

from dmc_thesis.reproducibility import (
    SourceHashMismatch,
    assert_sha256,
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
)


def test_source_hash_assertion_passes_and_fails(tmp_path):
    path = tmp_path / "source.bin"
    path.write_bytes(b"abc")
    observed = sha256_file(path)
    assert assert_sha256(path, observed) == observed
    with pytest.raises(SourceHashMismatch):
        assert_sha256(path, "0" * 64)


def test_deterministic_gzip_csv_is_byte_identical(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    p1 = tmp_path / "a.csv.gz"
    p2 = tmp_path / "b.csv.gz"
    write_gzip_csv_deterministic(df, p1)
    write_gzip_csv_deterministic(df, p2)
    assert p1.read_bytes() == p2.read_bytes()


def test_deterministic_json_ignores_dict_insertion_order(tmp_path):
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    write_json_deterministic({"b": 2, "a": 1}, p1)
    write_json_deterministic({"a": 1, "b": 2}, p2)
    assert p1.read_bytes() == p2.read_bytes()


def test_output_hash_manifest_excludes_itself(tmp_path):
    data = tmp_path / "data.csv"
    write_csv_deterministic(pd.DataFrame({"x": [1]}), data)
    manifest = tmp_path / "hashes.json"
    write_output_hash_manifest([data, manifest], manifest, relative_to=tmp_path)
    payload = json.loads(manifest.read_text())
    assert payload["self_hash_included"] is False
    assert [x["path"] for x in payload["files"]] == ["data.csv"]


def test_deterministic_parquet_round_trip_when_pyarrow_available(tmp_path):
    pytest.importorskip("pyarrow")
    from dmc_thesis.reproducibility import write_parquet_deterministic

    df = pd.DataFrame({
        "film_id": ["a", "b"],
        "score": [1.5, 2.5],
        "released": pd.to_datetime(["2000-01-01", "2001-01-01"]),
    })
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    write_parquet_deterministic(df, p1)
    write_parquet_deterministic(df, p2)
    assert p1.read_bytes() == p2.read_bytes()
    actual = pd.read_parquet(p1)
    pd.testing.assert_frame_equal(actual, df)


def test_output_hash_verification_detects_mutation(tmp_path):
    from dmc_thesis.reproducibility import verify_output_hash_manifest
    data = tmp_path / "data.csv"
    write_csv_deterministic(pd.DataFrame({"x": [1]}), data)
    manifest = tmp_path / "hashes.json"
    write_output_hash_manifest([data], manifest, relative_to=tmp_path)
    verify_output_hash_manifest(manifest, relative_to=tmp_path)
    data.write_text("mutated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Output integrity mismatch"):
        verify_output_hash_manifest(manifest, relative_to=tmp_path)
