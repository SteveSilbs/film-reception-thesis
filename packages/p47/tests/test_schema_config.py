import pandas as pd
import pytest

from dmc_thesis.config import get_project_config, validate_project_config
from dmc_thesis.schema import (
    CANONICAL_SOURCE_COLUMNS,
    EXPECTED_RAW_COLUMNS,
    RAW_TO_CANONICAL,
    to_canonical_schema,
    validate_raw_schema,
)


def _one_row_raw():
    row = {column: None for column in EXPECTED_RAW_COLUMNS}
    row.update({
        "id": "movie_1",
        "title": "Example",
        "audienceScore": "75",
        "tomatoMeter": "60",
        "releaseDateTheaters": "2001-02-03",
        "releaseDateStreaming": "2002-01-01",
        "runtimeMinutes": "101",
    })
    return pd.DataFrame([row])


def test_raw_to_canonical_schema_contract():
    raw = _one_row_raw()
    canonical = to_canonical_schema(raw)
    assert list(canonical.columns) == list(CANONICAL_SOURCE_COLUMNS)
    assert canonical.loc[0, "film_id"] == "movie_1"
    assert canonical.loc[0, "audience_score"] == 75
    assert canonical.loc[0, "critic_score"] == 60
    assert canonical.loc[0, "runtime_minutes"] == 101
    assert canonical.loc[0, "release_date_theaters"] == pd.Timestamp("2001-02-03")


def test_raw_schema_rejects_unexpected_version():
    raw = _one_row_raw().assign(unexpected_field="x")
    with pytest.raises(ValueError):
        validate_raw_schema(raw)


def test_config_schema_owns_canonical_target_columns():
    config = get_project_config()
    schema = config["schema"]
    assert schema["critic_score_column"] == "critic_score"
    assert schema["audience_score_column"] == "audience_score"
    assert "critic_score_column" not in config["target"]
    assert "audience_score_column" not in config["target"]
    assert schema["film_id_column"] in CANONICAL_SOURCE_COLUMNS
    assert schema["critic_score_column"] in CANONICAL_SOURCE_COLUMNS
    assert schema["audience_score_column"] in CANONICAL_SOURCE_COLUMNS


def test_config_validation_rejects_missing_canonical_column_key():
    config = get_project_config()
    del config["schema"]["critic_score_column"]
    with pytest.raises(ValueError):
        validate_project_config(config)


def test_config_requires_pinned_sources_and_parquet_repro_contract():
    config = get_project_config()
    assert len(config["source"]["raw_movies_sha256"]) == 64
    assert len(config["source"]["raw_reviews_sha256"]) == 64
    repro = config["reproducibility"]
    assert repro["source_hash_assertion_required"] is True
    assert repro["canonical_parquet_required"] is True
    assert repro["parquet_engine"] == "pyarrow"
    assert repro["output_hash_manifest"] == "phase0_output_hashes.json"
