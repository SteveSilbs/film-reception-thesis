from __future__ import annotations

import pandas as pd

# The only module that knows the source-specific Rotten Tomatoes CSV field names.
RAW_TO_CANONICAL = {
    "id": "film_id",
    "title": "title",
    "audienceScore": "audience_score",
    "tomatoMeter": "critic_score",
    "rating": "mpa_rating_raw",
    "ratingContents": "rating_contents_raw",
    "releaseDateTheaters": "release_date_theaters",
    "releaseDateStreaming": "release_date_streaming",
    "runtimeMinutes": "runtime_minutes",
    "genre": "genres_raw",
    "originalLanguage": "original_language_raw",
    "director": "director_raw",
    "writer": "writer_raw",
    "boxOffice": "box_office_raw",
    "distributor": "distributor_raw",
    "soundMix": "sound_mix_raw",
}

EXPECTED_RAW_COLUMNS = tuple(RAW_TO_CANONICAL)
CANONICAL_SOURCE_COLUMNS = tuple(RAW_TO_CANONICAL.values())

NUMERIC_CANONICAL_COLUMNS = ("audience_score", "critic_score", "runtime_minutes")
DATE_CANONICAL_COLUMNS = ("release_date_theaters", "release_date_streaming")


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Require the exact known raw RT movie schema for this pinned Phase 0 source."""
    observed = list(df.columns)
    missing = sorted(set(EXPECTED_RAW_COLUMNS) - set(observed))
    unexpected = sorted(set(observed) - set(EXPECTED_RAW_COLUMNS))
    if missing or unexpected:
        raise ValueError(
            "Observed raw schema differs from the expected Rotten Tomatoes schema. "
            f"Missing={missing}; unexpected={unexpected}"
        )


def to_canonical_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the source-specific RT schema to the project canonical analytical schema.

    Numeric/date parsing happens here so downstream notebooks/modules never need to know
    the Kaggle/RT source field names.
    """
    validate_raw_schema(raw)
    df = raw.rename(columns=RAW_TO_CANONICAL).copy()

    for column in NUMERIC_CANONICAL_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in DATE_CANONICAL_COLUMNS:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    return df


def canonical_source_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Return source-derived fields in stable canonical order."""
    missing = sorted(set(CANONICAL_SOURCE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing canonical source columns: {missing}")
    return df.loc[:, CANONICAL_SOURCE_COLUMNS].copy()
