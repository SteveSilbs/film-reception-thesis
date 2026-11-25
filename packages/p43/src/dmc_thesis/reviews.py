from __future__ import annotations

from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

# Source-specific schema for the 2023 massive Rotten Tomatoes critic-review file.
RAW_REVIEW_COLUMNS = (
    "id",
    "reviewId",
    "creationDate",
    "criticName",
    "isTopCritic",
    "originalScore",
    "reviewState",
    "publicatioName",
    "reviewText",
    "scoreSentiment",
    "reviewUrl",
)

RELIABILITY_USECOLS = (
    "id",
    "reviewId",
    "creationDate",
    "criticName",
    "isTopCritic",
    "reviewState",
    "publicatioName",
    "scoreSentiment",
)


def validate_review_schema(columns) -> None:
    observed = list(columns)
    missing = sorted(set(RAW_REVIEW_COLUMNS) - set(observed))
    unexpected = sorted(set(observed) - set(RAW_REVIEW_COLUMNS))
    if missing or unexpected:
        raise ValueError(
            "Observed critic-review schema differs from the pinned source schema. "
            f"Missing={missing}; unexpected={unexpected}"
        )


def _normalize_top_critic(value) -> int:
    if pd.isna(value):
        return 0
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    return int(str(value).strip().casefold() == "true")


def aggregate_critic_review_support(
    csv_path: str | Path,
    *,
    chunksize: int = 200_000,
    temp_db_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Build exact distinct-review support counts from the massive critic-review CSV.

    Deduplication is by exact reviewId. If a repeated reviewId disagrees on any field
    used for reliability accounting (film id, date, critic, top-critic status,
    fresh/rotten state, publication, or sentiment), the function fails rather than
    silently choosing a record.

    The function stores only reliability-relevant fields in a temporary SQLite table,
    so the 400+ MB review text does not need to reside in memory.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    # Validate the full header before loading a usecols subset.
    header = pd.read_csv(csv_path, nrows=0)
    validate_review_schema(header.columns)

    owns_temp = temp_db_path is None
    if owns_temp:
        tmp = tempfile.NamedTemporaryFile(prefix="rt_reviews_", suffix=".sqlite", delete=False)
        tmp.close()
        db_path = Path(tmp.name)
    else:
        db_path = Path(temp_db_path)
        if db_path.exists():
            db_path.unlink()

    raw_rows = 0
    implausible_pre1900_review_dates = 0
    con = None
    try:
        con = sqlite3.connect(db_path)
        cur = con.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE reviews (
                review_id TEXT PRIMARY KEY,
                film_id TEXT NOT NULL,
                creation_date TEXT,
                critic_name TEXT,
                is_top_critic INTEGER NOT NULL,
                review_state TEXT,
                publication_name TEXT,
                score_sentiment TEXT,
                conflict INTEGER NOT NULL DEFAULT 0
            );
            """
        )

        upsert_sql = """
        INSERT INTO reviews (
            review_id, film_id, creation_date, critic_name, is_top_critic,
            review_state, publication_name, score_sentiment
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(review_id) DO UPDATE SET
            conflict = CASE WHEN
                COALESCE(reviews.film_id, '') != COALESCE(excluded.film_id, '') OR
                COALESCE(reviews.creation_date, '') != COALESCE(excluded.creation_date, '') OR
                COALESCE(reviews.critic_name, '') != COALESCE(excluded.critic_name, '') OR
                reviews.is_top_critic != excluded.is_top_critic OR
                COALESCE(reviews.review_state, '') != COALESCE(excluded.review_state, '') OR
                COALESCE(reviews.publication_name, '') != COALESCE(excluded.publication_name, '') OR
                COALESCE(reviews.score_sentiment, '') != COALESCE(excluded.score_sentiment, '')
            THEN 1 ELSE reviews.conflict END
        """

        for chunk in pd.read_csv(csv_path, usecols=list(RELIABILITY_USECOLS), chunksize=chunksize, low_memory=False):
            raw_rows += len(chunk)
            chunk = chunk.copy()
            chunk["reviewState"] = chunk["reviewState"].astype("string").str.strip().str.casefold()
            chunk["scoreSentiment"] = chunk["scoreSentiment"].astype("string").str.strip().str.upper()
            parsed_dates = pd.to_datetime(chunk["creationDate"], errors="coerce")
            implausible_pre1900_review_dates += int((parsed_dates < pd.Timestamp("1900-01-01")).sum())
            chunk["creationDate"] = parsed_dates.dt.strftime("%Y-%m-%d")
            rows = [
                (
                    str(r.reviewId),
                    str(r.id),
                    None if pd.isna(r.creationDate) else str(r.creationDate),
                    None if pd.isna(r.criticName) else str(r.criticName),
                    _normalize_top_critic(r.isTopCritic),
                    None if pd.isna(r.reviewState) else str(r.reviewState),
                    None if pd.isna(r.publicatioName) else str(r.publicatioName),
                    None if pd.isna(r.scoreSentiment) else str(r.scoreSentiment),
                )
                for r in chunk.itertuples(index=False)
            ]
            cur.executemany(upsert_sql, rows)
            con.commit()

        distinct_review_ids = cur.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        conflicting_review_ids = cur.execute("SELECT COUNT(*) FROM reviews WHERE conflict = 1").fetchone()[0]
        if conflicting_review_ids:
            examples = cur.execute(
                "SELECT review_id FROM reviews WHERE conflict = 1 LIMIT 10"
            ).fetchall()
            raise ValueError(
                f"Found {conflicting_review_ids} conflicting repeated reviewId values; "
                f"examples={examples}"
            )

        query = """
        SELECT
            film_id,
            COUNT(*) AS archived_critic_review_count,
            SUM(CASE WHEN review_state = 'fresh' THEN 1 ELSE 0 END) AS archived_fresh_critic_review_count,
            SUM(CASE WHEN review_state = 'rotten' THEN 1 ELSE 0 END) AS archived_rotten_critic_review_count,
            SUM(is_top_critic) AS archived_top_critic_review_count,
            COUNT(DISTINCT critic_name) AS archived_distinct_critic_count,
            COUNT(DISTINCT publication_name) AS archived_distinct_publication_count,
            MIN(CASE WHEN creation_date >= '1900-01-01' THEN creation_date END) AS archived_review_first_date,
            MAX(creation_date) AS archived_review_last_date
        FROM reviews
        GROUP BY film_id
        """
        aggregate = pd.read_sql_query(query, con)

        for col in (
            "archived_critic_review_count",
            "archived_fresh_critic_review_count",
            "archived_rotten_critic_review_count",
            "archived_top_critic_review_count",
            "archived_distinct_critic_count",
            "archived_distinct_publication_count",
        ):
            aggregate[col] = aggregate[col].astype("int64")
        for col in ("archived_review_first_date", "archived_review_last_date"):
            aggregate[col] = pd.to_datetime(aggregate[col], errors="coerce")

        audit = {
            "raw_review_rows": int(raw_rows),
            "distinct_review_ids": int(distinct_review_ids),
            "redundant_review_rows": int(raw_rows - distinct_review_ids),
            "conflicting_review_ids": int(conflicting_review_ids),
            "films_with_archived_reviews": int(len(aggregate)),
            "implausible_review_dates_before_1900": int(implausible_pre1900_review_dates),
            "earliest_valid_review_date": str(aggregate["archived_review_first_date"].min().date()),
            "latest_review_date": str(aggregate["archived_review_last_date"].max().date()),
        }
        return aggregate, audit
    finally:
        # Windows will not unlink an open SQLite database. Close the
        # connection on every path, including intentional validation errors,
        # before deleting the temporary file.
        if con is not None:
            con.close()
        if owns_temp and db_path.exists():
            db_path.unlink()


def wilson_interval(successes, totals, z: float = 1.959963984540054):
    """Wilson interval for an observed binomial proportion; returns fractions in [0, 1]."""
    s = np.asarray(successes, dtype=float)
    n = np.asarray(totals, dtype=float)
    low = np.full(np.broadcast(s, n).shape, np.nan, dtype=float)
    high = np.full_like(low, np.nan)
    valid = np.isfinite(s) & np.isfinite(n) & (n > 0) & (s >= 0) & (s <= n)
    if not np.any(valid):
        return low, high
    sv = s[valid]
    nv = n[valid]
    p = sv / nv
    denom = 1 + z**2 / nv
    center = (p + z**2 / (2 * nv)) / denom
    half = z * np.sqrt((p * (1 - p) / nv) + (z**2 / (4 * nv**2))) / denom
    low[valid] = np.maximum(0, center - half)
    high[valid] = np.minimum(1, center + half)
    return low, high


def attach_critic_review_reliability(
    films: pd.DataFrame,
    review_support: pd.DataFrame,
    *,
    film_id_col: str,
    critic_score_col: str,
    support_band_edges: list[int] | tuple[int, ...],
) -> pd.DataFrame:
    """
    Attach archived critic-review support metrics without replacing the stored RT score.

    Archived counts are measurement-support diagnostics, never primary predictors.
    """
    if film_id_col not in films or critic_score_col not in films:
        raise ValueError("Film table is missing configured id/critic-score columns")
    if review_support["film_id"].duplicated().any():
        raise ValueError("Review-support aggregate must have one row per film_id")

    result = films.merge(
        review_support,
        left_on=film_id_col,
        right_on="film_id",
        how="left",
        validate="one_to_one",
    )
    if film_id_col != "film_id":
        result = result.drop(columns=["film_id"])

    n = result["archived_critic_review_count"]
    fresh = result["archived_fresh_critic_review_count"]
    result["critic_review_support_available"] = n.notna()
    result["archived_tomatometer_reconstructed"] = 100 * fresh / n
    result["archived_tomatometer_reconstructed_rounded"] = np.floor(
        result["archived_tomatometer_reconstructed"] + 0.5
    )
    result["archived_tomatometer_error_pp"] = (
        result["archived_tomatometer_reconstructed_rounded"] - result[critic_score_col]
    )
    result["archived_tomatometer_abs_error_pp"] = result["archived_tomatometer_error_pp"].abs()

    low, high = wilson_interval(fresh.to_numpy(), n.to_numpy())
    result["archived_fresh_share_wilson95_low"] = 100 * low
    result["archived_fresh_share_wilson95_high"] = 100 * high
    result["archived_fresh_share_wilson95_width_pp"] = 100 * (high - low)

    edges = sorted(set(int(x) for x in support_band_edges))
    if not edges or edges[0] <= 0:
        raise ValueError("support_band_edges must be positive integers")
    bins = [0, *[x - 1 for x in edges], np.inf]
    # Remove duplicate/non-increasing boundaries created when edge=1 etc.
    bins = sorted(set(bins))
    labels = []
    for left, right in zip(bins[:-1], bins[1:]):
        if np.isinf(right):
            labels.append(f"{int(left)+1}+")
        elif left == 0:
            labels.append(f"1-{int(right)}")
        else:
            labels.append(f"{int(left)+1}-{int(right)}")
    result["archived_critic_review_count_band"] = pd.cut(
        n, bins=bins, labels=labels, include_lowest=True
    ).astype("string")
    result.loc[n.isna(), "archived_critic_review_count_band"] = "not_available"
    return result
