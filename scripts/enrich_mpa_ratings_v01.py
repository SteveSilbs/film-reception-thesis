"""
DMC Film Reception Thesis
MPA / MPAA Rating Enrichment v0.1.2

Purpose
-------
Enrich missing/ambiguous MPA/MPAA rating values in the canonical DMC film master
using exact IMDb-ID lookups against:

1. TMDb (primary automated source)
   - /3/find/{imdb_id}?external_source=imdb_id
   - /3/movie/{tmdb_movie_id}/release_dates
   - U.S. certifications only; theatrical types 2 and 3 preferred.

2. OMDb (secondary/corroborating source)
   - exact IMDb-ID lookup using parameter i={imdb_id}
   - field: Rated

The script:
- NEVER embeds API secrets in source code or logs.
- Reads keys from environment variables:
      TMDB_READ_TOKEN
      TMDB_API_KEY
      OMDB_API_KEY
- Uses exact IMDb IDs; no title fuzzy matching.
- Caches raw API responses for resumability and provenance.
- Preserves the original master columns.
- Separates explicit "Unrated/Not Rated" from unknown/missing.
- Flags source disagreements rather than guessing.
- Writes a NEW versioned parquet; it does not overwrite the source master.
- Writes a resolution ledger, manual-review queue, summary, and hash manifest.

Recommended workflow
--------------------
1. Inspect without network calls:
      python scripts/enrich_mpa_ratings_v01.py --dry-run

2. Small pilot:
      python scripts/enrich_mpa_ratings_v01.py --max-films 100 --strategy dual-source

3. Bulk TMDb-first pass (OMDb used for unresolved/ambiguous only):
      python scripts/enrich_mpa_ratings_v01.py --strategy tmdb-first

4. Stronger dual-source corroboration, respecting your OMDb plan quota:
      python scripts/enrich_mpa_ratings_v01.py --strategy dual-source --max-omdb-requests 900

5. Re-run later. Cached responses are reused automatically.

Important methodological boundary
---------------------------------
A failed lookup is MISSING, not UNRATED.
Only an explicit source value such as "Not Rated", "Unrated", or "NR" is coded
as explicit unrated.

This script is an enrichment/provenance utility, not a causal or inferential model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# =============================================================================
# DEFAULT PATHS
# =============================================================================

DEFAULT_INPUT = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v02_mpa_enriched.parquet"
)

DEFAULT_CACHE_DIR = Path("data/raw/mpa_enrichment_v01")

DEFAULT_REPORT_DIR = Path("reports/mpa_enrichment")


# =============================================================================
# API CONSTANTS
# =============================================================================

TMDB_BASE = "https://api.themoviedb.org/3"
OMDB_BASE = "https://www.omdbapi.com/"

TMDB_THEATRICAL_TYPES = {2, 3}  # 2=Theatrical (limited), 3=Theatrical


# =============================================================================
# ORIGINAL-MASTER COLUMN DISCOVERY
# =============================================================================

IMDB_ID_CANDIDATES = [
    "imdb_id",
    "tconst",
    "imdb_title_id",
]

GROUP_COLUMN_CANDIDATES = [
    "mpa_rating_group",
    "mpaa_rating_group",
]

RAW_RATING_COLUMN_CANDIDATES = [
    "mpa_rating",
    "mpaa_rating",
    "mpa_rating_raw",
    "mpaa_rating_raw",
    "rated",
    "content_rating",
]

TITLE_COLUMN_CANDIDATES = [
    "title",
    "film_title",
    "movie_title",
]

YEAR_COLUMN_CANDIDATES = [
    "release_year",
    "year",
]


# Values in a grouped rating field that should be treated as unresolved/ambiguous
# rather than as verified explicit "unrated".
MISSINGISH_GROUP_VALUES = {
    "",
    "missing",
    "unknown",
    "na",
    "n/a",
    "none",
    "null",
    "unrated_or_missing",
    "unrated or missing",
    "not_available",
    "not available",
}


# Historical U.S. MPA/MPAA theatrical classifications that can be treated as
# substantively usable raw certifications for the 1970+ study period.
RECOGNIZED_MPA_RAW_RATINGS = {
    "G",
    "M",
    "GP",
    "PG",
    "PG-13",
    "R",
    "X",
    "NC-17",
    "UNRATED",
}

# Legacy pipeline values that conflate a substantive film status with missing
# metadata. These MUST NOT be treated as explicit "Unrated."
CONFLATED_OR_NONRATING_RAW_VALUES = {
    "UNRATED_OR_MISSING",
    "UNRATED OR MISSING",
    "MISSING",
    "UNKNOWN",
    "OTHER",
    "N/A",
    "NA",
    "NONE",
    "NULL",
    "NOT AVAILABLE",
    "-",
}


# =============================================================================
# SMALL UTILITIES
# =============================================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in columns:
            return c
    return None


def clean_string(v: Any) -> str | None:
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    if not s:
        return None
    return s


def normalize_imdb_id(v: Any) -> str | None:
    s = clean_string(v)
    if s is None:
        return None
    s = s.lower()
    if re.fullmatch(r"tt\d{5,10}", s):
        return s
    return None


def normalize_rating_raw(v: Any) -> str | None:
    """
    Canonicalize a candidate raw rating while preserving historically distinct
    MPA/MPAA labels.

    Critically, legacy values such as "unrated_or_missing" are NOT interpreted
    as explicit Unrated. They return None and remain enrichment candidates.
    """
    s = clean_string(v)
    if s is None:
        return None

    s = s.upper().strip()
    s = re.sub(r"\s+", " ", s)

    if s in CONFLATED_OR_NONRATING_RAW_VALUES:
        return None

    aliases = {
        "PG13": "PG-13",
        "PG 13": "PG-13",
        "NC17": "NC-17",
        "NC 17": "NC-17",
        "NOT RATED": "UNRATED",
        "NOT-RATED": "UNRATED",
        "NR": "UNRATED",
        "UNRATED": "UNRATED",
    }
    return aliases.get(s, s)


def is_recognized_mpa_raw(v: Any) -> bool:
    r = normalize_rating_raw(v)
    return r in RECOGNIZED_MPA_RAW_RATINGS


def harmonized_rating(raw: Any) -> str:
    """
    Historical analytic family.

    This leaves raw source labels intact elsewhere while making longitudinal
    categories more coherent:
      M / GP / PG -> PG_family
      X / NC-17   -> X_NC17_family
    """
    r = normalize_rating_raw(raw)

    if r is None:
        return "missing"
    if r == "G":
        return "G"
    if r in {"M", "GP", "PG"}:
        return "PG_family"
    if r == "PG-13":
        return "PG-13"
    if r == "R":
        return "R"
    if r in {"X", "NC-17"}:
        return "X_NC17_family"
    if r == "UNRATED":
        return "unrated"
    return "other"


def display_rating_group(raw: Any) -> str:
    """
    Human-facing grouped field suitable for descriptive plotting.
    """
    fam = harmonized_rating(raw)
    return {
        "G": "G",
        "PG_family": "M/GP/PG",
        "PG-13": "PG-13",
        "R": "R",
        "X_NC17_family": "X/NC-17",
        "unrated": "Unrated",
        "other": "Other",
        "missing": "Missing",
    }[fam]


def explicit_unrated(v: Any) -> bool:
    return normalize_rating_raw(v) == "UNRATED"


def existing_group_is_missingish(v: Any) -> bool:
    s = clean_string(v)
    if s is None:
        return True
    return s.casefold() in MISSINGISH_GROUP_VALUES


# =============================================================================
# HTTP / CACHING
# =============================================================================

def make_session() -> requests.Session:
    retry = Retry(
        total=6,
        connect=6,
        read=6,
        status=6,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "DMC-Thesis-MPA-Enrichment/0.1.2",
        }
    )
    return session


def read_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_cache(
    path: Path,
    *,
    source: str,
    request_description: str,
    response_json: Any,
    http_status: int,
) -> dict[str, Any]:
    wrapped = {
        "source": source,
        "retrieved_at_utc": utc_now_iso(),
        "request": request_description,  # no credentials
        "http_status": int(http_status),
        "response": response_json,
    }
    json_dump(path, wrapped)
    return wrapped


def request_json(
    session: requests.Session,
    *,
    url: str,
    params: dict[str, Any] | None,
    headers: dict[str, str] | None,
    cache_path: Path,
    source: str,
    request_description: str,
    refresh_cache: bool,
    sleep_seconds: float,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    if not refresh_cache:
        cached = read_cache(cache_path)
        if cached is not None:
            return cached

    response = session.get(
        url,
        params=params,
        headers=headers,
        timeout=timeout_seconds,
    )

    # Avoid leaking a secret-bearing final URL in exceptions/logs.
    status = response.status_code

    try:
        payload = response.json()
    except Exception:
        payload = {
            "_non_json_response": True,
            "_text_prefix": response.text[:500],
        }

    wrapped = write_cache(
        cache_path,
        source=source,
        request_description=request_description,
        response_json=payload,
        http_status=status,
    )

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    if status >= 400:
        raise RuntimeError(
            f"{source} request failed with HTTP {status}: "
            f"{request_description}"
        )

    return wrapped


# =============================================================================
# TMDb
# =============================================================================

@dataclass
class TMDBResult:
    imdb_id: str
    tmdb_movie_id: int | None
    status: str
    candidate_rating: str | None
    candidate_basis: str | None
    us_certifications: list[str]
    us_theatrical_certifications: list[str]
    release_records: list[dict[str, Any]]
    error: str | None = None


def tmdb_auth(
    read_token: str | None,
    api_key: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """
    Prefer the TMDB API Read Access Token. Fall back to v3 api_key query auth.
    """
    if read_token:
        return (
            {"Authorization": f"Bearer {read_token}"},
            {},
        )
    if api_key:
        return ({}, {"api_key": api_key})
    raise RuntimeError(
        "TMDb credentials missing. Set TMDB_READ_TOKEN or TMDB_API_KEY."
    )


def fetch_tmdb(
    session: requests.Session,
    *,
    imdb_id: str,
    cache_dir: Path,
    read_token: str | None,
    api_key: str | None,
    refresh_cache: bool,
    sleep_seconds: float,
) -> TMDBResult:
    headers, auth_params = tmdb_auth(read_token, api_key)

    find_params = {
        **auth_params,
        "external_source": "imdb_id",
        "language": "en-US",
    }

    find_cache = cache_dir / "tmdb_find" / f"{imdb_id}.json"

    try:
        find_wrapped = request_json(
            session,
            url=f"{TMDB_BASE}/find/{imdb_id}",
            params=find_params,
            headers=headers,
            cache_path=find_cache,
            source="TMDb",
            request_description=(
                f"GET /3/find/{imdb_id}?external_source=imdb_id"
            ),
            refresh_cache=refresh_cache,
            sleep_seconds=sleep_seconds,
        )
    except Exception as exc:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=None,
            status="TMDB_REQUEST_ERROR",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=[],
            us_theatrical_certifications=[],
            release_records=[],
            error=str(exc),
        )

    movie_results = (
        find_wrapped.get("response", {}).get("movie_results", [])
    )

    if len(movie_results) == 0:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=None,
            status="TMDB_IMDB_ID_NOT_FOUND",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=[],
            us_theatrical_certifications=[],
            release_records=[],
        )

    if len(movie_results) != 1:
        # Exact external IDs should ordinarily resolve uniquely.
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=None,
            status="TMDB_MULTIPLE_MOVIE_RESULTS",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=[],
            us_theatrical_certifications=[],
            release_records=[],
            error=f"{len(movie_results)} movie results",
        )

    tmdb_id = int(movie_results[0]["id"])

    release_cache = cache_dir / "tmdb_release_dates" / f"{tmdb_id}.json"

    try:
        rel_wrapped = request_json(
            session,
            url=f"{TMDB_BASE}/movie/{tmdb_id}/release_dates",
            params=auth_params,
            headers=headers,
            cache_path=release_cache,
            source="TMDb",
            request_description=f"GET /3/movie/{tmdb_id}/release_dates",
            refresh_cache=refresh_cache,
            sleep_seconds=sleep_seconds,
        )
    except Exception as exc:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=tmdb_id,
            status="TMDB_RELEASE_DATES_ERROR",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=[],
            us_theatrical_certifications=[],
            release_records=[],
            error=str(exc),
        )

    results = rel_wrapped.get("response", {}).get("results", [])
    us_blocks = [r for r in results if r.get("iso_3166_1") == "US"]

    release_records: list[dict[str, Any]] = []
    for block in us_blocks:
        for rd in block.get("release_dates", []):
            raw = normalize_rating_raw(rd.get("certification"))
            release_records.append(
                {
                    "certification_raw": clean_string(rd.get("certification")),
                    "certification_normalized": raw,
                    "release_type": rd.get("type"),
                    "release_date": rd.get("release_date"),
                    "note": rd.get("note"),
                }
            )

    all_certs = sorted(
        {
            r["certification_normalized"]
            for r in release_records
            if r["certification_normalized"] is not None
        }
    )
    theatrical_certs = sorted(
        {
            r["certification_normalized"]
            for r in release_records
            if r["certification_normalized"] is not None
            and r["release_type"] in TMDB_THEATRICAL_TYPES
        }
    )

    if len(theatrical_certs) == 1:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=tmdb_id,
            status="TMDB_US_THEATRICAL_UNIQUE",
            candidate_rating=theatrical_certs[0],
            candidate_basis="US_THEATRICAL_TYPES_2_3",
            us_certifications=all_certs,
            us_theatrical_certifications=theatrical_certs,
            release_records=release_records,
        )

    if len(theatrical_certs) > 1:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=tmdb_id,
            status="TMDB_US_THEATRICAL_CONFLICT",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=all_certs,
            us_theatrical_certifications=theatrical_certs,
            release_records=release_records,
        )

    # No theatrical certification. A unique certification elsewhere in the
    # U.S. release records is useful but assigned a lower-confidence basis.
    if len(all_certs) == 1:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=tmdb_id,
            status="TMDB_US_NON_THEATRICAL_UNIQUE",
            candidate_rating=all_certs[0],
            candidate_basis="US_ANY_RELEASE_TYPE",
            us_certifications=all_certs,
            us_theatrical_certifications=[],
            release_records=release_records,
        )

    if len(all_certs) > 1:
        return TMDBResult(
            imdb_id=imdb_id,
            tmdb_movie_id=tmdb_id,
            status="TMDB_US_CERTIFICATION_CONFLICT",
            candidate_rating=None,
            candidate_basis=None,
            us_certifications=all_certs,
            us_theatrical_certifications=[],
            release_records=release_records,
        )

    return TMDBResult(
        imdb_id=imdb_id,
        tmdb_movie_id=tmdb_id,
        status="TMDB_NO_US_CERTIFICATION",
        candidate_rating=None,
        candidate_basis=None,
        us_certifications=[],
        us_theatrical_certifications=[],
        release_records=release_records,
    )


# =============================================================================
# OMDb
# =============================================================================

@dataclass
class OMDBResult:
    imdb_id: str
    status: str
    candidate_rating: str | None
    returned_imdb_id: str | None
    returned_title: str | None
    returned_year: str | None
    error: str | None = None


def fetch_omdb(
    session: requests.Session,
    *,
    imdb_id: str,
    cache_dir: Path,
    api_key: str,
    refresh_cache: bool,
    sleep_seconds: float,
) -> OMDBResult:
    cache_path = cache_dir / "omdb" / f"{imdb_id}.json"

    try:
        wrapped = request_json(
            session,
            url=OMDB_BASE,
            params={
                "apikey": api_key,
                "i": imdb_id,
                "type": "movie",
                "plot": "short",
                "r": "json",
            },
            headers=None,
            cache_path=cache_path,
            source="OMDb",
            request_description=f"GET /?i={imdb_id}&type=movie",
            refresh_cache=refresh_cache,
            sleep_seconds=sleep_seconds,
        )
    except Exception as exc:
        return OMDBResult(
            imdb_id=imdb_id,
            status="OMDB_REQUEST_ERROR",
            candidate_rating=None,
            returned_imdb_id=None,
            returned_title=None,
            returned_year=None,
            error=str(exc),
        )

    payload = wrapped.get("response", {})

    if str(payload.get("Response", "")).casefold() == "false":
        return OMDBResult(
            imdb_id=imdb_id,
            status="OMDB_NOT_FOUND_OR_ERROR",
            candidate_rating=None,
            returned_imdb_id=clean_string(payload.get("imdbID")),
            returned_title=clean_string(payload.get("Title")),
            returned_year=clean_string(payload.get("Year")),
            error=clean_string(payload.get("Error")),
        )

    returned_id = normalize_imdb_id(payload.get("imdbID"))
    if returned_id != imdb_id:
        return OMDBResult(
            imdb_id=imdb_id,
            status="OMDB_ID_MISMATCH",
            candidate_rating=None,
            returned_imdb_id=returned_id,
            returned_title=clean_string(payload.get("Title")),
            returned_year=clean_string(payload.get("Year")),
            error=f"Expected {imdb_id}, received {returned_id}",
        )

    rating = normalize_rating_raw(payload.get("Rated"))

    if rating is None:
        status = "OMDB_NO_RATING"
    else:
        status = "OMDB_RATING_FOUND"

    return OMDBResult(
        imdb_id=imdb_id,
        status=status,
        candidate_rating=rating,
        returned_imdb_id=returned_id,
        returned_title=clean_string(payload.get("Title")),
        returned_year=clean_string(payload.get("Year")),
    )


# =============================================================================
# RESOLUTION RULES
# =============================================================================

@dataclass
class Resolution:
    resolved_raw_rating: str | None
    resolved_harmonized_rating: str
    resolved_display_group: str
    resolution_method: str
    confidence: str
    needs_manual_review: bool
    conflict_reason: str | None


def resolve_sources(
    tmdb: TMDBResult | None,
    omdb: OMDBResult | None,
) -> Resolution:
    t = tmdb.candidate_rating if tmdb is not None else None
    o = omdb.candidate_rating if omdb is not None else None

    # Both sources provide exact-normalized values.
    if t is not None and o is not None:
        if t == o:
            method = (
                "TMDB_OMDB_AGREEMENT_THEATRICAL"
                if tmdb and tmdb.status == "TMDB_US_THEATRICAL_UNIQUE"
                else "TMDB_OMDB_AGREEMENT"
            )
            return Resolution(
                resolved_raw_rating=t,
                resolved_harmonized_rating=harmonized_rating(t),
                resolved_display_group=display_rating_group(t),
                resolution_method=method,
                confidence="high",
                needs_manual_review=False,
                conflict_reason=None,
            )

        return Resolution(
            resolved_raw_rating=None,
            resolved_harmonized_rating="missing",
            resolved_display_group="Missing",
            resolution_method="SOURCE_CONFLICT",
            confidence="unresolved",
            needs_manual_review=True,
            conflict_reason=f"TMDb={t}; OMDb={o}",
        )

    # TMDb unique result only.
    if t is not None:
        if tmdb and tmdb.status == "TMDB_US_THEATRICAL_UNIQUE":
            confidence = "medium_high"
            review = False
        else:
            confidence = "medium"
            review = False

        return Resolution(
            resolved_raw_rating=t,
            resolved_harmonized_rating=harmonized_rating(t),
            resolved_display_group=display_rating_group(t),
            resolution_method=tmdb.status if tmdb else "TMDB_ONLY",
            confidence=confidence,
            needs_manual_review=review,
            conflict_reason=None,
        )

    # OMDb result only.
    if o is not None:
        # If TMDb explicitly had conflicting certifications, keep the case in
        # manual review rather than allowing OMDb to arbitrarily break the tie.
        if tmdb and "CONFLICT" in tmdb.status:
            return Resolution(
                resolved_raw_rating=None,
                resolved_harmonized_rating="missing",
                resolved_display_group="Missing",
                resolution_method="TMDB_CONFLICT_OMDB_AVAILABLE",
                confidence="unresolved",
                needs_manual_review=True,
                conflict_reason=(
                    f"TMDb candidates={tmdb.us_certifications}; OMDb={o}"
                ),
            )

        return Resolution(
            resolved_raw_rating=o,
            resolved_harmonized_rating=harmonized_rating(o),
            resolved_display_group=display_rating_group(o),
            resolution_method="OMDB_ONLY",
            confidence="medium",
            needs_manual_review=False,
            conflict_reason=None,
        )

    # No usable rating from either queried source.
    reasons = []
    if tmdb is not None:
        reasons.append(tmdb.status)
    if omdb is not None:
        reasons.append(omdb.status)

    return Resolution(
        resolved_raw_rating=None,
        resolved_harmonized_rating="missing",
        resolved_display_group="Missing",
        resolution_method="NO_USABLE_RATING_FOUND",
        confidence="unresolved",
        needs_manual_review=True,
        conflict_reason=" | ".join(reasons) if reasons else "No source queried",
    )


# =============================================================================
# MASTER-DATA STATUS
# =============================================================================

def determine_original_status(
    row: pd.Series,
    *,
    group_col: str | None,
    raw_col: str | None,
) -> tuple[str, str | None]:
    """
    Returns:
        status, usable_raw_rating_if_known

    Rules:
    - A recognized historical MPA/MPAA raw certification is usable.
    - "unrated_or_missing" and other conflated/non-rating strings are unresolved.
    - An unrecognized raw string does not block enrichment.
    - A usable nonmissing legacy group may still be retained if no recognized
      raw certification exists.
    """
    raw_original = row.get(raw_col) if raw_col else None
    raw = normalize_rating_raw(raw_original) if raw_col else None
    group = row.get(group_col) if group_col else None

    if raw in RECOGNIZED_MPA_RAW_RATINGS:
        return "ORIGINAL_RAW_USABLE", raw

    # If the source has a nonempty raw value but it is NOT a recognized MPA/MPAA
    # theatrical classification (for example TVY7 or TVMA), force enrichment.
    # A generic grouped value such as "other" must not rescue it.
    if clean_string(raw_original) is not None:
        return "NEEDS_ENRICHMENT", None

    # No raw value exists. A clearly missing/conflated grouped value is also an
    # enrichment candidate.
    if group_col is None:
        return "NEEDS_ENRICHMENT", None

    if existing_group_is_missingish(group):
        return "NEEDS_ENRICHMENT", None

    # Only when the raw field is genuinely absent and the legacy grouped field
    # itself is substantively usable do we preserve the group without inventing
    # a historical raw certification.
    return "ORIGINAL_GROUP_USABLE", None


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Enrich missing MPA/MPAA ratings using TMDb and OMDb."
    )
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)

    p.add_argument(
        "--strategy",
        choices=["tmdb-first", "dual-source"],
        default="tmdb-first",
        help=(
            "tmdb-first: query OMDb only if TMDb is missing/ambiguous. "
            "dual-source: query OMDb for every processed enrichment candidate; "
            "when --max-omdb-requests is reached, stop cleanly rather than "
            "silently accepting additional TMDb-only records."
        ),
    )
    p.add_argument(
        "--max-films",
        type=int,
        default=None,
        help="Pilot/resume limit: process at most N enrichment candidates this run.",
    )
    p.add_argument(
        "--max-omdb-requests",
        type=int,
        default=None,
        help=(
            "Maximum NEW OMDb network requests in this run. Cached OMDb responses "
            "do not count. Useful for quota management."
        ),
    )
    p.add_argument("--sleep-tmdb", type=float, default=0.15)
    p.add_argument("--sleep-omdb", type=float, default=0.25)
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect candidate counts and schema; make no network calls.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input parquet not found: {args.input}")

    if args.output.exists() and not args.overwrite and not args.dry_run:
        raise FileExistsError(
            f"Output already exists: {args.output}\n"
            "Use --overwrite only if you intentionally want to regenerate it."
        )

    # Secrets remain only in process environment.
    tmdb_read_token = clean_string(os.environ.get("TMDB_READ_TOKEN"))
    tmdb_api_key = clean_string(os.environ.get("TMDB_API_KEY"))
    omdb_api_key = clean_string(os.environ.get("OMDB_API_KEY"))

    df = pd.read_parquet(args.input)
    columns = list(df.columns)

    imdb_col = first_existing(columns, IMDB_ID_CANDIDATES)
    group_col = first_existing(columns, GROUP_COLUMN_CANDIDATES)
    raw_col = first_existing(columns, RAW_RATING_COLUMN_CANDIDATES)
    title_col = first_existing(columns, TITLE_COLUMN_CANDIDATES)
    year_col = first_existing(columns, YEAR_COLUMN_CANDIDATES)

    if imdb_col is None:
        raise KeyError(
            "Could not identify IMDb ID column. Tried: "
            + ", ".join(IMDB_ID_CANDIDATES)
        )

    # Validate IDs before network calls.
    df["_enrich_imdb_id"] = df[imdb_col].map(normalize_imdb_id)

    invalid_ids = int(df["_enrich_imdb_id"].isna().sum())
    if invalid_ids:
        print(
            f"WARNING: {invalid_ids:,} rows do not contain a valid IMDb title ID "
            f"in column {imdb_col!r}; those rows cannot be API-enriched."
        )

    statuses = df.apply(
        determine_original_status,
        axis=1,
        group_col=group_col,
        raw_col=raw_col,
    )
    df["_original_rating_status"] = [x[0] for x in statuses]
    df["_original_raw_usable"] = [x[1] for x in statuses]

    candidate_mask = (
        df["_original_rating_status"].eq("NEEDS_ENRICHMENT")
        & df["_enrich_imdb_id"].notna()
    )

    # One API lookup per unique movie, not per duplicated dataframe row.
    candidate_ids = (
        df.loc[candidate_mask, "_enrich_imdb_id"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    status_counts = (
        df["_original_rating_status"]
        .value_counts(dropna=False)
        .to_dict()
    )

    print("DMC MPA / MPAA ENRICHMENT v0.1.2")
    print("--------------------------------")
    print(f"Input: {args.input}")
    print(f"Rows: {len(df):,}")
    print(f"IMDb ID column: {imdb_col}")
    print(f"Legacy grouped rating column: {group_col or 'NONE'}")
    print(f"Legacy raw rating column: {raw_col or 'NONE'}")
    print(f"Unique enrichment candidates: {len(candidate_ids):,}")
    print(f"Strategy: {args.strategy}")
    print("")
    print("ORIGINAL RATING STATUS")
    for status, n in status_counts.items():
        print(f"  {status}: {int(n):,}")

    if raw_col is not None:
        print("")
        print(f"TOP VALUES IN RAW COLUMN {raw_col!r}")
        for value, n in df[raw_col].astype("string").fillna("<MISSING>").value_counts().head(15).items():
            print(f"  {value}: {int(n):,}")

    if group_col is not None:
        print("")
        print(f"TOP VALUES IN GROUP COLUMN {group_col!r}")
        for value, n in df[group_col].astype("string").fillna("<MISSING>").value_counts().head(15).items():
            print(f"  {value}: {int(n):,}")

    print("")
    print(
        "Important: legacy 'unrated_or_missing' values and unrecognized raw "
        "non-rating labels are treated as unresolved, not as explicit Unrated."
    )

    if args.dry_run:
        print("")
        print("DRY RUN — no API calls made and no parquet written.")
        print(
            "Set TMDB_READ_TOKEN (preferred) or TMDB_API_KEY, plus OMDB_API_KEY, "
            "then run a pilot."
        )
        return

    if not tmdb_read_token and not tmdb_api_key:
        raise RuntimeError(
            "No TMDb credentials found. Set TMDB_READ_TOKEN or TMDB_API_KEY."
        )
    if args.strategy == "dual-source" and not omdb_api_key:
        raise RuntimeError(
            "dual-source strategy requires OMDB_API_KEY."
        )

    if args.max_films is not None:
        candidate_ids = candidate_ids[: args.max_films]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    session = make_session()
    ledger_rows: list[dict[str, Any]] = []

    new_omdb_requests = 0

    total = len(candidate_ids)

    for idx, imdb_id in enumerate(candidate_ids, start=1):
        # In dual-source mode, every processed candidate must actually receive an
        # OMDb attempt. If the NEW-request budget has been exhausted and this IMDb
        # ID has no cached OMDb response, stop the batch here. This prevents a
        # quota-limited run from silently degrading into TMDb-only acceptance.
        if args.strategy == "dual-source":
            omdb_cache_preflight = args.cache_dir / "omdb" / f"{imdb_id}.json"
            omdb_is_cached_preflight = (
                omdb_cache_preflight.exists() and not args.refresh_cache
            )
            if (
                not omdb_is_cached_preflight
                and args.max_omdb_requests is not None
                and new_omdb_requests >= args.max_omdb_requests
            ):
                print("")
                print(
                    "OMDb new-request budget reached. Stopping cleanly before "
                    f"processing {imdb_id}; no uncorroborated TMDb-only record "
                    "will be written for the remaining candidates."
                )
                break

        if idx == 1 or idx % 50 == 0 or idx == total:
            print(f"[{idx:,}/{total:,}] {imdb_id}")

        tmdb = fetch_tmdb(
            session,
            imdb_id=imdb_id,
            cache_dir=args.cache_dir,
            read_token=tmdb_read_token,
            api_key=tmdb_api_key,
            refresh_cache=args.refresh_cache,
            sleep_seconds=args.sleep_tmdb,
        )

        query_omdb = False

        if args.strategy == "dual-source":
            query_omdb = True
        elif args.strategy == "tmdb-first":
            query_omdb = (
                tmdb.candidate_rating is None
                or "CONFLICT" in tmdb.status
            )

        omdb: OMDBResult | None = None

        if query_omdb:
            if omdb_api_key is None:
                # TMDb-first can still run without OMDb, but unresolved cases remain.
                omdb = None
            else:
                omdb_cache = args.cache_dir / "omdb" / f"{imdb_id}.json"
                is_cached = omdb_cache.exists() and not args.refresh_cache

                if (
                    not is_cached
                    and args.max_omdb_requests is not None
                    and new_omdb_requests >= args.max_omdb_requests
                ):
                    if args.strategy == "dual-source":
                        raise RuntimeError(
                            "Internal quota guard reached in dual-source mode; "
                            "preflight stop should have occurred first."
                        )
                    omdb = None
                else:
                    omdb = fetch_omdb(
                        session,
                        imdb_id=imdb_id,
                        cache_dir=args.cache_dir,
                        api_key=omdb_api_key,
                        refresh_cache=args.refresh_cache,
                        sleep_seconds=args.sleep_omdb,
                    )
                    if not is_cached:
                        new_omdb_requests += 1

        if (
            args.strategy == "dual-source"
            and (
                omdb is None
                or omdb.status in {
                    "OMDB_REQUEST_ERROR",
                    "OMDB_ID_MISMATCH",
                    "OMDB_NOT_FOUND_OR_ERROR",
                }
            )
        ):
            resolution = Resolution(
                resolved_raw_rating=None,
                resolved_harmonized_rating="missing",
                resolved_display_group="Missing",
                resolution_method="DUAL_SOURCE_OMDB_FAILURE_OR_ID_ERROR",
                confidence="unresolved",
                needs_manual_review=True,
                conflict_reason=(
                    f"TMDb={tmdb.candidate_rating}; "
                    f"OMDb status={omdb.status if omdb else 'NOT_QUERIED'}"
                ),
            )
        else:
            resolution = resolve_sources(tmdb, omdb)

        # Add master title/year context strictly for human review.
        same_movie = df[df["_enrich_imdb_id"].eq(imdb_id)]
        title = (
            clean_string(same_movie.iloc[0][title_col])
            if title_col is not None and len(same_movie)
            else None
        )
        year = (
            clean_string(same_movie.iloc[0][year_col])
            if year_col is not None and len(same_movie)
            else None
        )

        ledger_rows.append(
            {
                "imdb_id": imdb_id,
                "master_title": title,
                "master_release_year": year,

                "tmdb_movie_id": tmdb.tmdb_movie_id,
                "tmdb_status": tmdb.status,
                "tmdb_candidate_rating": tmdb.candidate_rating,
                "tmdb_candidate_basis": tmdb.candidate_basis,
                "tmdb_us_certifications_json": json.dumps(
                    tmdb.us_certifications, ensure_ascii=False
                ),
                "tmdb_us_theatrical_certifications_json": json.dumps(
                    tmdb.us_theatrical_certifications, ensure_ascii=False
                ),
                "tmdb_release_records_json": json.dumps(
                    tmdb.release_records,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "tmdb_error": tmdb.error,

                "omdb_status": omdb.status if omdb else "NOT_QUERIED",
                "omdb_candidate_rating": (
                    omdb.candidate_rating if omdb else None
                ),
                "omdb_returned_imdb_id": (
                    omdb.returned_imdb_id if omdb else None
                ),
                "omdb_returned_title": (
                    omdb.returned_title if omdb else None
                ),
                "omdb_returned_year": (
                    omdb.returned_year if omdb else None
                ),
                "omdb_error": omdb.error if omdb else None,

                **asdict(resolution),
                "retrieval_run_utc": utc_now_iso(),
            }
        )

    ledger = pd.DataFrame(ledger_rows)

    # Save ledger immediately, before constructing the new master.
    ledger_path = args.report_dir / "mpa_enrichment_v01_resolution_ledger.csv"
    ledger.to_csv(ledger_path, index=False)

    # -------------------------------------------------------------------------
    # Apply the ledger to a COPY of the source master.
    # -------------------------------------------------------------------------

    enriched = df.copy()

    # Preserve original fields explicitly.
    if group_col is not None:
        enriched["mpa_rating_group_original"] = enriched[group_col]
    else:
        enriched["mpa_rating_group_original"] = pd.NA

    if raw_col is not None:
        enriched["mpa_rating_raw_original"] = enriched[raw_col]
    else:
        enriched["mpa_rating_raw_original"] = pd.NA

    if len(ledger):
        ledger_indexed = ledger.set_index("imdb_id")
        for new_col in [
            "resolved_raw_rating",
            "resolved_harmonized_rating",
            "resolved_display_group",
            "resolution_method",
            "confidence",
            "needs_manual_review",
            "conflict_reason",
            "tmdb_movie_id",
            "tmdb_status",
            "tmdb_candidate_rating",
            "omdb_status",
            "omdb_candidate_rating",
        ]:
            enriched[f"mpa_enrichment_{new_col}"] = (
                enriched["_enrich_imdb_id"]
                .map(ledger_indexed[new_col])
            )
    else:
        for new_col in [
            "resolved_raw_rating",
            "resolved_harmonized_rating",
            "resolved_display_group",
            "resolution_method",
            "confidence",
            "needs_manual_review",
            "conflict_reason",
            "tmdb_movie_id",
            "tmdb_status",
            "tmdb_candidate_rating",
            "omdb_status",
            "omdb_candidate_rating",
        ]:
            enriched[f"mpa_enrichment_{new_col}"] = pd.NA

    # Construct final fields.
    final_raw = []
    final_harmonized = []
    final_display = []
    final_source = []
    final_confidence = []
    final_review = []

    for _, row in enriched.iterrows():
        original_status = row["_original_rating_status"]
        original_raw = row["_original_raw_usable"]

        if original_status == "ORIGINAL_RAW_USABLE":
            final_raw.append(original_raw)
            final_harmonized.append(harmonized_rating(original_raw))
            final_display.append(display_rating_group(original_raw))
            final_source.append("ORIGINAL_MASTER_RAW")
            final_confidence.append("existing")
            final_review.append(False)
            continue

        if original_status == "ORIGINAL_GROUP_USABLE":
            # We know the legacy group is usable, but do not invent a historical
            # raw certification from a grouped field.
            group_value = clean_string(
                row.get("mpa_rating_group_original")
            )
            final_raw.append(None)
            final_harmonized.append(None)
            final_display.append(group_value)
            final_source.append("ORIGINAL_MASTER_GROUP")
            final_confidence.append("existing_group_only")
            final_review.append(False)
            continue

        candidate = normalize_rating_raw(
            row.get("mpa_enrichment_resolved_raw_rating")
        )

        if candidate is not None:
            final_raw.append(candidate)
            final_harmonized.append(harmonized_rating(candidate))
            final_display.append(display_rating_group(candidate))
            final_source.append(
                row.get("mpa_enrichment_resolution_method")
            )
            final_confidence.append(
                row.get("mpa_enrichment_confidence")
            )
            final_review.append(
                bool(row.get("mpa_enrichment_needs_manual_review"))
                if pd.notna(row.get("mpa_enrichment_needs_manual_review"))
                else False
            )
        else:
            final_raw.append(None)
            final_harmonized.append("missing")
            final_display.append("Missing")
            final_source.append(
                row.get("mpa_enrichment_resolution_method")
                if pd.notna(row.get("mpa_enrichment_resolution_method"))
                else "NOT_PROCESSED_OR_UNRESOLVED"
            )
            final_confidence.append(
                row.get("mpa_enrichment_confidence")
                if pd.notna(row.get("mpa_enrichment_confidence"))
                else "unresolved"
            )
            final_review.append(True)

    enriched["mpa_rating_raw_enriched"] = final_raw
    enriched["mpa_rating_harmonized"] = final_harmonized
    enriched["mpa_rating_group_enriched"] = final_display
    enriched["mpa_rating_final_source"] = final_source
    enriched["mpa_rating_confidence"] = final_confidence
    enriched["mpa_rating_needs_manual_review"] = final_review
    enriched["mpa_enrichment_version"] = "v0.1.2"
    enriched["mpa_enrichment_generated_at_utc"] = utc_now_iso()

    # Remove private helper columns only.
    enriched = enriched.drop(
        columns=[
            "_enrich_imdb_id",
            "_original_rating_status",
            "_original_raw_usable",
        ]
    )

    # -------------------------------------------------------------------------
    # Review queue and summary
    # -------------------------------------------------------------------------

    if len(ledger):
        review = ledger[
            ledger["needs_manual_review"].astype(bool)
        ].copy()
    else:
        review = ledger.copy()

    review_path = args.report_dir / "mpa_enrichment_v01_manual_review_queue.csv"
    review.to_csv(review_path, index=False)

    method_counts = (
        ledger["resolution_method"].value_counts(dropna=False).to_dict()
        if len(ledger)
        else {}
    )
    rating_counts = (
        ledger["resolved_display_group"].value_counts(dropna=False).to_dict()
        if len(ledger)
        else {}
    )

    candidate_row_count = int(candidate_mask.sum())
    processed_ids = set(ledger["imdb_id"]) if len(ledger) else set()
    processed_row_count = int(
        df["_enrich_imdb_id"].isin(processed_ids).sum()
    )

    summary = {
        "version": "mpa_enrichment_v0.1.2",
        "generated_at_utc": utc_now_iso(),
        "input_path": str(args.input),
        "output_path": str(args.output),
        "input_sha256": sha256_file(args.input),
        "strategy": args.strategy,
        "master_rows": int(len(df)),
        "imdb_id_column": imdb_col,
        "legacy_group_column": group_col,
        "legacy_raw_column": raw_col,
        "invalid_imdb_id_rows": invalid_ids,
        "candidate_rows_before_unique_id_collapse": candidate_row_count,
        "unique_candidate_imdb_ids_total": int(
            df.loc[candidate_mask, "_enrich_imdb_id"].nunique()
        ),
        "unique_candidate_imdb_ids_requested_for_batch": int(total),
        "unique_candidate_imdb_ids_processed_this_run": int(len(ledger)),
        "master_rows_processed_this_run": processed_row_count,
        "new_omdb_network_requests_this_run": int(new_omdb_requests),
        "resolved_unique_films_this_run": int(
            ledger["resolved_raw_rating"].notna().sum()
        ) if len(ledger) else 0,
        "manual_review_unique_films_this_run": int(len(review)),
        "resolution_method_counts": {
            str(k): int(v) for k, v in method_counts.items()
        },
        "resolved_display_group_counts": {
            str(k): int(v) for k, v in rating_counts.items()
        },
        "methodological_rules": {
            "exact_imdb_id_only": True,
            "title_fuzzy_matching": False,
            "tmdb_us_only": True,
            "tmdb_theatrical_types_preferred": [2, 3],
            "failed_lookup_is_unrated": False,
            "explicit_unrated_separate_from_missing": True,
            "source_conflicts_auto_resolved": False,
            "source_master_overwritten": False,
        },
    }

    summary_path = args.report_dir / "mpa_enrichment_v01_summary.json"
    json_dump(summary_path, summary)

    # -------------------------------------------------------------------------
    # Write new parquet
    # -------------------------------------------------------------------------

    enriched.to_parquet(args.output, index=False)

    # Output hashes written only after all major artifacts exist.
    hashes = {
        "version": "mpa_enrichment_v0.1.2",
        "files": {
            str(args.input): {
                "sha256": sha256_file(args.input),
                "bytes": args.input.stat().st_size,
                "role": "immutable_input",
            },
            str(args.output): {
                "sha256": sha256_file(args.output),
                "bytes": args.output.stat().st_size,
                "role": "enriched_output",
            },
            str(ledger_path): {
                "sha256": sha256_file(ledger_path),
                "bytes": ledger_path.stat().st_size,
                "role": "resolution_ledger",
            },
            str(review_path): {
                "sha256": sha256_file(review_path),
                "bytes": review_path.stat().st_size,
                "role": "manual_review_queue",
            },
            str(summary_path): {
                "sha256": sha256_file(summary_path),
                "bytes": summary_path.stat().st_size,
                "role": "summary",
            },
        },
    }

    hash_path = args.report_dir / "mpa_enrichment_v01_hashes.json"
    json_dump(hash_path, hashes)

    print("")
    print("PASS — MPA/MPAA enrichment run complete.")
    print(f"Processed unique IMDb IDs: {len(ledger):,}")
    print(
        "Resolved unique films: "
        f"{summary['resolved_unique_films_this_run']:,}"
    )
    print(
        "Manual-review unique films: "
        f"{summary['manual_review_unique_films_this_run']:,}"
    )
    print(f"New OMDb requests this run: {new_omdb_requests:,}")
    print("")
    print(f"Enriched parquet: {args.output}")
    print(f"Resolution ledger: {ledger_path}")
    print(f"Manual review queue: {review_path}")
    print(f"Summary: {summary_path}")
    print(f"Hashes: {hash_path}")
    print("")
    print(
        "Do not replace the canonical v01 master yet. Continue the strict "
        "dual-source enrichment in quota-safe batches, then validate all conflicts "
        "and a stratified sample against the official MPA database."
    )


if __name__ == "__main__":
    main()
