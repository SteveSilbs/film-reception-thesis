from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import summarize_tmdb_us_release_payload
from dmc_thesis.reproducibility import sha256_file, write_csv_deterministic, write_json_deterministic

API_ROOT = "https://api.themoviedb.org/3"


def _read_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    cache: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            cache[str(record["imdb_id"])] = record
    return cache


def _write_cache(path: Path, cache: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for imdb_id in sorted(cache):
            f.write(json.dumps(cache[imdb_id], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def _get_json(session: requests.Session, url: str, *, params: dict | None = None, max_retries: int = 6) -> dict:
    for attempt in range(max_retries):
        response = session.get(url, params=params, timeout=45)
        if response.status_code == 429:
            wait = float(response.headers.get("Retry-After", "2"))
            time.sleep(max(wait, 1.0))
            continue
        if response.status_code >= 500:
            time.sleep(min(2 ** attempt, 20))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"TMDB request failed after {max_retries} attempts: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch resumable TMDB U.S.-theatrical evidence for Phase 0B v0.7.")
    parser.add_argument("--limit", type=int, default=None, help="Fetch at most N new IMDb IDs; useful for a test run.")
    parser.add_argument("--sleep", type=float, default=0.05, help="Pause between API calls in seconds.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached rows and refetch selected IMDb IDs.")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    token = os.environ.get("TMDB_API_READ_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "TMDB_API_READ_TOKEN is not set. Put it in the repository .env file as "
            "TMDB_API_READ_TOKEN=YOUR_READ_ACCESS_TOKEN. The .env file is Git-ignored."
        )

    feature_path = ROOT / "data" / "interim" / "phase0b_working_feature_scope_v07.csv.gz"
    if not feature_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_provisional_scope_bridge_v07.py first.")
    feature = pd.read_csv(feature_path, low_memory=False)
    ids = sorted(set(feature["phase0b_v07_working_imdb_id"].dropna().astype(str)))

    raw_dir = ROOT / "data" / "raw" / "tmdb"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "phase0b_tmdb_us_release_cache_v07.jsonl"
    cache = {} if args.refresh else _read_cache(cache_path)
    to_fetch = ids if args.refresh else [x for x in ids if x not in cache]
    if args.limit is not None:
        to_fetch = to_fetch[: max(args.limit, 0)]

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
        "User-Agent": "dmc-film-reception-thesis/phase0b-v0.7",
    })

    fetched = 0
    for imdb_id in to_fetch:
        find_payload = _get_json(
            session,
            f"{API_ROOT}/find/{imdb_id}",
            params={"external_source": "imdb_id"},
        )
        movie_results = find_payload.get("movie_results", []) or []
        release_payload = None
        tmdb_movie_id = None
        if len(movie_results) == 1:
            tmdb_movie_id = int(movie_results[0]["id"])
            time.sleep(max(args.sleep, 0))
            release_payload = _get_json(session, f"{API_ROOT}/movie/{tmdb_movie_id}/release_dates")
        record = {
            "imdb_id": imdb_id,
            "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "tmdb_movie_id": tmdb_movie_id,
            "find_payload": find_payload,
            "release_dates_payload": release_payload,
        }
        cache[imdb_id] = record
        fetched += 1
        if fetched % 50 == 0:
            _write_cache(cache_path, cache)
            print(f"Fetched {fetched:,} new IMDb IDs this run; cache now {len(cache):,}/{len(ids):,}")
        time.sleep(max(args.sleep, 0))
    _write_cache(cache_path, cache)

    rows = []
    for imdb_id in ids:
        rec = cache.get(imdb_id)
        if rec is None:
            continue
        find_payload = rec.get("find_payload") or {}
        movie_results = find_payload.get("movie_results", []) or []
        row = summarize_tmdb_us_release_payload(
            imdb_id=imdb_id,
            tmdb_movie_id=rec.get("tmdb_movie_id"),
            find_result_count=len(movie_results),
            release_dates_payload=rec.get("release_dates_payload"),
        )
        row["tmdb_retrieved_at_utc"] = rec.get("retrieved_at_utc", "")
        rows.append(row)
    evidence = pd.DataFrame(rows)
    reports = ROOT / "reports" / "phase0b"
    reports.mkdir(parents=True, exist_ok=True)
    evidence_path = reports / "phase0b_tmdb_us_release_evidence_v07.csv"
    write_csv_deterministic(evidence, evidence_path)

    summary = {
        "phase": "0B_tmdb_us_release_evidence_capture_v0.7",
        "working_imdb_ids": len(ids),
        "cached_imdb_ids": len(set(ids) & set(cache)),
        "fetched_new_this_run": fetched,
        "remaining_not_fetched": len([x for x in ids if x not in cache]),
        "tmdb_find_by_external_id_endpoint": "/3/find/{imdb_id}?external_source=imdb_id",
        "tmdb_release_dates_endpoint": "/3/movie/{movie_id}/release_dates",
        "us_country_code": "US",
        "qualifying_release_types": [2, 3],
        "type_2_semantics": "theatrical_limited",
        "type_3_semantics": "theatrical",
        "raw_cache_sha256": sha256_file(cache_path) if cache_path.is_file() else None,
        "evidence_csv_sha256": sha256_file(evidence_path),
        "api_token_persisted": False,
        "scope_is_final": False,
        "target_scores_used": False,
    }
    write_json_deterministic(summary, reports / "phase0b_tmdb_us_release_evidence_summary_v07.json")

    print("PASS — Phase 0B TMDB U.S.-release evidence v0.7 capture complete.")
    print(f"Working IMDb IDs: {len(ids):,}")
    print(f"Cached/fetched: {summary['cached_imdb_ids']:,}")
    print(f"Remaining not fetched: {summary['remaining_not_fetched']:,}")
    print(f"New API records fetched this run: {fetched:,}")
    print("Release types 2 (limited theatrical) and 3 (theatrical) count as documented U.S. theatrical evidence.")
    print("No final thesis exclusions have been made.")


if __name__ == "__main__":
    main()
