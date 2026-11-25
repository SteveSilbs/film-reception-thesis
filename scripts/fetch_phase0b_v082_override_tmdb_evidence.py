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

from dmc_thesis.phase0b import (
    summarize_tmdb_us_release_payload,
    validate_phase0b_v082_identity_overrides,
)
from dmc_thesis.reproducibility import sha256_file, write_csv_deterministic, write_json_deterministic

API_ROOT = "https://api.themoviedb.org/3"


def _read_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    cache: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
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
    parser = argparse.ArgumentParser(
        description="Fetch TMDB U.S.-release evidence only for documented v0.8.2 corrected IMDb IDs."
    )
    parser.add_argument("--refresh", action="store_true", help="Refetch corrected IDs even when cached.")
    parser.add_argument("--sleep", type=float, default=0.05, help="Pause between API calls in seconds.")
    args = parser.parse_args()

    scope_path = ROOT / "data" / "processed" / "phase0b_provisional_scope_v07.parquet"
    override_path = ROOT / "config" / "phase0b_identity_overrides_v082.csv"
    if not scope_path.is_file():
        raise FileNotFoundError("Expected data/processed/phase0b_provisional_scope_v07.parquet")
    if not override_path.is_file():
        raise FileNotFoundError(override_path)

    scope = pd.read_parquet(scope_path)
    overrides = pd.read_csv(override_path, dtype=str, keep_default_na=False)
    overrides = validate_phase0b_v082_identity_overrides(scope, overrides)
    ids = sorted(set(overrides["corrected_imdb_id"].astype(str)))

    load_dotenv(ROOT / ".env")
    token = os.environ.get("TMDB_API_READ_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "TMDB_API_READ_TOKEN is not set. Keep the existing token in the repository .env file."
        )

    raw_dir = ROOT / "data" / "raw" / "tmdb"
    cache_path = raw_dir / "phase0b_tmdb_identity_override_cache_v082.jsonl"
    cache = _read_cache(cache_path)
    to_fetch = ids if args.refresh else [x for x in ids if x not in cache]

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
        "User-Agent": "dmc-film-reception-thesis/phase0b-v0.8.2",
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
        cache[imdb_id] = {
            "imdb_id": imdb_id,
            "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "tmdb_movie_id": tmdb_movie_id,
            "find_payload": find_payload,
            "release_dates_payload": release_payload,
        }
        fetched += 1
        time.sleep(max(args.sleep, 0))
    _write_cache(cache_path, cache)

    rows: list[dict] = []
    for imdb_id in ids:
        rec = cache.get(imdb_id)
        if rec is None:
            continue
        movie_results = (rec.get("find_payload") or {}).get("movie_results", []) or []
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
    evidence_path = reports / "phase0b_tmdb_identity_override_evidence_v082.csv"
    write_csv_deterministic(evidence, evidence_path)
    summary = {
        "phase": "0B_identity_override_tmdb_evidence_v0.8.2",
        "corrected_imdb_ids": len(ids),
        "cached_corrected_imdb_ids": len(set(ids) & set(cache)),
        "fetched_new_this_run": fetched,
        "remaining_not_fetched": len([x for x in ids if x not in cache]),
        "qualifying_us_release_types": [2, 3],
        "scope_is_final": False,
        "target_scores_used": False,
        "input_hashes": {
            "v07_scope_sha256": sha256_file(scope_path),
            "identity_override_ledger_sha256": sha256_file(override_path),
        },
        "output_hashes": {
            "raw_override_tmdb_cache_sha256": sha256_file(cache_path),
            "override_tmdb_evidence_sha256": sha256_file(evidence_path),
        },
        "api_token_persisted": False,
    }
    write_json_deterministic(summary, reports / "phase0b_tmdb_identity_override_evidence_summary_v082.json")

    print("PASS — Phase 0B v0.8.2 corrected-identity TMDB evidence capture complete.")
    print(f"Corrected IMDb IDs in override ledger: {len(ids):,}")
    print(f"Cached/fetched corrected IMDb IDs: {summary['cached_corrected_imdb_ids']:,}")
    print(f"New API records fetched this run: {fetched:,}")
    print(f"Remaining not fetched: {summary['remaining_not_fetched']:,}")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
