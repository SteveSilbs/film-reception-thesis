from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)
from dmc_thesis.phase5er import PHASE5ER_EXPECTED_ROWS

API_ROOT = "https://api.themoviedb.org/3"
VERSION = "phase5er_tmdb_production_company_enrichment_v0.1"


def _manifest_record(manifest: dict, relative_path: str) -> dict:
    matches = [r for r in manifest.get("files", []) if r.get("path") == relative_path]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one manifest record for {relative_path}; observed {len(matches)}")
    return matches[0]


def _assert_record(path: Path, manifest: dict) -> None:
    record = _manifest_record(manifest, path.relative_to(ROOT).as_posix())
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != record["sha256"] or path.stat().st_size != int(record["bytes"]):
        raise ValueError(f"Frozen input integrity mismatch: {path.relative_to(ROOT).as_posix()}")


def _read_cache(path: Path) -> dict[int, dict]:
    if not path.is_file():
        return {}
    out: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[int(rec["tmdb_movie_id"])] = rec
    return out


def _write_cache(path: Path, cache: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for movie_id in sorted(cache):
            f.write(json.dumps(cache[movie_id], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def _get_movie_details(session: requests.Session, movie_id: int, *, max_retries: int = 6) -> tuple[str, dict | None]:
    url = f"{API_ROOT}/movie/{movie_id}"
    for attempt in range(max_retries):
        response = session.get(url, timeout=45)
        if response.status_code == 404:
            return "not_found", None
        if response.status_code == 429:
            time.sleep(max(float(response.headers.get("Retry-After", "2")), 1.0))
            continue
        if response.status_code >= 500:
            time.sleep(min(2 ** attempt, 20))
            continue
        response.raise_for_status()
        return "ok", response.json()
    raise RuntimeError(f"TMDb request failed after {max_retries} attempts: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture post-freeze TMDb production-company details for Phase 5E-R.")
    parser.add_argument("--limit", type=int, default=None, help="Fetch at most N uncached TMDb movie IDs.")
    parser.add_argument("--sleep", type=float, default=0.03, help="Pause between API calls in seconds.")
    parser.add_argument("--refresh", action="store_true", help="Refetch all or --limit selected movie IDs.")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5er"]["reception_atlas_v01"]

    # This target-derived enrichment is authorized only after the frozen V2 historical benchmark is consumed and locked.
    p5d_manifest_path = ROOT / pcfg["phase5d_output_hash_manifest"]
    p5d_manifest = json.loads(p5d_manifest_path.read_text(encoding="utf-8"))
    p5d_summary_path = ROOT / pcfg["input_phase5d_summary"]
    p5d_compliance_path = ROOT / pcfg["input_phase5d_compliance"]
    p5d_lock_path = ROOT / pcfg["input_phase5d_post_benchmark_lock"]
    for frozen_path in [p5d_summary_path, p5d_compliance_path, p5d_lock_path]:
        _assert_record(frozen_path, p5d_manifest)
    p5d_summary = json.loads(p5d_summary_path.read_text(encoding="utf-8"))
    p5d_compliance = json.loads(p5d_compliance_path.read_text(encoding="utf-8"))
    p5d_lock = json.loads(p5d_lock_path.read_text(encoding="utf-8"))
    if p5d_summary.get("historical_benchmark_status") != "previously_exposed_post_primary_historical_benchmark":
        raise ValueError("Phase 5E-R production-company enrichment requires the completed, correctly labeled Phase 5D benchmark")
    if bool(p5d_summary.get("retuning_after_historical_benchmark_allowed")) or bool(p5d_lock.get("specification_changed_in_phase5d")):
        raise ValueError("Phase 5E-R production-company enrichment requires the post-benchmark V2 lock")
    if bool(p5d_compliance.get("phase5c_frozen_v2_specifications_modified")):
        raise ValueError("Phase 5E-R production-company enrichment cannot run after a frozen V2 specification change")

    metadata_path = ROOT / pcfg["input_metadata_backbone"]
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}; run Phase 1A first.")
    p1a_manifest_path = ROOT / pcfg["phase1a_output_hash_manifest"]
    p1a_manifest = json.loads(p1a_manifest_path.read_text(encoding="utf-8"))
    _assert_record(metadata_path, p1a_manifest)
    metadata = pd.read_parquet(metadata_path)
    required = {"film_id", "tmdb_movie_id"}
    if missing := required - set(metadata.columns):
        raise ValueError(f"Phase 5E-R production-company enrichment metadata missing: {sorted(missing)}")
    if len(metadata) != PHASE5ER_EXPECTED_ROWS or metadata["film_id"].duplicated().any():
        raise ValueError("Phase 5E-R production-company enrichment requires canonical 13,180-row Phase 1A metadata")
    if metadata["tmdb_movie_id"].isna().any():
        raise ValueError("Phase 5E-R requires a resolved TMDb movie ID for every film")
    metadata = metadata[["film_id", "tmdb_movie_id"]].copy()
    metadata["tmdb_movie_id"] = pd.to_numeric(metadata["tmdb_movie_id"], errors="raise").astype(int)
    if metadata["tmdb_movie_id"].duplicated().any():
        raise ValueError("Phase 5E-R expects unique TMDb movie IDs across the canonical film corpus")

    cache_path = ROOT / pcfg["production_company_raw_cache"]
    cache = {} if args.refresh else _read_cache(cache_path)
    ids = sorted(metadata["tmdb_movie_id"].tolist())
    to_fetch = ids if args.refresh else [x for x in ids if x not in cache]
    if args.limit is not None:
        to_fetch = to_fetch[: max(0, int(args.limit))]

    fetched = 0
    if to_fetch:
        load_dotenv(ROOT / ".env")
        token = os.environ.get("TMDB_API_READ_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "TMDB_API_READ_TOKEN is not set. This post-freeze enrichment requires the same private TMDb read token convention used in Phase 0B."
            )
        session = requests.Session()
        session.headers.update({
            "Authorization": f"Bearer {token}",
            "accept": "application/json",
            "User-Agent": "dmc-film-reception-thesis/phase5er-v0.1",
        })
        for movie_id in to_fetch:
            status, payload = _get_movie_details(session, int(movie_id))
            cache[int(movie_id)] = {
                "tmdb_movie_id": int(movie_id),
                "retrieved_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "status": status,
                "movie_details_payload": payload,
            }
            fetched += 1
            if fetched % 50 == 0:
                _write_cache(cache_path, cache)
                print(f"Fetched {fetched:,} new TMDb movie-detail records; cache {len(cache):,}/{len(ids):,}")
            time.sleep(max(float(args.sleep), 0.0))
        _write_cache(cache_path, cache)

    missing_cache = [x for x in ids if x not in cache]
    if missing_cache:
        raise RuntimeError(
            f"Phase 5E-R production-company cache is incomplete: {len(missing_cache):,} of {len(ids):,} movie IDs remain. "
            "Rerun without --limit before building the Atlas."
        )

    id_to_film = dict(zip(metadata["tmdb_movie_id"], metadata["film_id"].astype(str)))
    rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for movie_id in ids:
        rec = cache[movie_id]
        payload = rec.get("movie_details_payload") or {}
        companies = payload.get("production_companies", []) or []
        valid_companies = []
        for company in companies:
            if company.get("id") is None or not str(company.get("name", "")).strip():
                continue
            valid_companies.append(company)
            rows.append({
                "film_id": id_to_film[movie_id],
                "tmdb_movie_id": int(movie_id),
                "tmdb_company_id": int(company["id"]),
                "production_company_name": str(company["name"]).strip(),
                "origin_country": str(company.get("origin_country") or "").strip(),
                "phase5er_source": "TMDb_movie_details_production_companies_post_Model_V2_freeze",
            })
        audit_rows.append({
            "film_id": id_to_film[movie_id],
            "tmdb_movie_id": int(movie_id),
            "tmdb_status": str(rec.get("status", "")),
            "production_company_count": len(valid_companies),
            "has_production_company": bool(valid_companies),
            "retrieved_at_utc": rec.get("retrieved_at_utc", ""),
        })

    links = pd.DataFrame(rows, columns=[
        "film_id", "tmdb_movie_id", "tmdb_company_id", "production_company_name", "origin_country", "phase5er_source"
    ])
    if not links.empty:
        links = links.drop_duplicates(["film_id", "tmdb_company_id"]).sort_values(
            ["film_id", "production_company_name", "tmdb_company_id"], kind="stable"
        ).reset_index(drop=True)
    audit = pd.DataFrame(audit_rows).sort_values("film_id", kind="stable").reset_index(drop=True)

    data_dir = ROOT / "data" / "processed"
    report_dir = ROOT / "reports" / "phase5er"
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    parquet_path = ROOT / pcfg["production_company_links_parquet"]
    csv_path = ROOT / pcfg["production_company_links_csv_gz"]
    write_parquet_deterministic(links, parquet_path); outputs.append(parquet_path)
    write_gzip_csv_deterministic(links, csv_path); outputs.append(csv_path)
    audit_path = report_dir / "phase5er_v01_production_company_coverage_audit.csv"
    write_csv_deterministic(audit, audit_path); outputs.append(audit_path)

    source_snapshot = {
        "phase": VERSION,
        "status": "post_model_v2_freeze_descriptive_source_enrichment",
        "endpoint": "/3/movie/{movie_id}",
        "movie_ids_requested": len(ids),
        "cache_records": len(cache),
        "tmdb_ok_records": int(sum(str(cache[x].get("status")) == "ok" for x in ids)),
        "tmdb_not_found_records": int(sum(str(cache[x].get("status")) == "not_found" for x in ids)),
        "films_with_at_least_one_production_company": int(audit["has_production_company"].sum()),
        "production_company_links": int(len(links)),
        "unique_production_companies": int(links["tmdb_company_id"].nunique()) if len(links) else 0,
        "raw_cache_path": cache_path.relative_to(ROOT).as_posix(),
        "raw_cache_sha256": sha256_file(cache_path),
        "phase1a_metadata_backbone_sha256": sha256_file(metadata_path),
        "phase1a_output_hash_manifest_sha256": sha256_file(p1a_manifest_path),
        "phase5d_output_hash_manifest_sha256": sha256_file(p5d_manifest_path),
        "phase5d_post_benchmark_lock_sha256": sha256_file(p5d_lock_path),
        "api_token_persisted": False,
        "model_v2_selection_already_frozen_before_enrichment": True,
        "enrichment_may_influence_model_v2_selection": False,
        "distributor_substitution_used": False,
    }
    source_path = report_dir / "phase5er_v01_production_company_source_snapshot.json"
    write_json_deterministic(source_snapshot, source_path); outputs.append(source_path)
    manifest_path = report_dir / "phase5er_v01_production_company_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("PASS — Phase 5E-R v0.1 TMDb production-company post-freeze enrichment complete.")
    print(f"Canonical films: {len(metadata):,}")
    print(f"Films with >=1 TMDb production company: {int(audit['has_production_company'].sum()):,}")
    print(f"Unique production companies: {int(links['tmdb_company_id'].nunique()) if len(links) else 0:,}")
    print(f"Production-company film links: {len(links):,}")
    print(f"New API records fetched this invocation: {fetched:,}")
    print("Distributor substituted for production company: NO")
    print("Model V2 selection may be influenced by this enrichment: NO")


if __name__ == "__main__":
    main()
