from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.reproducibility import verify_output_hash_manifest, sha256_file
from dmc_thesis.phase5er import PHASE5ER_EXPECTED_ROWS


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5er"]["reception_atlas_v01"]
    report_dir = ROOT / pcfg["outputs"]["report_dir"]
    manifest_path = report_dir / "phase5er_v01_production_company_output_hashes.json"
    verify_output_hash_manifest(manifest_path, relative_to=ROOT)
    snapshot = json.loads((report_dir / "phase5er_v01_production_company_source_snapshot.json").read_text(encoding="utf-8"))
    audit = pd.read_csv(report_dir / "phase5er_v01_production_company_coverage_audit.csv", low_memory=False)
    links = pd.read_parquet(ROOT / pcfg["production_company_links_parquet"])
    cache_path = ROOT / pcfg["production_company_raw_cache"]
    p5d_manifest_path = ROOT / pcfg["phase5d_output_hash_manifest"]
    p5d_lock_path = ROOT / pcfg["input_phase5d_post_benchmark_lock"]
    p1a_manifest_path = ROOT / pcfg["phase1a_output_hash_manifest"]
    if len(audit) != PHASE5ER_EXPECTED_ROWS or audit["film_id"].duplicated().any():
        raise ValueError("Phase 5E-R production-company coverage audit must contain one row per canonical film")
    if int(snapshot.get("movie_ids_requested", -1)) != PHASE5ER_EXPECTED_ROWS or int(snapshot.get("cache_records", -1)) != PHASE5ER_EXPECTED_ROWS:
        raise ValueError("Phase 5E-R production-company source snapshot does not cover all canonical TMDb IDs")
    if snapshot.get("raw_cache_sha256") != sha256_file(cache_path):
        raise ValueError("Phase 5E-R production-company raw cache hash changed")
    if snapshot.get("phase5d_output_hash_manifest_sha256") != sha256_file(p5d_manifest_path):
        raise ValueError("Phase 5E-R production-company source is not tied to the frozen Phase 5D manifest")
    if snapshot.get("phase5d_post_benchmark_lock_sha256") != sha256_file(p5d_lock_path):
        raise ValueError("Phase 5E-R production-company source is not tied to the post-benchmark V2 lock")
    if snapshot.get("phase1a_output_hash_manifest_sha256") != sha256_file(p1a_manifest_path):
        raise ValueError("Phase 5E-R production-company source is not tied to the frozen Phase 1A manifest")
    if bool(snapshot.get("api_token_persisted")):
        raise ValueError("Phase 5E-R must not persist the TMDb API token")
    if bool(snapshot.get("enrichment_may_influence_model_v2_selection")) or bool(snapshot.get("distributor_substitution_used")):
        raise ValueError("Phase 5E-R production-company enrichment violates post-freeze or source policy")
    if links.empty or links["tmdb_company_id"].isna().any() or links["production_company_name"].astype(str).str.strip().eq("").any():
        raise ValueError("Phase 5E-R production-company links are empty or malformed")
    if links.duplicated(["film_id", "tmdb_company_id"]).any():
        raise ValueError("Phase 5E-R production-company links contain duplicates")
    print("PASS — Phase 5E-R v0.1 production-company enrichment hashes, coverage, and post-freeze source guardrails verified.")


if __name__ == "__main__":
    main()
