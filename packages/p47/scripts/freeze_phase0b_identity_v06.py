from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import (
    build_phase0b_v06_adjudication_sheet,
    freeze_phase0b_v06_identity,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_parquet_deterministic,
)


def _all_cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))


def main() -> None:
    config = _all_cfg()
    cfg = config.get("phase0b", {}).get("manual_adjudication_v06", {})
    repro = config.get("reproducibility", {})
    v05_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v05.csv.gz"
    triage_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_triage_v05.csv"
    candidates_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_candidates_v05.csv"
    adjudication_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_adjudication_v06.csv"
    for path in (v05_path, triage_path, candidates_path, adjudication_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    v05 = pd.read_csv(v05_path, low_memory=False)
    triage = pd.read_csv(triage_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    adjudication = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)
    expected = build_phase0b_v06_adjudication_sheet(
        v05,
        triage,
        candidates,
        top_n=int(cfg.get("manual_candidate_top_n", 3)),
        batch_size=int(cfg.get("review_batch_size", 100)),
        expected_unresolved_rows=int(cfg.get("expected_v05_unresolved_rows", 1589)),
    )
    identity, summary, collisions = freeze_phase0b_v06_identity(
        v05, adjudication, expected, candidates
    )
    expected_seed = int(cfg.get("expected_seed_rows", 16492))
    if len(identity) != expected_seed:
        raise AssertionError(f"v0.6 identity freeze expected {expected_seed:,} rows; observed {len(identity):,}")

    processed = ROOT / "data" / "processed"
    reports = ROOT / "reports" / "phase0b"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    csv_gz = processed / "phase0b_identity_freeze_v06.csv.gz"
    parquet = processed / "phase0b_identity_freeze_v06.parquet"
    collisions_path = reports / "phase0b_identity_duplicate_imdb_ids_v06.csv"
    counts_path = reports / "phase0b_identity_freeze_counts_v06.csv"

    write_gzip_csv_deterministic(identity, csv_gz)
    write_parquet_deterministic(identity, parquet, pyarrow_version=str(repro.get("pyarrow_version", "18.1.0")))
    write_csv_deterministic(collisions, collisions_path)
    counts = (
        identity.groupby("phase0b_v06_identity_status", dropna=False)
        .size().rename("film_count").reset_index()
        .sort_values("phase0b_v06_identity_status", kind="mergesort")
    )
    counts["share_of_seed"] = counts["film_count"] / len(identity)
    write_csv_deterministic(counts, counts_path)

    summary["input_hashes"] = {
        "v05_resolution_sha256": sha256_file(v05_path),
        "v05_triage_sha256": sha256_file(triage_path),
        "v05_candidate_sheet_sha256": sha256_file(candidates_path),
        "completed_adjudication_sha256": sha256_file(adjudication_path),
    }
    summary["output_hashes"] = {
        "identity_freeze_csv_gz_sha256": sha256_file(csv_gz),
        "identity_freeze_parquet_sha256": sha256_file(parquet),
        "duplicate_imdb_ids_report_sha256": sha256_file(collisions_path),
        "identity_counts_sha256": sha256_file(counts_path),
    }
    manifest = reports / "phase0b_identity_freeze_manifest_v06.json"
    write_json_deterministic(summary, manifest)

    print("PASS — Phase 0B structured manual adjudication & identity freeze v0.6 complete.")
    print(f"Seed rows frozen: {summary['seed_rows']:,}")
    print(f"Frozen v0.5 auto-accepted IDs: {summary['frozen_v05_auto_accepted_rows']:,}")
    print(f"Manual candidate accepts: {summary['manual_accepted_candidate_rows']:,}")
    print(f"Manual external accepts: {summary['manual_accepted_external_rows']:,}")
    print(f"Manual unresolved: {summary['manual_unresolved_rows']:,}")
    print(f"Final IMDb IDs populated: {summary['final_imdb_ids_populated']:,}")
    print(f"Duplicate IMDb identity IDs reported: {summary['duplicate_imdb_identity_ids']:,}")
    print("Frozen v0.5 IDs changed: 0")
    print("Target scores used: 0")
    print("Canonical identity artifact: data/processed/phase0b_identity_freeze_v06.parquet")


if __name__ == "__main__":
    main()
