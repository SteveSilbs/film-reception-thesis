from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import build_phase0b_v07_provisional_scope
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_parquet_deterministic,
)


def main() -> None:
    feature_path = ROOT / "data" / "interim" / "phase0b_working_feature_scope_v07.csv.gz"
    evidence_path = ROOT / "reports" / "phase0b" / "phase0b_tmdb_us_release_evidence_v07.csv"
    if not feature_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_provisional_scope_bridge_v07.py first.")
    if not evidence_path.is_file():
        raise FileNotFoundError("Run scripts/fetch_phase0b_tmdb_us_release_evidence_v07.py first.")

    feature = pd.read_csv(feature_path, low_memory=False)
    evidence = pd.read_csv(evidence_path, low_memory=False)
    scope, summary = build_phase0b_v07_provisional_scope(feature, evidence)

    processed = ROOT / "data" / "processed"
    reports = ROOT / "reports" / "phase0b"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    full_csv = processed / "phase0b_provisional_scope_v07.csv.gz"
    full_parquet = processed / "phase0b_provisional_scope_v07.parquet"
    subset_csv = processed / "phase0b_provisional_in_scope_v07.csv.gz"
    subset_parquet = processed / "phase0b_provisional_in_scope_v07.parquet"
    review_csv = reports / "phase0b_provisional_scope_review_queue_v07.csv"
    counts_csv = reports / "phase0b_provisional_scope_counts_v07.csv"

    write_gzip_csv_deterministic(scope, full_csv)
    write_parquet_deterministic(scope, full_parquet)
    subset = scope.loc[scope["phase0b_v07_provisional_in_scope"]].copy()
    write_gzip_csv_deterministic(subset, subset_csv)
    write_parquet_deterministic(subset, subset_parquet)
    review = scope.loc[~scope["phase0b_v07_provisional_in_scope"]].copy()
    write_csv_deterministic(review, review_csv)
    counts = scope["phase0b_v07_provisional_scope_status"].value_counts(dropna=False).rename_axis(
        "phase0b_v07_provisional_scope_status"
    ).reset_index(name="film_count")
    counts["share_of_seed"] = counts["film_count"] / len(scope)
    write_csv_deterministic(counts, counts_csv)

    summary["input_hashes"] = {
        "working_feature_scope_sha256": sha256_file(feature_path),
        "tmdb_us_release_evidence_sha256": sha256_file(evidence_path),
    }
    summary["output_hashes"] = {
        "provisional_scope_csv_sha256": sha256_file(full_csv),
        "provisional_scope_parquet_sha256": sha256_file(full_parquet),
        "provisional_in_scope_csv_sha256": sha256_file(subset_csv),
        "provisional_in_scope_parquet_sha256": sha256_file(subset_parquet),
        "review_queue_sha256": sha256_file(review_csv),
        "counts_sha256": sha256_file(counts_csv),
    }
    write_json_deterministic(summary, reports / "phase0b_provisional_scope_summary_v07.json")

    print("PASS — Phase 0B provisional U.S.-theatrical feature scope v0.7 complete.")
    print(f"Seed films preserved: {len(scope):,}")
    print(f"Provisional in-scope films available for downstream work: {len(subset):,}")
    print(f"Pending/review/not-yet-documented films retained: {len(review):,}")
    print("Scope is PROVISIONAL, not final. Later v0.6 identity decisions may be merged by rerunning v0.7.")
    print("Final thesis exclusions made: 0")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
