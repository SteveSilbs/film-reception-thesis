from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import phase0b_v04_resolution_summary, resolve_phase0b_v04_crew_residual
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    config = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("crew_residual_v04", {}).get("resolution", {})


def main() -> None:
    v03_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v03.csv.gz"
    candidates_path = ROOT / "data" / "interim" / "phase0b_imdb_crew_residual_candidates_v04.csv.gz"
    if not v03_path.is_file():
        raise FileNotFoundError("Run scripts/resolve_phase0b_imdb_second_pass.py first.")
    if not candidates_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_imdb_crew_residual_candidates.py first.")

    v03 = pd.read_csv(v03_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    t = _cfg()
    final, ranked = resolve_phase0b_v04_crew_residual(
        v03,
        candidates,
        existing_singleton_min_score=float(t.get("existing_singleton_min_score", 125)),
        existing_multi_min_score=float(t.get("existing_multi_min_score", 145)),
        residual_singleton_min_score=float(t.get("residual_singleton_min_score", 100)),
        residual_multi_min_score=float(t.get("residual_multi_min_score", 125)),
        multi_min_margin=float(t.get("multi_min_margin", 20)),
        title_similarity_min=float(t.get("title_similarity_min", 0.90)),
        residual_missing_runtime_title_similarity_min=float(t.get("residual_missing_runtime_title_similarity_min", 0.95)),
        max_auto_year_diff=int(t.get("max_auto_year_diff", 1)),
        max_auto_runtime_diff=float(t.get("max_auto_runtime_diff", 10)),
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    ranked_path = interim / "phase0b_imdb_crew_ranked_candidates_v04.csv.gz"
    final_path = interim / "phase0b_imdb_match_resolution_v04.csv.gz"
    accepted_path = interim / "phase0b_imdb_accepted_matches_v04.csv.gz"
    write_gzip_csv_deterministic(ranked, ranked_path)
    write_gzip_csv_deterministic(final, final_path)

    accepted = final.loc[final["accepted_imdb_id"].notna(), [
        "film_id", "title", "accepted_imdb_id", "phase0b_v04_acceptance_version",
        "phase0b_v04_resolution_status",
    ]].copy()
    write_gzip_csv_deterministic(accepted, accepted_path)

    manual = final.loc[final["phase0b_v04_manual_review_required"]].copy().sort_values(
        ["phase0b_v04_candidate_count", "phase0b_v04_top_score_margin", "phase0b_v04_top_candidate_score", "film_id"],
        ascending=[False, True, False, True],
        na_position="last",
        kind="mergesort",
    )
    manual_path = reports / "phase0b_imdb_manual_review_after_crew_v04.csv"
    write_csv_deterministic(manual, manual_path)

    unmatched = final.loc[
        final["phase0b_v04_resolution_status"].eq("unmatched_after_residual_recovery")
    ].copy()
    unmatched_path = reports / "phase0b_imdb_unmatched_after_residual_recovery_v04.csv"
    write_csv_deterministic(unmatched, unmatched_path)

    counts = (
        final.groupby(["phase0b_v04_resolution_status", "phase0b_v04_confidence_tier"], dropna=False)
        .size().rename("film_count").reset_index()
        .sort_values(["phase0b_v04_resolution_status", "phase0b_v04_confidence_tier"])
    )
    counts["share_of_seed"] = counts["film_count"] / len(final)
    counts_path = reports / "phase0b_imdb_crew_resolution_counts_v04.csv"
    write_csv_deterministic(counts, counts_path)

    summary = phase0b_v04_resolution_summary(final, ranked)
    summary["resolution_thresholds"] = {
        "existing_singleton_min_score": float(t.get("existing_singleton_min_score", 125)),
        "existing_multi_min_score": float(t.get("existing_multi_min_score", 145)),
        "residual_singleton_min_score": float(t.get("residual_singleton_min_score", 100)),
        "residual_multi_min_score": float(t.get("residual_multi_min_score", 125)),
        "multi_min_margin": float(t.get("multi_min_margin", 20)),
        "title_similarity_min": float(t.get("title_similarity_min", 0.90)),
        "residual_missing_runtime_title_similarity_min": float(t.get("residual_missing_runtime_title_similarity_min", 0.95)),
        "max_auto_year_diff": int(t.get("max_auto_year_diff", 1)),
        "max_auto_runtime_diff": float(t.get("max_auto_runtime_diff", 10)),
    }
    summary["input_hashes"] = {
        "v03_resolution_sha256": sha256_file(v03_path),
        "v04_candidates_sha256": sha256_file(candidates_path),
    }
    summary["output_hashes"] = {
        "ranked_candidates_sha256": sha256_file(ranked_path),
        "final_resolution_sha256": sha256_file(final_path),
        "accepted_matches_sha256": sha256_file(accepted_path),
        "manual_review_sha256": sha256_file(manual_path),
        "unmatched_sha256": sha256_file(unmatched_path),
        "resolution_counts_sha256": sha256_file(counts_path),
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_crew_resolution_summary_v04.json")

    print("PASS — Phase 0B crew-assisted IMDb disambiguation & residual recovery v0.4 complete.")
    print(f"Frozen v0.3 accepted matches: {summary['frozen_v03_accepted_matches']:,}")
    print(f"New v0.4 high-confidence auto-matches: {summary['v04_new_high_confidence_auto_matches']:,}")
    print(f"Total accepted IMDb IDs: {summary['total_accepted_imdb_ids_after_v04']:,}")
    print(f"Manual-review rows remaining: {summary['manual_review_rows_after_v04']:,}")
    print(f"Still unmatched after residual recovery: {summary['unmatched_rows_after_v04']:,}")
    print(f"Frozen v0.3 IDs changed: {summary['frozen_v03_ids_changed']}")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
