from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import phase0b_v03_resolution_summary, resolve_phase0b_v03_second_pass
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _thresholds() -> dict:
    config = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("second_pass", {}).get("resolution", {})


def main() -> None:
    v02_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution.csv.gz"
    candidates_path = ROOT / "data" / "interim" / "phase0b_imdb_second_pass_candidates.csv.gz"
    if not v02_path.is_file():
        raise FileNotFoundError("Run scripts/resolve_phase0b_imdb_matches.py first.")
    if not candidates_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_imdb_second_pass_candidates.py first.")

    v02 = pd.read_csv(v02_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    t = _thresholds()
    final, ranked = resolve_phase0b_v03_second_pass(
        v02,
        candidates,
        singleton_min_score=float(t.get("singleton_min_score", 80)),
        singleton_exact_year_max_runtime_diff=float(t.get("singleton_exact_year_max_runtime_diff", 10)),
        singleton_offset_year_max_runtime_diff=float(t.get("singleton_offset_year_max_runtime_diff", 5)),
        multi_min_score=float(t.get("multi_min_score", 100)),
        multi_min_margin=float(t.get("multi_min_margin", 20)),
        multi_max_runtime_diff=float(t.get("multi_max_runtime_diff", 5)),
        manual_medium_min_score=float(t.get("manual_medium_min_score", 65)),
        severe_runtime_conflict_minutes=int(t.get("severe_runtime_conflict_minutes", 20)),
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    ranked_path = interim / "phase0b_imdb_second_pass_ranked_candidates.csv.gz"
    final_path = interim / "phase0b_imdb_match_resolution_v03.csv.gz"
    accepted_path = interim / "phase0b_imdb_accepted_matches_v03.csv.gz"
    write_gzip_csv_deterministic(ranked, ranked_path)
    write_gzip_csv_deterministic(final, final_path)

    accepted = final.loc[final["accepted_imdb_id"].notna(), [
        "film_id",
        "title",
        "accepted_imdb_id",
        "phase0b_v03_acceptance_version",
        "phase0b_v03_resolution_status",
    ]].copy()
    write_gzip_csv_deterministic(accepted, accepted_path)

    manual = final.loc[final["phase0b_v03_manual_review_required"]].copy()
    manual = manual.sort_values(
        ["phase0b_v03_resolution_status", "phase0b_v03_candidate_count", "phase0b_v03_top_score_margin", "phase0b_v03_top_candidate_score", "film_id"],
        ascending=[True, False, True, False, True],
        na_position="last",
        kind="mergesort",
    )
    manual_path = reports / "phase0b_imdb_manual_review_after_second_pass.csv"
    write_csv_deterministic(manual, manual_path)

    unmatched = final.loc[final["phase0b_v03_resolution_status"].eq("unmatched_after_second_pass")].copy()
    unmatched_path = reports / "phase0b_imdb_unmatched_after_second_pass.csv"
    write_csv_deterministic(unmatched, unmatched_path)

    counts = (
        final.groupby(["phase0b_v03_resolution_status", "phase0b_v03_confidence_tier"], dropna=False)
        .size()
        .rename("film_count")
        .reset_index()
        .sort_values(["phase0b_v03_resolution_status", "phase0b_v03_confidence_tier"])
    )
    counts["share_of_seed"] = counts["film_count"] / len(final)
    counts_path = reports / "phase0b_imdb_second_pass_resolution_counts.csv"
    write_csv_deterministic(counts, counts_path)

    summary = phase0b_v03_resolution_summary(final, ranked)
    summary["resolution_thresholds"] = {
        "singleton_min_score": float(t.get("singleton_min_score", 80)),
        "singleton_exact_year_max_runtime_diff": float(t.get("singleton_exact_year_max_runtime_diff", 10)),
        "singleton_offset_year_max_runtime_diff": float(t.get("singleton_offset_year_max_runtime_diff", 5)),
        "multi_min_score": float(t.get("multi_min_score", 100)),
        "multi_min_margin": float(t.get("multi_min_margin", 20)),
        "multi_max_runtime_diff": float(t.get("multi_max_runtime_diff", 5)),
        "manual_medium_min_score": float(t.get("manual_medium_min_score", 65)),
        "severe_runtime_conflict_minutes": int(t.get("severe_runtime_conflict_minutes", 20)),
    }
    summary["input_hashes"] = {
        "v02_resolution_sha256": sha256_file(v02_path),
        "v03_candidates_sha256": sha256_file(candidates_path),
    }
    summary["output_hashes"] = {
        "ranked_candidates_sha256": sha256_file(ranked_path),
        "final_resolution_sha256": sha256_file(final_path),
        "accepted_matches_sha256": sha256_file(accepted_path),
        "manual_review_sha256": sha256_file(manual_path),
        "unmatched_sha256": sha256_file(unmatched_path),
        "resolution_counts_sha256": sha256_file(counts_path),
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_second_pass_resolution_summary.json")

    print("PASS — Phase 0B IMDb second-pass identity resolution v0.3 complete.")
    print(f"Frozen v0.2 accepted matches: {summary['frozen_v02_accepted_matches']:,}")
    print(f"New v0.3 high-confidence auto-matches: {summary['second_pass_new_auto_matches']:,}")
    print(f"Total accepted IMDb IDs: {summary['total_accepted_imdb_ids_after_v03']:,}")
    print(f"Manual-review rows remaining: {summary['manual_review_rows_after_second_pass']:,}")
    print(f"Still unmatched after second pass: {summary['unmatched_rows_after_second_pass']:,}")
    print(f"Frozen v0.2 IDs changed: {summary['frozen_v02_ids_changed']}")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
