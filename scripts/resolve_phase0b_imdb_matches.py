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
    phase0b_imdb_resolution_summary,
    resolve_imdb_matches,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _load_thresholds() -> dict:
    config_path = ROOT / "config" / "project.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("match_resolution", {})


def main() -> None:
    seed_path = ROOT / "data" / "interim" / "phase0b_external_match_seed.csv.gz"
    candidates_path = ROOT / "data" / "interim" / "phase0b_imdb_basics_candidates.csv.gz"
    if not seed_path.is_file():
        raise FileNotFoundError("Run scripts/run_phase0b_preflight.py first.")
    if not candidates_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_imdb_basics_candidates.py first.")

    seed = pd.read_csv(seed_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    thresholds = _load_thresholds()

    resolution, ranked = resolve_imdb_matches(
        seed,
        candidates,
        singleton_min_score=float(thresholds.get("singleton_min_score", 70)),
        singleton_exact_year_max_runtime_diff=float(
            thresholds.get("singleton_exact_year_max_runtime_diff", 10)
        ),
        singleton_offset_year_max_runtime_diff=float(
            thresholds.get("singleton_offset_year_max_runtime_diff", 5)
        ),
        multi_min_score=float(thresholds.get("multi_min_score", 85)),
        multi_min_margin=float(thresholds.get("multi_min_margin", 15)),
        multi_max_runtime_diff=float(thresholds.get("multi_max_runtime_diff", 5)),
        manual_medium_min_score=float(thresholds.get("manual_medium_min_score", 60)),
        severe_runtime_conflict_minutes=int(
            thresholds.get("severe_runtime_conflict_minutes", 20)
        ),
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    ranked_path = interim / "phase0b_imdb_ranked_candidates.csv.gz"
    resolution_path = interim / "phase0b_imdb_match_resolution.csv.gz"
    accepted_path = interim / "phase0b_imdb_accepted_matches.csv.gz"
    write_gzip_csv_deterministic(ranked, ranked_path)
    write_gzip_csv_deterministic(resolution, resolution_path)

    accepted = resolution.loc[
        resolution["phase0b_match_resolution_status"].eq("high_confidence_auto_match"),
        [
            "film_id",
            "accepted_imdb_id",
            "proposed_imdb_primary_title",
            "proposed_imdb_original_title",
            "proposed_imdb_start_year",
            "proposed_imdb_runtime_minutes",
            "phase0b_top_candidate_score",
            "phase0b_candidate_count",
            "phase0b_top_score_margin",
        ],
    ].copy()
    write_gzip_csv_deterministic(accepted, accepted_path)

    manual = resolution.loc[resolution["phase0b_manual_review_required"]].copy()
    manual = manual.sort_values(
        [
            "phase0b_match_resolution_status",
            "phase0b_candidate_count",
            "phase0b_top_score_margin",
            "phase0b_top_candidate_score",
            "film_id",
        ],
        ascending=[True, False, True, False, True],
        na_position="last",
    )
    write_csv_deterministic(manual, reports / "phase0b_imdb_manual_review.csv")

    unmatched = resolution.loc[
        resolution["phase0b_match_resolution_status"].eq("unmatched_second_pass")
    ].copy()
    write_csv_deterministic(unmatched, reports / "phase0b_imdb_unmatched_second_pass.csv")

    status_counts = (
        resolution.groupby(
            ["phase0b_match_resolution_status", "phase0b_match_confidence_tier"],
            dropna=False,
        )
        .size()
        .rename("film_count")
        .reset_index()
        .sort_values(["phase0b_match_resolution_status", "phase0b_match_confidence_tier"])
    )
    status_counts["share_of_seed"] = status_counts["film_count"] / len(resolution)
    write_csv_deterministic(status_counts, reports / "phase0b_imdb_match_resolution_counts.csv")

    summary = phase0b_imdb_resolution_summary(resolution, ranked)
    summary["match_resolution_thresholds"] = {
        "singleton_min_score": float(thresholds.get("singleton_min_score", 70)),
        "singleton_exact_year_max_runtime_diff": float(
            thresholds.get("singleton_exact_year_max_runtime_diff", 10)
        ),
        "singleton_offset_year_max_runtime_diff": float(
            thresholds.get("singleton_offset_year_max_runtime_diff", 5)
        ),
        "multi_min_score": float(thresholds.get("multi_min_score", 85)),
        "multi_min_margin": float(thresholds.get("multi_min_margin", 15)),
        "multi_max_runtime_diff": float(thresholds.get("multi_max_runtime_diff", 5)),
        "manual_medium_min_score": float(thresholds.get("manual_medium_min_score", 60)),
        "severe_runtime_conflict_minutes": int(
            thresholds.get("severe_runtime_conflict_minutes", 20)
        ),
    }
    summary["input_hashes"] = {
        "phase0b_external_match_seed_sha256": sha256_file(seed_path),
        "phase0b_imdb_basics_candidates_sha256": sha256_file(candidates_path),
    }
    summary["output_hashes"] = {
        "phase0b_imdb_ranked_candidates_sha256": sha256_file(ranked_path),
        "phase0b_imdb_match_resolution_sha256": sha256_file(resolution_path),
        "phase0b_imdb_accepted_matches_sha256": sha256_file(accepted_path),
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_match_resolution_summary.json")

    print("PASS — Phase 0B IMDb match resolution v0.2 complete.")
    print(f"Seed films: {len(resolution):,}")
    print(f"Ranked candidate rows: {len(ranked):,}")
    print(f"High-confidence auto-matches: {summary['high_confidence_auto_matches']:,}")
    print(f"Manual-review rows: {summary['manual_review_rows']:,}")
    print(f"  Ambiguous multi-candidate rows: {summary['ambiguous_manual_review_rows']:,}")
    print(f"Unmatched second-pass rows: {summary['unmatched_second_pass_rows']:,}")
    print("Target scores used: 0")
    print("Only high-confidence rule-passing rows receive accepted_imdb_id.")


if __name__ == "__main__":
    main()
