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
    build_phase0b_v05_manual_candidate_sheet,
    build_phase0b_v05_manual_review_triage,
    phase0b_v05_resolution_summary,
    resolve_phase0b_v05_cast_triage,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    config = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("cast_triage_v05", {})


def main() -> None:
    v04_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v04.csv.gz"
    candidates_path = ROOT / "data" / "interim" / "phase0b_imdb_cast_triage_candidates_v05.csv.gz"
    if not v04_path.is_file():
        raise FileNotFoundError("Run scripts/resolve_phase0b_imdb_crew_residual.py first.")
    if not candidates_path.is_file():
        raise FileNotFoundError("Run scripts/build_phase0b_imdb_cast_triage_candidates.py first.")

    v04 = pd.read_csv(v04_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    cfg = _cfg()
    t = cfg.get("resolution", {})
    final, ranked = resolve_phase0b_v05_cast_triage(
        v04,
        candidates,
        writer_residual_singleton_min_score=float(t.get("writer_residual_singleton_min_score", 100)),
        writer_residual_multi_min_score=float(t.get("writer_residual_multi_min_score", 120)),
        multi_min_margin=float(t.get("multi_min_margin", 25)),
        title_similarity_min=float(t.get("title_similarity_min", 0.98)),
        max_auto_year_diff=int(t.get("max_auto_year_diff", 0)),
        max_auto_runtime_diff=float(t.get("max_auto_runtime_diff", 5)),
    )
    triage = build_phase0b_v05_manual_review_triage(final)
    candidate_sheet = build_phase0b_v05_manual_candidate_sheet(
        ranked, final, top_n=int(cfg.get("manual_candidate_top_n", 3))
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    ranked_path = interim / "phase0b_imdb_cast_ranked_candidates_v05.csv.gz"
    final_path = interim / "phase0b_imdb_match_resolution_v05.csv.gz"
    accepted_path = interim / "phase0b_imdb_accepted_matches_v05.csv.gz"
    triage_path = reports / "phase0b_imdb_manual_review_triage_v05.csv"
    candidate_sheet_path = reports / "phase0b_imdb_manual_review_candidates_v05.csv"
    unmatched_path = reports / "phase0b_imdb_unmatched_after_v05.csv"
    counts_path = reports / "phase0b_imdb_cast_triage_resolution_counts_v05.csv"

    write_gzip_csv_deterministic(ranked, ranked_path)
    write_gzip_csv_deterministic(final, final_path)
    accepted = final.loc[final["accepted_imdb_id"].notna(), [
        "film_id", "title", "accepted_imdb_id", "phase0b_v05_acceptance_version",
        "phase0b_v05_resolution_status",
    ]].copy()
    write_gzip_csv_deterministic(accepted, accepted_path)
    write_csv_deterministic(triage, triage_path)
    write_csv_deterministic(candidate_sheet, candidate_sheet_path)
    unmatched = final.loc[final["phase0b_v05_resolution_status"].eq("unmatched_after_v05")].copy()
    write_csv_deterministic(unmatched, unmatched_path)

    counts = (
        final.groupby(["phase0b_v05_resolution_status", "phase0b_v05_confidence_tier"], dropna=False)
        .size().rename("film_count").reset_index()
        .sort_values(["phase0b_v05_resolution_status", "phase0b_v05_confidence_tier"])
    )
    counts["share_of_seed"] = counts["film_count"] / len(final)
    write_csv_deterministic(counts, counts_path)

    summary = phase0b_v05_resolution_summary(final, ranked, triage)
    summary["resolution_thresholds"] = {
        "writer_residual_singleton_min_score": float(t.get("writer_residual_singleton_min_score", 100)),
        "writer_residual_multi_min_score": float(t.get("writer_residual_multi_min_score", 120)),
        "multi_min_margin": float(t.get("multi_min_margin", 25)),
        "title_similarity_min": float(t.get("title_similarity_min", 0.98)),
        "max_auto_year_diff": int(t.get("max_auto_year_diff", 0)),
        "max_auto_runtime_diff": float(t.get("max_auto_runtime_diff", 5)),
    }
    summary["input_hashes"] = {
        "v04_resolution_sha256": sha256_file(v04_path),
        "v05_candidates_sha256": sha256_file(candidates_path),
    }
    summary["output_hashes"] = {
        "ranked_candidates_sha256": sha256_file(ranked_path),
        "final_resolution_sha256": sha256_file(final_path),
        "accepted_matches_sha256": sha256_file(accepted_path),
        "manual_review_triage_sha256": sha256_file(triage_path),
        "manual_candidate_sheet_sha256": sha256_file(candidate_sheet_path),
        "unmatched_sha256": sha256_file(unmatched_path),
        "resolution_counts_sha256": sha256_file(counts_path),
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_cast_triage_resolution_summary_v05.json")

    print("PASS — Phase 0B cast-assisted manual-review triage v0.5 complete.")
    print(f"Frozen v0.4 accepted matches: {summary['frozen_v04_accepted_matches']:,}")
    print(f"New v0.5 high-confidence auto-matches: {summary['v05_new_high_confidence_auto_matches']:,}")
    print(f"Total accepted IMDb IDs: {summary['total_accepted_imdb_ids_after_v05']:,}")
    print(f"Manual-review rows remaining: {summary['manual_review_rows_after_v05']:,}")
    print(f"Still unmatched after v0.5: {summary['unmatched_rows_after_v05']:,}")
    print(f"Frozen v0.4 IDs changed: {summary['frozen_v04_ids_changed']}")
    print("RT cast field available: 0 — IMDb cast is manual-review context only.")
    print("Target scores used: 0")
    print("Manual-review worksheet: reports/phase0b/phase0b_imdb_manual_review_triage_v05.csv")


if __name__ == "__main__":
    main()
