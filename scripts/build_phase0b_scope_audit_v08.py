from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import attach_phase0_targets_for_v08, build_phase0b_v08_scope_audit
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def main() -> None:
    scope_path = ROOT / "data" / "processed" / "phase0b_provisional_scope_v07.parquet"
    if not scope_path.is_file():
        raise FileNotFoundError(
            "Run scripts/build_phase0b_provisional_us_scope_v07.py first. "
            "Expected data/processed/phase0b_provisional_scope_v07.parquet."
        )

    phase0_path = ROOT / "data" / "processed" / "phase0_rt_candidate_cohort.parquet"
    if not phase0_path.is_file():
        raise FileNotFoundError(
            "Expected canonical Phase 0 targets at "
            "data/processed/phase0_rt_candidate_cohort.parquet."
        )

    scope = pd.read_parquet(scope_path)
    phase0 = pd.read_parquet(phase0_path)
    scope_with_targets = attach_phase0_targets_for_v08(scope, phase0)
    audited, tables, summary = build_phase0b_v08_scope_audit(scope_with_targets)

    processed = ROOT / "data" / "processed"
    reports = ROOT / "reports" / "phase0b"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    audited_csv = processed / "phase0b_provisional_scope_audit_v08.csv.gz"
    audited_parquet = processed / "phase0b_provisional_scope_audit_v08.parquet"
    write_gzip_csv_deterministic(audited, audited_csv)
    write_parquet_deterministic(audited, audited_parquet)

    report_paths: list[Path] = []
    filenames = {
        "status_counts": "phase0b_v08_scope_status_counts.csv",
        "by_decade": "phase0b_v08_scope_by_decade.csv",
        "by_language": "phase0b_v08_scope_by_language.csv",
        "by_primary_genre": "phase0b_v08_scope_by_primary_genre.csv",
        "by_identity_state": "phase0b_v08_scope_by_identity_state.csv",
        "by_identity_source": "phase0b_v08_scope_by_identity_source.csv",
        "by_feature_status": "phase0b_v08_scope_by_feature_status.csv",
        "by_tmdb_release_status": "phase0b_v08_scope_by_tmdb_release_status.csv",
        "by_tmdb_theatrical_type": "phase0b_v08_scope_by_tmdb_theatrical_type.csv",
        "duplicate_imdb_ids": "phase0b_v08_duplicate_working_imdb_ids.csv",
        "target_group_summary": "phase0b_v08_target_summary_by_scope_group.csv",
        "target_selection_comparison": "phase0b_v08_target_selection_diagnostics.csv",
    }
    for key, filename in filenames.items():
        path = reports / filename
        write_csv_deterministic(tables[key], path)
        report_paths.append(path)

    summary["input_hashes"] = {
        "phase0b_provisional_scope_v07_parquet_sha256": sha256_file(scope_path),
        "phase0_rt_candidate_cohort_parquet_sha256": sha256_file(phase0_path),
    }
    summary["target_attachment"] = {
        "source": "canonical_phase0_rt_candidate_cohort_parquet",
        "join_key": "film_id",
        "join_semantics": "strict_one_to_one_left_join_after_v07_scope_construction",
        "columns_attached": ["critic_score", "audience_score"],
        "used_to_define_scope": False,
        "used_post_hoc_for_selection_diagnostics": True,
    }
    summary_path = reports / "phase0b_v08_scope_audit_summary.json"
    write_json_deterministic(summary, summary_path)

    outputs = [audited_csv, audited_parquet, *report_paths, summary_path]
    manifest_path = reports / "phase0b_v08_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("PASS — Phase 0B provisional scope audit & selection diagnostics v0.8 complete.")
    print(f"Seed films audited without reclassification: {len(audited):,}")
    print(f"Provisional in-scope (copied from v0.7): {summary['provisional_in_scope_rows']:,}")
    print(f"Retained pending/review (copied from v0.7): {summary['retained_pending_review_rows']:,}")
    print(f"Duplicate working IMDb IDs flagged: {summary['duplicate_working_imdb_ids']:,}")
    print("Scope flags changed by v0.8: 0")
    print("Target scores used to define scope: 0")
    print("Target scores used post hoc for selection diagnostics: YES — descriptive only")
    print("Final thesis exclusions made: 0")


if __name__ == "__main__":
    main()
