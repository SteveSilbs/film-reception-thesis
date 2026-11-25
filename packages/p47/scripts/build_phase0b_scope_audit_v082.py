from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import (
    attach_phase0_genre_for_v082,
    attach_phase0_targets_for_v08,
    build_phase0b_v082_effective_scope,
    build_phase0b_v082_scope_audit,
    imdb_basics_metadata_for_ids_chunk,
    validate_phase0b_v082_identity_overrides,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def _load_override_imdb_metadata(basics_path: Path, corrected_ids: set[str]) -> pd.DataFrame:
    usecols = [
        "tconst", "titleType", "primaryTitle", "originalTitle", "startYear",
        "runtimeMinutes", "genres",
    ]
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        basics_path,
        sep="\t",
        compression="gzip",
        dtype=str,
        na_values="\\N",
        keep_default_na=True,
        usecols=usecols,
        chunksize=500_000,
        low_memory=False,
    ):
        got = imdb_basics_metadata_for_ids_chunk(corrected_ids, chunk)
        if not got.empty:
            chunks.append(got)
    if not chunks:
        return pd.DataFrame(columns=[
            "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
            "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
        ])
    return pd.concat(chunks, ignore_index=True).drop_duplicates("imdb_id")


def main() -> None:
    scope_path = ROOT / "data" / "processed" / "phase0b_provisional_scope_v07.parquet"
    phase0_path = ROOT / "data" / "processed" / "phase0_rt_candidate_cohort.parquet"
    override_path = ROOT / "config" / "phase0b_identity_overrides_v082.csv"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    override_tmdb_path = ROOT / "reports" / "phase0b" / "phase0b_tmdb_identity_override_evidence_v082.csv"

    for path, instruction in [
        (scope_path, "Run Phase 0B v0.7 first."),
        (phase0_path, "Run the strict Phase 0 build first."),
        (override_path, "Install the v0.8.2 correction ledger."),
        (basics_path, "Keep the previously downloaded IMDb title.basics.tsv.gz in data/raw/imdb/."),
        (override_tmdb_path, "Run scripts/fetch_phase0b_v082_override_tmdb_evidence.py first."),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {instruction}")

    v07 = pd.read_parquet(scope_path)
    phase0 = pd.read_parquet(phase0_path)
    overrides_raw = pd.read_csv(override_path, dtype=str, keep_default_na=False)
    overrides = validate_phase0b_v082_identity_overrides(v07, overrides_raw)
    corrected_ids = set(overrides["corrected_imdb_id"].astype(str))
    override_meta = _load_override_imdb_metadata(basics_path, corrected_ids)
    override_tmdb = pd.read_csv(override_tmdb_path, low_memory=False)

    # Genre is attached before scope correction; it is non-target canonical Phase 0 metadata.
    v07_with_genre = attach_phase0_genre_for_v082(v07, phase0)
    effective, correction_audit, correction_summary = build_phase0b_v082_effective_scope(
        v07_with_genre,
        overrides,
        override_meta,
        override_tmdb,
        feature_minutes=40,
    )

    processed = ROOT / "data" / "processed"
    reports = ROOT / "reports" / "phase0b"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    # Target-blind effective scope artifacts for downstream Phase 1A use.
    scope_csv = processed / "phase0b_provisional_scope_v082.csv.gz"
    scope_parquet = processed / "phase0b_provisional_scope_v082.parquet"
    in_csv = processed / "phase0b_provisional_in_scope_v082.csv.gz"
    in_parquet = processed / "phase0b_provisional_in_scope_v082.parquet"
    review_csv = reports / "phase0b_provisional_scope_review_queue_v082.csv"
    write_gzip_csv_deterministic(effective, scope_csv)
    write_parquet_deterministic(effective, scope_parquet)
    in_scope = effective.loc[effective["phase0b_v082_provisional_in_scope"].astype(bool)].copy()
    pending = effective.loc[~effective["phase0b_v082_provisional_in_scope"].astype(bool)].copy()
    write_gzip_csv_deterministic(in_scope, in_csv)
    write_parquet_deterministic(in_scope, in_parquet)
    write_csv_deterministic(pending, review_csv)

    # Targets are attached only after the effective scope is fixed, solely for selection diagnostics.
    audit_input = attach_phase0_targets_for_v08(effective, phase0)
    audited, tables, audit_summary = build_phase0b_v082_scope_audit(audit_input)
    audit_csv = processed / "phase0b_provisional_scope_audit_v082.csv.gz"
    audit_parquet = processed / "phase0b_provisional_scope_audit_v082.parquet"
    write_gzip_csv_deterministic(audited, audit_csv)
    write_parquet_deterministic(audited, audit_parquet)

    report_paths: list[Path] = []
    filenames = {
        "status_counts": "phase0b_v082_scope_status_counts.csv",
        "by_decade": "phase0b_v082_scope_by_decade.csv",
        "by_language": "phase0b_v082_scope_by_language.csv",
        "by_primary_genre": "phase0b_v082_scope_by_primary_genre.csv",
        "by_identity_state": "phase0b_v082_scope_by_identity_state.csv",
        "by_identity_source": "phase0b_v082_scope_by_identity_source.csv",
        "by_feature_status": "phase0b_v082_scope_by_feature_status.csv",
        "by_tmdb_release_status": "phase0b_v082_scope_by_tmdb_release_status.csv",
        "by_tmdb_theatrical_type": "phase0b_v082_scope_by_tmdb_theatrical_type.csv",
        "duplicate_imdb_ids": "phase0b_v082_duplicate_effective_imdb_ids.csv",
        "target_group_summary": "phase0b_v082_target_summary_by_scope_group.csv",
        "target_selection_comparison": "phase0b_v082_target_selection_diagnostics.csv",
    }
    for key, filename in filenames.items():
        path = reports / filename
        write_csv_deterministic(tables[key], path)
        report_paths.append(path)

    correction_path = reports / "phase0b_v082_identity_override_audit.csv"
    write_csv_deterministic(correction_audit, correction_path)
    report_paths.append(correction_path)
    scope_changes_path = reports / "phase0b_v082_scope_changes_from_v07.csv"
    write_csv_deterministic(
        correction_audit.loc[correction_audit["phase0b_v082_scope_changed_from_v07"].astype(bool)].copy()
        if not correction_audit.empty else correction_audit.copy(),
        scope_changes_path,
    )
    report_paths.append(scope_changes_path)

    summary = dict(audit_summary)
    summary["correction_layer"] = correction_summary
    summary["input_hashes"] = {
        "phase0b_provisional_scope_v07_parquet_sha256": sha256_file(scope_path),
        "phase0_rt_candidate_cohort_parquet_sha256": sha256_file(phase0_path),
        "identity_override_ledger_sha256": sha256_file(override_path),
        "imdb_title_basics_sha256": sha256_file(basics_path),
        "override_tmdb_evidence_sha256": sha256_file(override_tmdb_path),
    }
    summary["genre_repair"] = {
        "source": "canonical_phase0_rt_candidate_cohort_parquet.genres_raw",
        "join_key": "film_id",
        "join_semantics": "strict_one_to_one_non_target_metadata_attachment",
        "used_to_define_scope": False,
    }
    summary["target_attachment"] = {
        "source": "canonical_phase0_rt_candidate_cohort_parquet",
        "join_key": "film_id",
        "join_semantics": "strict_one_to_one_after_v0.8.2_effective_scope_construction",
        "columns_attached": ["critic_score", "audience_score"],
        "used_to_define_scope": False,
        "used_post_hoc_for_selection_diagnostics": True,
    }
    summary["phase1a_handoff_artifact"] = "data/processed/phase0b_provisional_in_scope_v082.parquet"
    summary_path = reports / "phase0b_v082_scope_audit_summary.json"
    write_json_deterministic(summary, summary_path)

    outputs = [
        scope_csv, scope_parquet, in_csv, in_parquet, review_csv,
        audit_csv, audit_parquet, *report_paths, summary_path,
    ]
    manifest_path = reports / "phase0b_v082_output_hashes.json"
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("PASS — Phase 0B v0.8.2 audit corrections, genre repair & identity override complete.")
    print(f"Seed films preserved: {len(effective):,}")
    print(f"Documented identity overrides applied: {correction_summary['identity_overrides_applied']:,}")
    print(f"Non-overridden scope decisions changed: {correction_summary['non_override_scope_changes']:,}")
    print(f"Scope changes caused by documented override(s): {correction_summary['scope_changes_due_to_documented_overrides']:,}")
    print(f"Provisional in-scope films: {audit_summary['provisional_in_scope_rows']:,}")
    print(f"Retained pending/review films: {audit_summary['retained_pending_review_rows']:,}")
    print(f"Duplicate effective IMDb IDs remaining: {audit_summary['duplicate_effective_imdb_ids']:,}")
    print(f"Primary genre nonmissing rows: {audit_summary['primary_genre_nonmissing_rows']:,}")
    print(f"Primary genre missing rows: {audit_summary['primary_genre_missing_rows']:,}")
    print("Target scores used to define scope: 0")
    print("Target scores used post hoc for selection diagnostics: YES — descriptive only")
    print("Final thesis exclusions made: 0")


if __name__ == "__main__":
    main()
