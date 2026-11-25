from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase1a import (
    PHASE1A_V01_EXPECTED_ROWS,
    assert_phase1a_v01_target_free_columns,
    attach_phase0_safe_metadata_v01,
    build_imdb_person_links_v01,
    build_phase1a_metadata_backbone_v01,
    build_phase1a_v01_reports,
    extract_name_metadata_for_ids,
    extract_principal_cast_for_ids,
    extract_title_crew_for_ids,
    phase1a_v01_summary,
    principal_cast_to_person_links,
    title_crew_to_person_links,
)
from dmc_thesis.reproducibility import (
    assert_sha256,
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def _cfg() -> tuple[dict, dict]:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    phase1a = cfg.get("phase1a", {}).get("metadata_baseline_v01", {})
    repro = cfg.get("reproducibility", {})
    return phase1a, repro


def main() -> None:
    cfg, repro = _cfg()
    scope_path = ROOT / cfg.get(
        "input_scope_artifact", "data/processed/phase0b_provisional_in_scope_v082.parquet"
    )
    phase0_path = ROOT / cfg.get(
        "canonical_phase0_artifact", "data/processed/phase0_rt_candidate_cohort.parquet"
    )
    imdb_cfg = cfg.get("imdb_sources", {})
    crew_path = ROOT / imdb_cfg.get("title_crew", "data/raw/imdb/title.crew.tsv.gz")
    principals_path = ROOT / imdb_cfg.get(
        "title_principals", "data/raw/imdb/title.principals.tsv.gz"
    )
    names_path = ROOT / imdb_cfg.get("name_basics", "data/raw/imdb/name.basics.tsv.gz")

    for path, instruction in [
        (scope_path, "Run Phase 0B v0.8.2 first."),
        (phase0_path, "Run the strict Phase 0 build first."),
        (crew_path, "Keep the Phase 0B IMDb title.crew snapshot in data/raw/imdb/."),
        (principals_path, "Keep the Phase 0B IMDb title.principals snapshot in data/raw/imdb/."),
        (names_path, "Keep the Phase 0B IMDb name.basics snapshot in data/raw/imdb/."),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {instruction}")

    # Reuse exactly the IMDb snapshots that were already pinned during Phase 0B.
    assert_sha256(crew_path, imdb_cfg["title_crew_sha256"])
    assert_sha256(principals_path, imdb_cfg["title_principals_sha256"])
    assert_sha256(names_path, imdb_cfg["name_basics_sha256"])

    scope = pd.read_parquet(scope_path)
    phase0 = pd.read_parquet(phase0_path)
    expected_rows = int(cfg.get("expected_film_rows", PHASE1A_V01_EXPECTED_ROWS))
    if len(scope) != expected_rows:
        raise ValueError(
            f"Phase 1A v0.1 expected {expected_rows:,} v0.8.2 in-scope rows; observed {len(scope):,}. "
            "If Phase 0B was intentionally updated, revise the Phase 1A config as a new documented rebuild."
        )
    if scope["film_id"].nunique() != expected_rows:
        raise ValueError("Phase 1A v0.1 scope handoff does not contain one unique film_id per row")

    scope_rt = attach_phase0_safe_metadata_v01(scope, phase0)
    imdb_ids = set(scope_rt["phase0b_v082_effective_imdb_id"].dropna().astype(str))
    if len(imdb_ids) != expected_rows:
        raise ValueError(
            "Phase 1A v0.1 requires one unique effective IMDb identity for every provisional in-scope film"
        )

    chunksize = int(imdb_cfg.get("chunksize", 500_000))
    principal_ordering_max = int(imdb_cfg.get("principal_ordering_max", 10))
    crew = extract_title_crew_for_ids(crew_path, imdb_ids, chunksize=chunksize)
    principals = extract_principal_cast_for_ids(
        principals_path,
        imdb_ids,
        ordering_max=principal_ordering_max,
        chunksize=chunksize,
    )
    raw_links = pd.concat(
        [title_crew_to_person_links(crew), principal_cast_to_person_links(principals)],
        ignore_index=True,
    )
    person_ids = set(raw_links["person_id"].dropna().astype(str)) if not raw_links.empty else set()
    names = extract_name_metadata_for_ids(names_path, person_ids, chunksize=chunksize)
    person_links = build_imdb_person_links_v01(scope_rt, crew, principals, names)
    backbone = build_phase1a_metadata_backbone_v01(scope_rt, person_links)
    assert_phase1a_v01_target_free_columns(backbone.columns)
    reports = build_phase1a_v01_reports(backbone, person_links)
    summary = phase1a_v01_summary(backbone, person_links, reports)

    processed = ROOT / "data" / "processed"
    report_dir = ROOT / "reports" / "phase1a"
    processed.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    outputs_cfg = cfg.get("outputs", {})
    backbone_parquet = ROOT / outputs_cfg.get(
        "metadata_backbone_parquet", "data/processed/phase1a_metadata_backbone_v01.parquet"
    )
    backbone_csv = ROOT / outputs_cfg.get(
        "metadata_backbone_csv_gz", "data/processed/phase1a_metadata_backbone_v01.csv.gz"
    )
    links_parquet = ROOT / outputs_cfg.get(
        "imdb_person_links_parquet", "data/processed/phase1a_imdb_person_links_v01.parquet"
    )
    links_csv = ROOT / outputs_cfg.get(
        "imdb_person_links_csv_gz", "data/processed/phase1a_imdb_person_links_v01.csv.gz"
    )

    pyarrow_version = repro.get("pyarrow_version")
    write_parquet_deterministic(backbone, backbone_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(backbone, backbone_csv)
    write_parquet_deterministic(person_links, links_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(person_links, links_csv)

    report_filenames = {
        "missingness": "phase1a_v01_missingness.csv",
        "field_registry": "phase1a_v01_field_registry.csv",
        "quarantined_fields": "phase1a_v01_quarantined_fields.csv",
        "conflict_summary": "phase1a_v01_cross_source_conflict_summary.csv",
        "conflict_queue": "phase1a_v01_cross_source_conflict_queue.csv",
        "mpa_rating_levels": "phase1a_v01_mpa_rating_levels.csv",
        "primary_genre_levels": "phase1a_v01_primary_genre_levels.csv",
        "language_levels": "phase1a_v01_language_levels.csv",
        "distributor_levels": "phase1a_v01_distributor_levels.csv",
        "tmdb_release_pattern_levels": "phase1a_v01_tmdb_release_pattern_levels.csv",
        "person_role_counts": "phase1a_v01_person_role_counts.csv",
    }
    report_paths: list[Path] = []
    for key, filename in report_filenames.items():
        path = report_dir / filename
        write_csv_deterministic(reports[key], path)
        report_paths.append(path)

    summary["input_hashes"] = {
        "phase0b_provisional_in_scope_v082_parquet_sha256": sha256_file(scope_path),
        "phase0_rt_candidate_cohort_parquet_sha256": sha256_file(phase0_path),
        "imdb_title_crew_sha256": sha256_file(crew_path),
        "imdb_title_principals_sha256": sha256_file(principals_path),
        "imdb_name_basics_sha256": sha256_file(names_path),
    }
    summary["source_snapshot_policy"] = {
        "imdb_snapshots": "same pinned dynamic IMDb snapshots already used in Phase 0B",
        "tmdb_release_evidence": "carried from Phase 0B v0.8.2; no new TMDB API call in Phase 1A v0.1",
        "rotten_tomatoes": "same pinned April 2023 source family represented by canonical Phase 0 artifact",
    }
    summary["outputs"] = {
        "metadata_backbone": backbone_parquet.relative_to(ROOT).as_posix(),
        "imdb_person_links": links_parquet.relative_to(ROOT).as_posix(),
        "field_registry": (report_dir / report_filenames["field_registry"]).relative_to(ROOT).as_posix(),
        "quarantined_fields": (report_dir / report_filenames["quarantined_fields"]).relative_to(ROOT).as_posix(),
    }
    summary_path = report_dir / "phase1a_v01_summary.json"
    write_json_deterministic(summary, summary_path)

    outputs = [
        backbone_parquet,
        backbone_csv,
        links_parquet,
        links_csv,
        *report_paths,
        summary_path,
    ]
    manifest_path = ROOT / outputs_cfg.get(
        "output_hash_manifest", "reports/phase1a/phase1a_v01_output_hashes.json"
    )
    write_output_hash_manifest(outputs, manifest_path, relative_to=ROOT)

    print("PASS — Phase 1A v0.1 provisional metadata enrichment baseline complete.")
    print(f"Provisional in-scope film rows preserved: {len(backbone):,}")
    print(f"Unique effective IMDb IDs: {backbone['imdb_id'].nunique():,}")
    print(f"IMDb person-link rows: {len(person_links):,}")
    print(f"Films with IMDb director links: {int(backbone['imdb_director_count'].gt(0).sum()):,}")
    print(f"Films with IMDb writer links: {int(backbone['imdb_writer_count'].gt(0).sum()):,}")
    print(f"Films with principal cast links: {int(backbone['imdb_principal_cast_count'].gt(0).sum()):,}")
    print(f"Primary genre missing rows: {int(backbone['genre_primary_rt'].eq('<missing>').sum()):,}")
    print(f"Runtime primary missing rows: {int(backbone['runtime_minutes_primary'].isna().sum()):,}")
    print("Target score columns in metadata backbone: 0")
    print("Box-office fields in metadata backbone: 0")
    print("Streaming-release-date fields in metadata backbone: 0")
    print("Final thesis population claimed: NO — Phase 0B scope remains provisional")


if __name__ == "__main__":
    main()
