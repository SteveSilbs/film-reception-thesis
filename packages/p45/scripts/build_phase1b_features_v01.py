from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase1a import assert_phase1a_v01_target_free_columns
from dmc_thesis.phase1b import (
    PHASE1B_V01_EXPECTED_ROWS,
    build_phase1b_core_predictor_matrix_v01,
    build_phase1b_feature_candidates_v01,
    build_phase1b_v01_reports,
    build_predictor_eligibility_registry_v01,
    phase1b_v01_summary,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
    write_output_hash_manifest,
    write_parquet_deterministic,
)


def _cfg() -> tuple[dict, dict]:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    phase1b = cfg.get("phase1b", {}).get("feature_engineering_v01", {})
    repro = cfg.get("reproducibility", {})
    return phase1b, repro


def _manifest_record(manifest_path: Path, relative_path: str) -> dict:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {str(r["path"]): r for r in payload.get("files", [])}
    if relative_path not in records:
        raise ValueError(
            f"Phase 1A output manifest does not contain required handoff artifact: {relative_path}"
        )
    return records[relative_path]


def _assert_manifest_input(manifest_path: Path, relative_path: str) -> None:
    rec = _manifest_record(manifest_path, relative_path)
    path = ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    observed_hash = sha256_file(path)
    observed_size = path.stat().st_size
    if observed_hash != rec["sha256"] or observed_size != rec["bytes"]:
        raise ValueError(
            f"Phase 1B input integrity mismatch for {relative_path}: "
            f"expected sha256={rec['sha256']} bytes={rec['bytes']}; "
            f"observed sha256={observed_hash} bytes={observed_size}. "
            "Rebuild/verify Phase 1A v0.1 before proceeding."
        )


def main() -> None:
    cfg, repro = _cfg()
    backbone_rel = cfg.get(
        "input_metadata_backbone", "data/processed/phase1a_metadata_backbone_v01.parquet"
    )
    links_rel = cfg.get(
        "input_person_links", "data/processed/phase1a_imdb_person_links_v01.parquet"
    )
    manifest_rel = cfg.get(
        "phase1a_output_hash_manifest", "reports/phase1a/phase1a_v01_output_hashes.json"
    )
    backbone_path = ROOT / backbone_rel
    links_path = ROOT / links_rel
    manifest_path = ROOT / manifest_rel

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Phase 1A v0.1 must be built and verified before Phase 1B."
        )
    _assert_manifest_input(manifest_path, backbone_rel)
    _assert_manifest_input(manifest_path, links_rel)

    backbone = pd.read_parquet(backbone_path)
    person_links = pd.read_parquet(links_path)
    expected_rows = int(cfg.get("expected_film_rows", PHASE1B_V01_EXPECTED_ROWS))
    if len(backbone) != expected_rows:
        raise ValueError(
            f"Phase 1B v0.1.1 expected {expected_rows:,} Phase 1A rows; observed {len(backbone):,}. "
            "If Phase 0B/1A was intentionally rebuilt, create a documented new Phase 1B rebuild."
        )
    if backbone["film_id"].nunique() != expected_rows:
        raise ValueError("Phase 1B v0.1.1 Phase 1A handoff is not one row per unique film_id")
    assert_phase1a_v01_target_free_columns(backbone.columns)

    candidates = build_phase1b_feature_candidates_v01(backbone, person_links)
    registry = build_predictor_eligibility_registry_v01(candidates)
    core = build_phase1b_core_predictor_matrix_v01(candidates, registry)
    reports = build_phase1b_v01_reports(candidates, core, registry)
    summary = phase1b_v01_summary(candidates, core, registry, reports)

    processed = ROOT / "data" / "processed"
    report_dir = ROOT / "reports" / "phase1b"
    processed.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    outputs_cfg = cfg.get("outputs", {})
    candidate_parquet = ROOT / outputs_cfg.get(
        "feature_candidates_parquet", "data/processed/phase1b_feature_candidates_v01.parquet"
    )
    candidate_csv = ROOT / outputs_cfg.get(
        "feature_candidates_csv_gz", "data/processed/phase1b_feature_candidates_v01.csv.gz"
    )
    core_parquet = ROOT / outputs_cfg.get(
        "core_predictor_matrix_parquet", "data/processed/phase1b_core_predictor_matrix_v01.parquet"
    )
    core_csv = ROOT / outputs_cfg.get(
        "core_predictor_matrix_csv_gz", "data/processed/phase1b_core_predictor_matrix_v01.csv.gz"
    )

    pyarrow_version = repro.get("pyarrow_version")
    write_parquet_deterministic(candidates, candidate_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(candidates, candidate_csv)
    write_parquet_deterministic(core, core_parquet, pyarrow_version=pyarrow_version)
    write_gzip_csv_deterministic(core, core_csv)

    report_files = {
        "predictor_eligibility_registry": "phase1b_v01_predictor_eligibility_registry.csv",
        "feature_missingness": "phase1b_v01_feature_missingness.csv",
        "core_feature_missingness": "phase1b_v01_core_feature_missingness.csv",
        "feature_tier_summary": "phase1b_v01_feature_tier_summary.csv",
        "genre_feature_prevalence": "phase1b_v01_genre_feature_prevalence.csv",
        "rating_content_feature_prevalence": "phase1b_v01_rating_content_feature_prevalence.csv",
        "language_base_levels": "phase1b_v01_language_base_levels.csv",
        "mpa_rating_group_levels": "phase1b_v01_mpa_rating_group_levels.csv",
        "release_pattern_levels": "phase1b_v01_release_pattern_levels.csv",
        "career_history_coverage": "phase1b_v01_career_history_coverage.csv",
    }
    report_paths: list[Path] = []
    for key, filename in report_files.items():
        path = report_dir / filename
        write_csv_deterministic(reports[key], path)
        report_paths.append(path)

    summary["input_hashes"] = {
        "phase1a_metadata_backbone_v01_parquet_sha256": sha256_file(backbone_path),
        "phase1a_imdb_person_links_v01_parquet_sha256": sha256_file(links_path),
        "phase1a_v01_output_hash_manifest_sha256": sha256_file(manifest_path),
    }
    summary["outputs"] = {
        "feature_candidates": candidate_parquet.relative_to(ROOT).as_posix(),
        "core_predictor_matrix": core_parquet.relative_to(ROOT).as_posix(),
        "predictor_eligibility_registry": (report_dir / report_files["predictor_eligibility_registry"]).relative_to(ROOT).as_posix(),
    }
    summary_path = report_dir / "phase1b_v01_summary.json"
    write_json_deterministic(summary, summary_path)

    outputs = [
        candidate_parquet,
        candidate_csv,
        core_parquet,
        core_csv,
        *report_paths,
        summary_path,
    ]
    manifest_out = ROOT / outputs_cfg.get(
        "output_hash_manifest", "reports/phase1b/phase1b_v01_output_hashes.json"
    )
    write_output_hash_manifest(outputs, manifest_out, relative_to=ROOT)

    core_predictor_count = int(registry["modeling_status"].eq("core_predictor").sum())
    secondary_count = int(registry["modeling_status"].eq("secondary_predictor").sum())
    genre_count = len([c for c in candidates.columns if c.startswith("genre_") and c != "genre_count"])
    content_count = len([c for c in candidates.columns if c.startswith("rating_content_")])

    print("PASS — Phase 1B v0.1.1 feature engineering & predictor eligibility review complete.")
    print(f"Phase 1A film rows preserved: {len(candidates):,}")
    print(f"Unique effective IMDb IDs preserved: {candidates['imdb_id'].nunique():,}")
    print(f"Core predictor features approved: {core_predictor_count:,}")
    print(f"Secondary predictor features approved: {secondary_count:,}")
    print(f"Multi-label genre indicators created: {genre_count:,}")
    print(f"Rating-content lexical indicators created: {content_count:,}")
    print("Career-history definition: corpus-relative same-role films with strictly earlier U.S. release dates only")
    print("Global target/future-informed distributor grouping performed: NO")
    print("Target score columns used: 0")
    print("Box-office fields used: 0")
    print("Streaming-release-date fields used: 0")
    print("Award-outcome fields used: 0")
    print("Phase 0B scope rows reclassified: 0")
    print("Final thesis population claimed: NO — scope remains provisional")


if __name__ == "__main__":
    main()
