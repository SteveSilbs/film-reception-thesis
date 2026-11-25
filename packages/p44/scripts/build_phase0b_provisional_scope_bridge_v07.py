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
    build_phase0b_v07_working_identity,
    classify_phase0b_v07_feature_scope,
    imdb_basics_metadata_for_ids_chunk,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return cfg.get("phase0b", {}).get("provisional_scope_v07", {})


def main() -> None:
    v05_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v05.csv.gz"
    triage_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_triage_v05.csv"
    candidate_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_candidates_v05.csv"
    adjudication_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_adjudication_v06.csv"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    for path in (v05_path, triage_path, candidate_path, basics_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = _cfg()
    v05 = pd.read_csv(v05_path, low_memory=False)
    triage = pd.read_csv(triage_path, low_memory=False)
    candidates = pd.read_csv(candidate_path, low_memory=False)
    adjudication = None
    expected = None
    if adjudication_path.is_file():
        adjudication = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)
        expected = build_phase0b_v06_adjudication_sheet(
            v05,
            triage,
            candidates,
            top_n=int(cfg.get("manual_candidate_top_n", 3)),
            batch_size=int(cfg.get("review_batch_size", 100)),
            expected_unresolved_rows=int(cfg.get("expected_v05_unresolved_rows", 1589)),
        )

    working, identity_summary = build_phase0b_v07_working_identity(
        v05,
        adjudication=adjudication,
        expected_sheet=expected,
        candidate_sheet=candidates if adjudication is not None else None,
    )
    ids = set(working["phase0b_v07_working_imdb_id"].dropna().astype(str))
    chunks: list[pd.DataFrame] = []
    usecols = [
        "tconst", "titleType", "primaryTitle", "originalTitle", "startYear",
        "runtimeMinutes", "genres",
    ]
    chunksize = int(cfg.get("imdb_basics_chunksize", 500_000))
    for chunk in pd.read_csv(
        basics_path,
        sep="\t",
        compression="gzip",
        dtype=str,
        na_values="\\N",
        keep_default_na=True,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        got = imdb_basics_metadata_for_ids_chunk(ids, chunk)
        if not got.empty:
            chunks.append(got)
    metadata = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=[
        "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
    ])
    metadata = metadata.drop_duplicates("imdb_id")
    feature, feature_summary = classify_phase0b_v07_feature_scope(
        working,
        metadata,
        feature_minutes=int(cfg.get("feature_length_minutes_boundary", 40)),
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    working_path = interim / "phase0b_working_identity_v07.csv.gz"
    metadata_path = interim / "phase0b_working_imdb_basics_v07.csv.gz"
    feature_path = interim / "phase0b_working_feature_scope_v07.csv.gz"
    write_gzip_csv_deterministic(working, working_path)
    write_gzip_csv_deterministic(metadata, metadata_path)
    write_gzip_csv_deterministic(feature, feature_path)

    summary = {
        "phase": "0B_provisional_scope_bridge_v0.7",
        "identity": identity_summary,
        "feature": feature_summary,
        "input_hashes": {
            "v05_resolution_sha256": sha256_file(v05_path),
            "imdb_title_basics_sha256": sha256_file(basics_path),
            "v06_adjudication_sha256": sha256_file(adjudication_path) if adjudication_path.is_file() else None,
        },
        "output_hashes": {
            "working_identity_sha256": sha256_file(working_path),
            "working_imdb_basics_sha256": sha256_file(metadata_path),
            "working_feature_scope_sha256": sha256_file(feature_path),
        },
        "scope_is_final": False,
        "manual_review_may_continue": True,
        "target_scores_used": False,
    }
    write_json_deterministic(summary, reports / "phase0b_provisional_scope_bridge_summary_v07.json")

    print("PASS — Phase 0B provisional identity/feature bridge v0.7 complete.")
    print(f"Seed films: {len(working):,}")
    print(f"Working IMDb IDs available now: {identity_summary['working_imdb_ids_populated']:,}")
    print(f"Completed manual accepts incorporated: {identity_summary['completed_manual_accepts_incorporated']:,}")
    print(f"Identity pending/unresolved for later: {identity_summary['identity_rows_pending_or_unresolved']:,}")
    print(f"Provisionally feature-usable: {feature_summary['feature_usable_provisionally']:,}")
    print("No final thesis exclusions have been made.")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
