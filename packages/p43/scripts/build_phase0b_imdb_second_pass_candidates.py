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
    aggregate_imdb_aka_evidence,
    build_phase0b_v03_unresolved_seed,
    combine_phase0b_v03_candidates,
    imdb_aka_evidence_for_chunk,
    imdb_basics_metadata_for_aka_candidates,
    imdb_relaxed_basics_candidates_for_chunk,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))


def main() -> None:
    resolution_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution.csv.gz"
    v02_candidates_path = ROOT / "data" / "interim" / "phase0b_imdb_basics_candidates.csv.gz"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    akas_path = ROOT / "data" / "raw" / "imdb" / "title.akas.tsv.gz"
    for path, instruction in [
        (resolution_path, "Run scripts/resolve_phase0b_imdb_matches.py first."),
        (v02_candidates_path, "Run scripts/build_phase0b_imdb_basics_candidates.py first."),
        (basics_path, "Keep the downloaded IMDb title.basics snapshot in data/raw/imdb/."),
        (akas_path, "Run scripts/download_phase0b_imdb_akas.py first."),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {instruction}")

    config = _cfg()
    second = config.get("phase0b", {}).get("second_pass", {})
    year_tolerance = int(second.get("candidate_year_tolerance", 2))
    aka_chunksize = int(second.get("aka_chunksize", 1_000_000))
    basics_chunksize = int(second.get("basics_chunksize", 500_000))

    v02_resolution = pd.read_csv(resolution_path, low_memory=False)
    v02_candidates = pd.read_csv(v02_candidates_path, low_memory=False)
    unresolved_seed = build_phase0b_v03_unresolved_seed(v02_resolution)

    aka_pieces: list[pd.DataFrame] = []
    aka_usecols = [
        "titleId",
        "ordering",
        "title",
        "region",
        "language",
        "types",
        "attributes",
        "isOriginalTitle",
    ]
    for chunk in pd.read_csv(
        akas_path,
        sep="\t",
        na_values="\\N",
        usecols=aka_usecols,
        chunksize=aka_chunksize,
        low_memory=False,
    ):
        piece = imdb_aka_evidence_for_chunk(unresolved_seed, chunk)
        if not piece.empty:
            aka_pieces.append(piece)

    if aka_pieces:
        aka_rows = pd.concat(aka_pieces, ignore_index=True).drop_duplicates()
        aka_rows = aka_rows.sort_values(
            ["film_id", "imdb_id", "phase0b_v03_aka_exact_full", "phase0b_v03_aka_us_region", "phase0b_v03_matched_aka_title"],
            ascending=[True, True, False, False, True],
            kind="mergesort",
            na_position="last",
        ).reset_index(drop=True)
    else:
        aka_rows = pd.DataFrame(columns=["film_id", "imdb_id"])
    aka_agg = aggregate_imdb_aka_evidence(aka_rows)

    relaxed_pieces: list[pd.DataFrame] = []
    aka_meta_pieces: list[pd.DataFrame] = []
    basics_usecols = ["tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"]
    for chunk in pd.read_csv(
        basics_path,
        sep="\t",
        na_values="\\N",
        usecols=basics_usecols,
        chunksize=basics_chunksize,
        low_memory=False,
    ):
        relaxed = imdb_relaxed_basics_candidates_for_chunk(
            unresolved_seed, chunk, year_tolerance=year_tolerance
        )
        if not relaxed.empty:
            relaxed_pieces.append(relaxed)
        aka_meta = imdb_basics_metadata_for_aka_candidates(
            unresolved_seed, aka_agg, chunk, year_tolerance=year_tolerance
        )
        if not aka_meta.empty:
            aka_meta_pieces.append(aka_meta)

    relaxed_candidates = (
        pd.concat(relaxed_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if relaxed_pieces
        else pd.DataFrame(columns=["film_id", "imdb_id"])
    )
    aka_candidates = (
        pd.concat(aka_meta_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if aka_meta_pieces
        else pd.DataFrame(columns=["film_id", "imdb_id"])
    )

    combined = combine_phase0b_v03_candidates(
        unresolved_seed,
        v02_candidates,
        relaxed_candidates,
        aka_candidates,
    )
    combined = combined.sort_values(["film_id", "imdb_id"], kind="mergesort").reset_index(drop=True)

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    aka_rows_path = interim / "phase0b_imdb_aka_evidence_rows.csv.gz"
    aka_agg_path = interim / "phase0b_imdb_aka_evidence.csv.gz"
    combined_path = interim / "phase0b_imdb_second_pass_candidates.csv.gz"
    write_gzip_csv_deterministic(aka_rows, aka_rows_path)
    write_gzip_csv_deterministic(aka_agg, aka_agg_path)
    write_gzip_csv_deterministic(combined, combined_path)

    counts = combined.groupby("film_id").size() if not combined.empty else pd.Series(dtype="int64")
    summary = {
        "phase": "0B_imdb_second_pass_candidate_generation_v0.3",
        "v02_seed_rows": int(len(v02_resolution)),
        "v02_accepted_rows_frozen": int(v02_resolution["accepted_imdb_id"].notna().sum()),
        "v02_unresolved_rows_entering_second_pass": int(len(unresolved_seed)),
        "aka_raw_matched_evidence_rows": int(len(aka_rows)),
        "aka_film_imdb_evidence_pairs": int(len(aka_agg)),
        "relaxed_basics_candidate_pairs": int(len(relaxed_candidates)),
        "aka_enriched_candidate_pairs_with_movie_year_filter": int(len(aka_candidates)),
        "combined_second_pass_candidate_pairs": int(len(combined)),
        "unresolved_films_with_at_least_one_combined_candidate": int(counts.size),
        "unresolved_films_with_no_combined_candidate": int(len(unresolved_seed) - counts.size),
        "candidate_year_tolerance": year_tolerance,
        "title_type_filter": "movie",
        "target_scores_used": False,
        "auto_acceptance_performed": False,
        "us_aka_is_identity_evidence_not_us_theatrical_evidence": True,
        "input_hashes": {
            "v02_resolution_sha256": sha256_file(resolution_path),
            "v02_basics_candidates_sha256": sha256_file(v02_candidates_path),
            "imdb_title_basics_sha256": sha256_file(basics_path),
            "imdb_title_akas_sha256": sha256_file(akas_path),
        },
        "output_hashes": {
            "aka_evidence_rows_sha256": sha256_file(aka_rows_path),
            "aka_evidence_aggregate_sha256": sha256_file(aka_agg_path),
            "second_pass_candidates_sha256": sha256_file(combined_path),
        },
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_second_pass_candidate_summary.json")
    print("PASS — Phase 0B IMDb second-pass candidate generation v0.3 complete.")
    print(f"v0.2 unresolved films entering second pass: {len(unresolved_seed):,}")
    print(f"AKA evidence film/IMDb pairs: {len(aka_agg):,}")
    print(f"Combined second-pass candidate pairs: {len(combined):,}")
    print(f"Unresolved films with candidates: {counts.size:,}")
    print(f"Still without any candidate: {len(unresolved_seed) - counts.size:,}")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
