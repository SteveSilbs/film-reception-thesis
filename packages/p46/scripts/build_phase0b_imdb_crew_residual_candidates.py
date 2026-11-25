from __future__ import annotations

from pathlib import Path
import re
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import (
    annotate_phase0b_v04_crew_evidence,
    build_phase0b_v04_unresolved_seed,
    build_rt_person_lookup,
    imdb_basics_for_v04_candidates,
    imdb_crew_rows_for_chunk,
    imdb_name_matches_for_chunk,
    residual_director_title_links_for_chunk,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))


def _identity_from_phase0(path: Path) -> pd.DataFrame:
    # Deliberately select identity-only fields. Outcome columns never enter v0.4 linkage.
    return pd.read_parquet(path, columns=["film_id", "writer_raw"])


def main() -> None:
    v03_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v03.csv.gz"
    ranked_v03_path = ROOT / "data" / "interim" / "phase0b_imdb_second_pass_ranked_candidates.csv.gz"
    phase0_path = ROOT / "data" / "processed" / "phase0_rt_candidate_cohort.parquet"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    crew_path = ROOT / "data" / "raw" / "imdb" / "title.crew.tsv.gz"
    names_path = ROOT / "data" / "raw" / "imdb" / "name.basics.tsv.gz"
    for path, instruction in [
        (v03_path, "Run scripts/resolve_phase0b_imdb_second_pass.py first."),
        (ranked_v03_path, "Run scripts/resolve_phase0b_imdb_second_pass.py first."),
        (phase0_path, "Keep the canonical Phase 0 Parquet in data/processed/."),
        (basics_path, "Keep the Phase 0B IMDb title.basics snapshot in data/raw/imdb/."),
        (crew_path, "Run scripts/download_phase0b_imdb_crew_names.py first."),
        (names_path, "Run scripts/download_phase0b_imdb_crew_names.py first."),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {instruction}")

    cfg = _cfg().get("phase0b", {}).get("crew_residual_v04", {})
    names_chunksize = int(cfg.get("names_chunksize", 500_000))
    crew_chunksize = int(cfg.get("crew_chunksize", 500_000))
    basics_chunksize = int(cfg.get("basics_chunksize", 500_000))
    residual_year_tolerance = int(cfg.get("residual_year_tolerance", 3))
    severe_runtime_conflict_minutes = int(cfg.get("resolution", {}).get("severe_runtime_conflict_minutes", 20))

    v03 = pd.read_csv(v03_path, low_memory=False)
    ranked_v03 = pd.read_csv(ranked_v03_path, low_memory=False)
    phase0_identity = _identity_from_phase0(phase0_path)
    unresolved = build_phase0b_v04_unresolved_seed(v03, phase0_identity)
    rt_people = build_rt_person_lookup(unresolved)

    # Pass 1 over name.basics: map exact RT crew names to IMDb person IDs.
    name_pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        names_path,
        sep="\t",
        na_values="\\N",
        usecols=["nconst", "primaryName"],
        chunksize=names_chunksize,
        low_memory=False,
    ):
        piece = imdb_name_matches_for_chunk(rt_people, chunk)
        if not piece.empty:
            name_pieces.append(piece)
    name_matches = (
        pd.concat(name_pieces, ignore_index=True).drop_duplicates()
        if name_pieces
        else pd.DataFrame(columns=[
            "film_id", "phase0b_v04_rt_person_role", "phase0b_v04_rt_person_normalized",
            "imdb_person_id", "imdb_person_name", "phase0b_v04_name_candidate_count",
            "phase0b_v04_name_mapping_unambiguous",
        ])
    )

    unresolved_ids = set(unresolved["film_id"].astype(str))
    existing_v03 = ranked_v03.loc[ranked_v03["film_id"].astype(str).isin(unresolved_ids)].copy()
    existing_ids = set(existing_v03["imdb_id"].dropna().astype(str))
    residual_seed = unresolved.loc[
        unresolved["phase0b_v03_resolution_status"].eq("unmatched_after_second_pass")
    ].copy()

    # Pass over title.crew: extract existing candidate crew and recover new title IDs
    # through exact RT-director -> IMDb nconst mappings for the residual unmatched pool.
    existing_crew_pieces: list[pd.DataFrame] = []
    residual_link_pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        crew_path,
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "directors", "writers"],
        chunksize=crew_chunksize,
        low_memory=False,
    ):
        existing_piece = imdb_crew_rows_for_chunk(existing_ids, chunk)
        if not existing_piece.empty:
            existing_crew_pieces.append(existing_piece)
        residual_piece = residual_director_title_links_for_chunk(residual_seed, name_matches, chunk)
        if not residual_piece.empty:
            residual_link_pieces.append(residual_piece)

    existing_crew = (
        pd.concat(existing_crew_pieces, ignore_index=True).drop_duplicates("imdb_id")
        if existing_crew_pieces else pd.DataFrame(columns=["imdb_id", "imdb_directors", "imdb_writers"])
    )
    residual_links_raw = (
        pd.concat(residual_link_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if residual_link_pieces else pd.DataFrame(columns=["film_id", "imdb_id"])
    )

    # Existing unresolved v0.3 candidates retain their prior identity evidence and
    # receive title.crew rows.  No target/outcome columns are present in ranked_v03.
    existing = existing_v03.merge(existing_crew, on="imdb_id", how="left", validate="many_to_one")
    existing["phase0b_v04_candidate_origin"] = "existing_v03_candidate"

    # Attach RT seed fields to residual director-based links, then add basics metadata.
    seed_cols = [
        "film_id", "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
        "phase0_manual_review_required", "phase0b_v03_resolution_status",
    ]
    residual_links = residual_links_raw.merge(
        residual_seed[seed_cols], on="film_id", how="left", validate="many_to_one"
    ) if not residual_links_raw.empty else pd.DataFrame(columns=["film_id", "imdb_id"])

    residual_meta_pieces: list[pd.DataFrame] = []
    if not residual_links.empty:
        for chunk in pd.read_csv(
            basics_path,
            sep="\t",
            na_values="\\N",
            usecols=["tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"],
            chunksize=basics_chunksize,
            low_memory=False,
        ):
            piece = imdb_basics_for_v04_candidates(
                residual_links, chunk, residual_year_tolerance=residual_year_tolerance
            )
            if not piece.empty:
                residual_meta_pieces.append(piece)
    residual = (
        pd.concat(residual_meta_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if residual_meta_pieces else pd.DataFrame()
    )

    # Existing candidate columns already use v0.3 names; normalize to v0.4 common schema.
    common_existing = existing.copy()
    rename = {
        "phase0b_v03_proposed_imdb_primary_title": "imdb_primary_title",
        "phase0b_v03_proposed_imdb_original_title": "imdb_original_title",
        "phase0b_v03_proposed_imdb_start_year": "imdb_start_year",
        "phase0b_v03_proposed_imdb_runtime_minutes": "imdb_runtime_minutes",
    }
    for src, dst in rename.items():
        if dst not in common_existing.columns and src in common_existing.columns:
            common_existing[dst] = common_existing[src]
    # Ranked v0.3 candidates ordinarily already contain these common columns.
    for col in ["imdb_primary_title", "imdb_original_title", "imdb_start_year", "imdb_runtime_minutes"]:
        if col not in common_existing.columns:
            common_existing[col] = pd.NA

    if residual.empty:
        combined = common_existing.copy()
    elif common_existing.empty:
        combined = residual.copy()
    else:
        all_cols = sorted(set(common_existing.columns) | set(residual.columns))
        combined = pd.concat(
            [common_existing.reindex(columns=all_cols), residual.reindex(columns=all_cols)],
            ignore_index=True,
        )
    combined = combined.drop_duplicates(["film_id", "imdb_id"]).reset_index(drop=True)
    annotated = annotate_phase0b_v04_crew_evidence(
        combined,
        name_matches,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    people_path = interim / "phase0b_rt_crew_person_lookup_v04.csv.gz"
    names_match_path = interim / "phase0b_imdb_name_matches_v04.csv.gz"
    candidate_path = interim / "phase0b_imdb_crew_residual_candidates_v04.csv.gz"
    write_gzip_csv_deterministic(rt_people, people_path)
    write_gzip_csv_deterministic(name_matches, names_match_path)
    write_gzip_csv_deterministic(annotated, candidate_path)

    summary = {
        "phase": "0B_v0.4_crew_candidate_build",
        "v03_unresolved_films": int(len(unresolved)),
        "v03_manual_review_films": int(unresolved["phase0b_v03_resolution_status"].ne("unmatched_after_second_pass").sum()),
        "v03_unmatched_films": int(len(residual_seed)),
        "rt_person_identity_rows": int(len(rt_people)),
        "exact_rt_name_to_imdb_person_links": int(len(name_matches)),
        "existing_v03_candidate_rows_entering_crew_pass": int(len(existing_v03)),
        "residual_director_recovered_title_links_before_basics_filter": int(len(residual_links_raw)),
        "combined_v04_candidate_rows": int(len(annotated)),
        "films_with_v04_candidates": int(annotated["film_id"].nunique()) if not annotated.empty else 0,
        "target_scores_used": False,
        "input_hashes": {
            "v03_resolution_sha256": sha256_file(v03_path),
            "v03_ranked_candidates_sha256": sha256_file(ranked_v03_path),
            "phase0_parquet_sha256": sha256_file(phase0_path),
            "title_basics_sha256": sha256_file(basics_path),
            "title_crew_sha256": sha256_file(crew_path),
            "name_basics_sha256": sha256_file(names_path),
        },
        "output_hashes": {
            "rt_person_lookup_sha256": sha256_file(people_path),
            "name_matches_sha256": sha256_file(names_match_path),
            "v04_candidates_sha256": sha256_file(candidate_path),
        },
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_crew_candidate_build_summary_v04.json")
    print("PASS — Phase 0B crew-assisted candidate build / residual recovery v0.4 complete.")
    print(f"v0.3 unresolved films entering v0.4: {summary['v03_unresolved_films']:,}")
    print(f"Existing v0.3 candidate rows enriched with crew: {summary['existing_v03_candidate_rows_entering_crew_pass']:,}")
    print(f"Residual director-recovered title links: {summary['residual_director_recovered_title_links_before_basics_filter']:,}")
    print(f"Combined v0.4 candidate rows: {summary['combined_v04_candidate_rows']:,}")
    print(f"Films with v0.4 candidates: {summary['films_with_v04_candidates']:,}")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
