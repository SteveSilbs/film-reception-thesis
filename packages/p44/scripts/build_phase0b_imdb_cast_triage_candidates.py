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
    aggregate_imdb_principal_cast,
    annotate_phase0b_v04_crew_evidence,
    annotate_phase0b_v05_context,
    imdb_basics_for_v05_candidates,
    imdb_person_names_for_ids_chunk,
    imdb_principal_cast_rows_for_chunk,
    residual_writer_title_links_for_chunk,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))


def _identity_from_phase0(path: Path) -> pd.DataFrame:
    # Deliberately identity/context-only. Outcome columns never enter record linkage.
    return pd.read_parquet(path, columns=["film_id", "writer_raw", "genres_raw"])


def main() -> None:
    v04_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v04.csv.gz"
    ranked_v04_path = ROOT / "data" / "interim" / "phase0b_imdb_crew_ranked_candidates_v04.csv.gz"
    name_matches_path = ROOT / "data" / "interim" / "phase0b_imdb_name_matches_v04.csv.gz"
    phase0_path = ROOT / "data" / "processed" / "phase0_rt_candidate_cohort.parquet"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    crew_path = ROOT / "data" / "raw" / "imdb" / "title.crew.tsv.gz"
    names_path = ROOT / "data" / "raw" / "imdb" / "name.basics.tsv.gz"
    principals_path = ROOT / "data" / "raw" / "imdb" / "title.principals.tsv.gz"
    for path, instruction in [
        (v04_path, "Run scripts/resolve_phase0b_imdb_crew_residual.py first."),
        (ranked_v04_path, "Run scripts/resolve_phase0b_imdb_crew_residual.py first."),
        (name_matches_path, "Run scripts/build_phase0b_imdb_crew_residual_candidates.py first."),
        (phase0_path, "Keep the canonical Phase 0 Parquet in data/processed/."),
        (basics_path, "Keep IMDb title.basics in data/raw/imdb/."),
        (crew_path, "Complete Phase 0B v0.4 first."),
        (names_path, "Complete Phase 0B v0.4 first."),
        (principals_path, "Run scripts/download_phase0b_imdb_principals.py first."),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {instruction}")

    cfg = _cfg().get("phase0b", {}).get("cast_triage_v05", {})
    crew_chunksize = int(cfg.get("crew_chunksize", 500_000))
    basics_chunksize = int(cfg.get("basics_chunksize", 500_000))
    principals_chunksize = int(cfg.get("principals_chunksize", 500_000))
    names_chunksize = int(cfg.get("names_chunksize", 500_000))
    residual_year_tolerance = int(cfg.get("residual_year_tolerance", 3))
    top_cast_n = int(cfg.get("top_cast_n", 6))
    max_principal_ordering = int(cfg.get("max_principal_ordering", 10))
    severe_runtime_conflict_minutes = int(
        cfg.get("resolution", {}).get("severe_runtime_conflict_minutes", 20)
    )

    v04 = pd.read_csv(v04_path, low_memory=False)
    ranked_v04 = pd.read_csv(ranked_v04_path, low_memory=False)
    name_matches = pd.read_csv(name_matches_path, low_memory=False)
    identity = _identity_from_phase0(phase0_path)

    unresolved = v04.loc[v04["accepted_imdb_id"].isna()].copy()
    unresolved = unresolved.merge(identity, on="film_id", how="left", validate="one_to_one")
    unresolved_ids = set(unresolved["film_id"].astype(str))
    existing = ranked_v04.loc[ranked_v04["film_id"].astype(str).isin(unresolved_ids)].copy()

    # Restore RT writer/genre context if the ranked candidate table did not carry it.
    for col in ["writer_raw", "genres_raw"]:
        if col in existing.columns:
            existing = existing.drop(columns=[col])
    existing = existing.merge(
        unresolved[["film_id", "writer_raw", "genres_raw"]],
        on="film_id",
        how="left",
        validate="many_to_one",
    )
    existing["phase0b_v05_candidate_origin"] = "existing_v04_candidate"

    residual_seed = unresolved.loc[
        unresolved["phase0b_v04_resolution_status"].eq("unmatched_after_residual_recovery")
    ].copy()
    residual_name_matches = name_matches.loc[
        name_matches["film_id"].astype(str).isin(set(residual_seed["film_id"].astype(str)))
    ].copy()

    # Writer-based residual candidate retrieval. Candidate retrieval only at this stage.
    writer_pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        crew_path,
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "directors", "writers"],
        chunksize=crew_chunksize,
        low_memory=False,
    ):
        piece = residual_writer_title_links_for_chunk(residual_seed, residual_name_matches, chunk)
        if not piece.empty:
            writer_pieces.append(piece)
    writer_links = (
        pd.concat(writer_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if writer_pieces else pd.DataFrame(columns=["film_id", "imdb_id"])
    )
    if not writer_links.empty:
        seed_cols = [
            "film_id", "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
            "genres_raw", "phase0_manual_review_required",
        ]
        writer_links = writer_links.merge(
            residual_seed[seed_cols], on="film_id", how="left", validate="many_to_one"
        )

    residual_meta_pieces: list[pd.DataFrame] = []
    if not writer_links.empty:
        for chunk in pd.read_csv(
            basics_path,
            sep="\t",
            na_values="\\N",
            usecols=[
                "tconst", "titleType", "primaryTitle", "originalTitle",
                "startYear", "runtimeMinutes", "genres",
            ],
            chunksize=basics_chunksize,
            low_memory=False,
        ):
            piece = imdb_basics_for_v05_candidates(
                writer_links, chunk, year_tolerance=residual_year_tolerance
            )
            if not piece.empty:
                residual_meta_pieces.append(piece)
    residual = (
        pd.concat(residual_meta_pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        if residual_meta_pieces else pd.DataFrame()
    )

    # Attach IMDb genres to existing v0.4 candidates for reviewer context.
    existing_ids = set(existing["imdb_id"].dropna().astype(str)) if not existing.empty else set()
    genre_pieces: list[pd.DataFrame] = []
    if existing_ids:
        for chunk in pd.read_csv(
            basics_path,
            sep="\t",
            na_values="\\N",
            usecols=["tconst", "genres"],
            chunksize=basics_chunksize,
            low_memory=False,
        ):
            piece = chunk.loc[chunk["tconst"].astype(str).isin(existing_ids), ["tconst", "genres"]].copy()
            if not piece.empty:
                genre_pieces.append(piece.rename(columns={"tconst": "imdb_id", "genres": "imdb_genres"}))
    genres = (
        pd.concat(genre_pieces, ignore_index=True).drop_duplicates("imdb_id")
        if genre_pieces else pd.DataFrame(columns=["imdb_id", "imdb_genres"])
    )
    if "imdb_genres" in existing.columns:
        existing = existing.drop(columns=["imdb_genres"])
    existing = existing.merge(genres, on="imdb_id", how="left", validate="many_to_one")

    if residual.empty:
        combined = existing.copy()
    elif existing.empty:
        combined = residual.copy()
    else:
        all_cols = sorted(set(existing.columns) | set(residual.columns))
        combined = pd.concat(
            [existing.reindex(columns=all_cols), residual.reindex(columns=all_cols)],
            ignore_index=True,
        )
    combined = combined.drop_duplicates(["film_id", "imdb_id"]).reset_index(drop=True)

    # Recompute v0.4 identity evidence consistently for existing + writer-recovered candidates.
    combined = annotate_phase0b_v04_crew_evidence(
        combined,
        name_matches,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )

    candidate_imdb_ids = set(combined["imdb_id"].dropna().astype(str))
    principal_pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        principals_path,
        sep="\t",
        na_values="\\N",
        usecols=["tconst", "ordering", "nconst", "category"],
        chunksize=principals_chunksize,
        low_memory=False,
    ):
        piece = imdb_principal_cast_rows_for_chunk(
            candidate_imdb_ids,
            chunk,
            max_ordering=max_principal_ordering,
        )
        if not piece.empty:
            principal_pieces.append(piece)
    principals = (
        pd.concat(principal_pieces, ignore_index=True).drop_duplicates()
        if principal_pieces else pd.DataFrame(columns=["imdb_id", "ordering", "imdb_person_id", "category"])
    )

    person_ids = set(principals["imdb_person_id"].dropna().astype(str)) if not principals.empty else set()
    person_name_pieces: list[pd.DataFrame] = []
    if person_ids:
        for chunk in pd.read_csv(
            names_path,
            sep="\t",
            na_values="\\N",
            usecols=["nconst", "primaryName"],
            chunksize=names_chunksize,
            low_memory=False,
        ):
            piece = imdb_person_names_for_ids_chunk(person_ids, chunk)
            if not piece.empty:
                person_name_pieces.append(piece)
    person_names = (
        pd.concat(person_name_pieces, ignore_index=True).drop_duplicates("imdb_person_id")
        if person_name_pieces else pd.DataFrame(columns=["imdb_person_id", "imdb_person_name"])
    )
    cast_context = aggregate_imdb_principal_cast(principals, person_names, top_n=top_cast_n)
    annotated = annotate_phase0b_v05_context(combined, cast_context)

    interim = ROOT / "data" / "interim"
    reports = ROOT / "reports" / "phase0b"
    interim.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    principals_out = interim / "phase0b_imdb_principal_cast_context_v05.csv.gz"
    candidates_out = interim / "phase0b_imdb_cast_triage_candidates_v05.csv.gz"
    write_gzip_csv_deterministic(cast_context, principals_out)
    write_gzip_csv_deterministic(annotated, candidates_out)

    summary = {
        "phase": "0B_v0.5_cast_context_candidate_build",
        "v04_unresolved_films": int(len(unresolved)),
        "v04_manual_review_films": int(unresolved["phase0b_v04_resolution_status"].ne("unmatched_after_residual_recovery").sum()),
        "v04_unmatched_films": int(len(residual_seed)),
        "existing_v04_candidate_rows": int(len(existing)),
        "residual_writer_recovered_links_before_basics_filter": int(len(writer_links)),
        "combined_v05_candidate_rows": int(len(annotated)),
        "films_with_v05_candidates": int(annotated["film_id"].nunique()) if not annotated.empty else 0,
        "imdb_candidates_with_cast_context": int(cast_context["imdb_id"].nunique()) if not cast_context.empty else 0,
        "rt_cast_field_available": False,
        "cast_role": "reviewer_context_only_not_auto_match_evidence",
        "target_scores_used": False,
        "input_hashes": {
            "v04_resolution_sha256": sha256_file(v04_path),
            "v04_ranked_candidates_sha256": sha256_file(ranked_v04_path),
            "v04_name_matches_sha256": sha256_file(name_matches_path),
            "phase0_parquet_sha256": sha256_file(phase0_path),
            "title_basics_sha256": sha256_file(basics_path),
            "title_crew_sha256": sha256_file(crew_path),
            "name_basics_sha256": sha256_file(names_path),
            "title_principals_sha256": sha256_file(principals_path),
        },
        "output_hashes": {
            "cast_context_sha256": sha256_file(principals_out),
            "candidate_table_sha256": sha256_file(candidates_out),
        },
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_cast_candidate_build_summary_v05.json")

    print("PASS — Phase 0B cast-context candidate build / writer residual recovery v0.5 complete.")
    print(f"v0.4 unresolved films entering v0.5: {summary['v04_unresolved_films']:,}")
    print(f"Existing v0.4 candidate rows: {summary['existing_v04_candidate_rows']:,}")
    print(f"Residual writer-recovered title links: {summary['residual_writer_recovered_links_before_basics_filter']:,}")
    print(f"Combined v0.5 candidate rows: {summary['combined_v05_candidate_rows']:,}")
    print(f"Films with v0.5 candidates: {summary['films_with_v05_candidates']:,}")
    print(f"IMDb candidates with cast context: {summary['imdb_candidates_with_cast_context']:,}")
    print("RT cast field available: 0 — cast is reviewer context only.")
    print("Target scores used: 0")


if __name__ == "__main__":
    main()
