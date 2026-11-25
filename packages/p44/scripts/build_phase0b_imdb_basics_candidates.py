from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import imdb_basics_candidates_for_chunk
from dmc_thesis.reproducibility import write_gzip_csv_deterministic, write_json_deterministic, sha256_file


def main() -> None:
    seed_path = ROOT / "data" / "interim" / "phase0b_external_match_seed.csv.gz"
    basics_path = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    if not seed_path.is_file():
        raise FileNotFoundError("Run scripts/run_phase0b_preflight.py first.")
    if not basics_path.is_file():
        raise FileNotFoundError(
            f"Missing {basics_path}. Download the official IMDb Non-Commercial title.basics.tsv.gz snapshot first."
        )

    seed = pd.read_csv(seed_path, low_memory=False)
    pieces = []
    usecols = ["tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"]
    for chunk in pd.read_csv(
        basics_path,
        sep="\t",
        na_values="\\N",
        usecols=usecols,
        chunksize=500_000,
        low_memory=False,
    ):
        piece = imdb_basics_candidates_for_chunk(seed, chunk, year_tolerance=1)
        if not piece.empty:
            pieces.append(piece)

    if pieces:
        candidates = pd.concat(pieces, ignore_index=True).drop_duplicates(["film_id", "imdb_id"])
        candidates = candidates.sort_values(
            ["film_id", "phase0b_imdb_candidate_score", "phase0b_imdb_year_diff", "phase0b_imdb_runtime_diff", "imdb_id"],
            ascending=[True, False, True, True, True],
            na_position="last",
        ).reset_index(drop=True)
    else:
        candidates = pd.DataFrame(columns=["film_id", "imdb_id"])

    out_path = ROOT / "data" / "interim" / "phase0b_imdb_basics_candidates.csv.gz"
    write_gzip_csv_deterministic(candidates, out_path)
    counts = candidates.groupby("film_id").size() if not candidates.empty else pd.Series(dtype="int64")
    summary = {
        "imdb_basics_sha256": sha256_file(basics_path),
        "phase0b_seed_rows": int(len(seed)),
        "candidate_rows": int(len(candidates)),
        "films_with_at_least_one_candidate": int(counts.size),
        "films_with_exactly_one_candidate": int((counts == 1).sum()),
        "films_with_multiple_candidates": int((counts > 1).sum()),
        "films_with_no_basics_candidate": int(len(seed) - counts.size),
        "title_type_filter": "movie",
        "year_tolerance": 1,
        "target_scores_used": False,
        "auto_acceptance_performed": False,
    }
    write_json_deterministic(summary, ROOT / "reports" / "phase0b" / "phase0b_imdb_basics_candidate_summary.json")
    print("PASS — IMDb title.basics candidate generation complete.")
    for key, value in summary.items():
        if isinstance(value, int):
            print(f"{key}: {value:,}")


if __name__ == "__main__":
    main()
