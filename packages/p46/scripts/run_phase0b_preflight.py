from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.config import get_project_config
from dmc_thesis.phase0b import (
    add_phase0b_screening_columns,
    assert_phase0b_input_contract,
    build_phase0b_match_seed,
    phase0b_preflight_summary,
)
from dmc_thesis.reproducibility import (
    sha256_file,
    write_csv_deterministic,
    write_gzip_csv_deterministic,
    write_json_deterministic,
)


def main() -> None:
    config = get_project_config()
    p0b = config["phase0b"]
    input_path = ROOT / p0b["input_parquet"]
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Canonical Phase 0 input is missing: {input_path}. "
            "Run Phase 0 successfully before Phase 0B."
        )

    frame = pd.read_parquet(input_path)
    assert_phase0b_input_contract(
        frame,
        expected_rows=int(p0b["expected_phase0_rows"]),
        start_date=config["data_snapshot"]["study_release_start_date"],
        end_date=config["data_snapshot"]["study_release_end_date"],
    )
    screened = add_phase0b_screening_columns(
        frame,
        feature_minutes=int(p0b["feature_length_minutes_boundary"]),
    )
    seed = build_phase0b_match_seed(screened)
    summary = phase0b_preflight_summary(
        screened,
        feature_minutes=int(p0b["feature_length_minutes_boundary"]),
    )
    summary["phase0_input_sha256"] = sha256_file(input_path)

    report_dir = ROOT / "reports" / "phase0b"
    interim_dir = ROOT / "data" / "interim"
    report_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    write_json_deterministic(summary, report_dir / "phase0b_preflight_summary.json")
    write_csv_deterministic(
        screened.loc[
            screened["phase0b_runtime_screening_status"] != "passes_gt40",
            [
                "film_id", "title", "release_year", "runtime_minutes",
                "genres_raw", "original_language_raw", "release_date_theaters",
                "phase0b_runtime_screening_status", "phase0_manual_review_required",
            ],
        ].sort_values(["phase0b_runtime_screening_status", "runtime_minutes", "release_year", "film_id"]),
        report_dir / "phase0b_runtime_screening_review.csv",
    )
    write_gzip_csv_deterministic(
        seed.sort_values("film_id").reset_index(drop=True),
        interim_dir / "phase0b_external_match_seed.csv.gz",
    )

    print("PASS — Phase 0B preflight complete.")
    print(f"Input rows: {summary['input_rows']:,}")
    print(f"Runtime >40: {summary['runtime_gt40_rows']:,}")
    print(f"Runtime <=40: {summary['runtime_le40_rows']:,}")
    print(f"Runtime missing: {summary['runtime_missing_rows']:,}")
    print("No U.S.-theatrical or final feature-film exclusions have been made yet.")


if __name__ == "__main__":
    main()
