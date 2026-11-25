from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase0b import build_phase0b_v06_adjudication_sheet
from dmc_thesis.reproducibility import sha256_file, write_csv_deterministic, write_json_deterministic


def _cfg() -> dict:
    config = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("manual_adjudication_v06", {})


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the Phase 0B v0.6 manual adjudication worksheet.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing blank worksheet. Never use this after manual review has started.",
    )
    args = parser.parse_args()

    v05_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v05.csv.gz"
    triage_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_triage_v05.csv"
    candidates_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_candidates_v05.csv"
    for path in (v05_path, triage_path, candidates_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required v0.5 input: {path}")

    cfg = _cfg()
    v05 = pd.read_csv(v05_path, low_memory=False)
    triage = pd.read_csv(triage_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    accepted = int(v05["accepted_imdb_id"].notna().sum())
    expected_accepted = int(cfg.get("expected_v05_accepted_rows", 14903))
    if accepted != expected_accepted:
        raise ValueError(f"v0.6 expected {expected_accepted:,} v0.5 accepted IDs; observed {accepted:,}")

    sheet = build_phase0b_v06_adjudication_sheet(
        v05,
        triage,
        candidates,
        top_n=int(cfg.get("manual_candidate_top_n", 3)),
        batch_size=int(cfg.get("review_batch_size", 100)),
        expected_unresolved_rows=int(cfg.get("expected_v05_unresolved_rows", 1589)),
    )

    reports = ROOT / "reports" / "phase0b"
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / "phase0b_imdb_manual_adjudication_v06.csv"
    if out.exists() and not args.force:
        raise FileExistsError(
            f"{out} already exists. Refusing to overwrite possible manual decisions. "
            "Use --force only if you are certain the worksheet is still blank."
        )
    write_csv_deterministic(sheet, out)
    summary = {
        "phase": "0B_structured_manual_adjudication_preparation_v0.6",
        "worksheet_rows": int(len(sheet)),
        "frozen_v05_accepted_rows": accepted,
        "candidate_top_n": int(cfg.get("manual_candidate_top_n", 3)),
        "review_batch_size": int(cfg.get("review_batch_size", 100)),
        "manual_decision_values": cfg.get("allowed_manual_decisions", []),
        "target_scores_used": False,
        "input_hashes": {
            "v05_resolution_sha256": sha256_file(v05_path),
            "v05_triage_sha256": sha256_file(triage_path),
            "v05_candidate_sheet_sha256": sha256_file(candidates_path),
        },
        "worksheet_sha256_at_creation": sha256_file(out),
        "overwrite_policy": "do_not_rerun_after_manual_review_starts",
    }
    write_json_deterministic(summary, reports / "phase0b_imdb_manual_adjudication_preparation_summary_v06.json")

    print("PASS — Phase 0B structured manual-adjudication worksheet v0.6 prepared.")
    print(f"Frozen v0.5 accepted IMDb IDs: {accepted:,}")
    print(f"Rows requiring manual adjudication: {len(sheet):,}")
    print(f"Review batches: {sheet['phase0b_v06_review_batch'].nunique():,}")
    print("Target scores used: 0")
    print("Worksheet: reports/phase0b/phase0b_imdb_manual_adjudication_v06.csv")
    print("IMPORTANT: do not rerun this preparation script after entering manual decisions.")


if __name__ == "__main__":
    main()
