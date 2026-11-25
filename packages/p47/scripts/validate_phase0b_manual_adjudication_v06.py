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
    validate_phase0b_v06_adjudication,
)
from dmc_thesis.reproducibility import sha256_file, write_json_deterministic


def _cfg() -> dict:
    config = yaml.safe_load((ROOT / "config" / "project.yaml").read_text(encoding="utf-8"))
    return config.get("phase0b", {}).get("manual_adjudication_v06", {})


def main() -> None:
    v05_path = ROOT / "data" / "interim" / "phase0b_imdb_match_resolution_v05.csv.gz"
    triage_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_triage_v05.csv"
    candidates_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_review_candidates_v05.csv"
    adjudication_path = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_adjudication_v06.csv"
    for path in (v05_path, triage_path, candidates_path, adjudication_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    cfg = _cfg()
    v05 = pd.read_csv(v05_path, low_memory=False)
    triage = pd.read_csv(triage_path, low_memory=False)
    candidates = pd.read_csv(candidates_path, low_memory=False)
    adjudication = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)
    expected = build_phase0b_v06_adjudication_sheet(
        v05,
        triage,
        candidates,
        top_n=int(cfg.get("manual_candidate_top_n", 3)),
        batch_size=int(cfg.get("review_batch_size", 100)),
        expected_unresolved_rows=int(cfg.get("expected_v05_unresolved_rows", 1589)),
    )
    _, report = validate_phase0b_v06_adjudication(
        adjudication, expected, candidates, require_complete=False
    )
    report["adjudication_file_sha256"] = sha256_file(adjudication_path)
    out = ROOT / "reports" / "phase0b" / "phase0b_imdb_manual_adjudication_progress_v06.json"
    write_json_deterministic(report, out)
    print("PASS — Phase 0B v0.6 manual-adjudication file is structurally valid.")
    print(f"Completed rows: {report['completed_rows']:,}")
    print(f"Pending rows: {report['pending_rows']:,}")
    print(f"Completion: {report['completion_share']:.1%}")
    print("Target scores used: 0")
    if report["pending_rows"]:
        print("Identity freeze is NOT ready yet; continue reviewing pending rows.")
    else:
        print("All rows are adjudicated. You may run scripts/freeze_phase0b_identity_v06.py")


if __name__ == "__main__":
    main()
