from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5l import assert_outcome_blind_columns, sha256_file

CFG = yaml.safe_load((ROOT / "config" / "phase5l_creator_age_v01.yaml").read_text(encoding="utf-8"))


def main() -> None:
    out = CFG["outputs"]
    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}

    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing Phase 5L v0.1 output {key}: {path}")

    bridge = pd.read_csv(paths["bridge"], low_memory=False)
    support = pd.read_csv(paths["creator_support"], low_memory=False)
    role_summary = pd.read_csv(paths["role_summary"], low_memory=False)
    compliance = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_outcome_blind_columns(
        bridge.columns,
        CFG["outcome_blind"]["forbidden_column_fragments"],
    )

    assert set(bridge["role"].dropna().unique()) <= {"actor", "director", "writer"}
    assert set(role_summary["role"]) == {"actor", "director", "writer"}
    assert compliance["outcome_blind"] is True
    assert compliance["phase1c_outcomes_loaded"] is False
    assert compliance["critic_scores_read"] is False
    assert compliance["audience_scores_read"] is False
    assert compliance["score_gaps_read"] is False
    assert compliance["reception_comparisons_performed"] == 0
    assert summary["outcomes_loaded"] is False

    if bridge.duplicated(["person_id", "film_key", "role"]).any():
        raise AssertionError("Duplicate person-film-role rows exist in Phase 5L bridge.")

    valid_age = pd.to_numeric(bridge["age_at_release"], errors="coerce").dropna()
    if len(valid_age):
        assert valid_age.between(CFG["age"]["min_valid_age"], CFG["age"]["max_valid_age"]).all()

    # Primary-support flags must equal the frozen rule.
    s = CFG["support"]
    expected_primary = (
        (pd.to_numeric(support["n_films"]) >= int(s["primary_min_films"]))
        & (pd.to_numeric(support["career_span_years"]) >= int(s["primary_min_span_years"]))
        & (pd.to_numeric(support["n_age_bands"]) >= int(s["primary_min_age_bands"]))
    )
    actual_primary = support["primary_support_eligible"].astype(str).str.casefold().map({"true": True, "false": False})
    if not (expected_primary.to_numpy() == actual_primary.to_numpy()).all():
        raise AssertionError("Primary support eligibility does not match frozen thresholds.")

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        if sha256_file(p) != meta["sha256"]:
            raise AssertionError(f"Hash mismatch: {rel}")
        if p.stat().st_size != int(meta["bytes"]):
            raise AssertionError(f"Byte-size mismatch: {rel}")

    print("PASS — all Phase 5L v0.1 outcome-blind age-bridge, support-threshold, role, age-range, and hash guardrails verified.")


if __name__ == "__main__":
    main()
