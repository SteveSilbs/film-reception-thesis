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

from dmc_thesis.phase5m_v03 import assert_outcome_blind_columns, sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5m_experience_clock_v03.yaml").read_text(encoding="utf-8"))


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.3 output {key}: {p}")

    bridge = pd.read_csv(paths["experience_bridge"], low_memory=False)
    cross = pd.read_csv(paths["cross_clock_support"])
    local = pd.read_csv(paths["local_age_band_support"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_outcome_blind_columns(
        bridge.columns, CFG["outcome_blind"]["forbidden_column_fragments"]
    )
    assert set(bridge["experience_stage"].dropna().unique()) <= {
        "novice", "established", "veteran"
    }
    prior = pd.to_numeric(bridge["prior_qualifying_movie_credits"], errors="coerce").dropna()
    same = pd.to_numeric(bridge["same_year_qualifying_movie_credits"], errors="coerce").dropna()
    assert (prior >= 0).all()
    assert (same >= 0).all()

    # Frozen stage boundaries.
    novice = bridge["experience_stage"].eq("novice")
    established = bridge["experience_stage"].eq("established")
    veteran = bridge["experience_stage"].eq("veteran")
    p = pd.to_numeric(bridge["prior_qualifying_movie_credits"], errors="coerce")
    assert p[novice].between(0, 4).all()
    assert p[established].between(5, 14).all()
    assert (p[veteran] >= 15).all()

    assert set(cross["role"]) == {"actor","director","writer"}
    assert set(local["role"]) == {"actor","director","writer"}

    assert comp["reception_outcomes_loaded"] is False
    assert comp["critic_scores_read"] is False
    assert comp["audience_scores_read"] is False
    assert comp["reception_comparisons_performed"] == 0
    assert comp["experience_thresholds_frozen_before_outcome_reopening"] is True
    assert comp["future_age_band_adjustment_frozen_before_outcome_reopening"] is True
    assert comp["late_starter_sensitivity_rule_frozen_before_outcome_reopening"] is True
    assert comp["local_same_age_band_rule_frozen_before_outcome_reopening"] is True
    assert comp["actor_principal_credit_limitation_explicit"] is True

    for rel, meta in hashes["files"].items():
        pth = ROOT / rel
        assert pth.exists()
        assert sha256_file(pth) == meta["sha256"]
        assert pth.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.3 prior-credit-count, same-year-ordering, "
        "experience-stage, outcome-blind, cross-clock-support, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
