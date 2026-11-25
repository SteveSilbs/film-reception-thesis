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

from dmc_thesis.phase5m_v01 import assert_outcome_blind_columns, sha256_file

CFG = yaml.safe_load((ROOT / "config/phase5m_true_debut_v01.yaml").read_text(encoding="utf-8"))


def main() -> None:
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.1 output {key}: {p}")

    debut = pd.read_csv(paths["person_role_debut"], low_memory=False)
    bridge = pd.read_csv(paths["true_career_bridge"], low_memory=False)
    coverage = pd.read_csv(paths["debut_coverage"])
    late = pd.read_csv(paths["late_starter_support"])
    conflicts = pd.read_csv(paths["debut_year_conflicts"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_outcome_blind_columns(
        bridge.columns,
        CFG["outcome_blind"]["forbidden_column_fragments"],
    )
    assert set(debut["role"]) == {"actor", "director", "writer"}
    assert set(coverage["role"]) == {"actor", "director", "writer"}
    assert set(late["role"]) == {"actor", "director", "writer"}
    assert not debut["debut_after_first_dmc_year_flag"].astype(str).str.casefold().eq("true").any()
    if len(conflicts):
        gaps = pd.to_numeric(conflicts["raw_imdb_minus_dmc_first_year"], errors="raise")
        assert (gaps > 0).all()
        assert (gaps <= CFG["source_year_reconciliation"]["maximum_auto_reconciled_positive_gap_years"]).all()
        assert conflicts["debut_year_auto_reconciled"].astype(str).str.casefold().eq("true").all()

    effective = pd.to_numeric(debut["effective_role_debut_year"], errors="coerce")
    dmc_first = pd.to_numeric(debut["dmc_first_observed_year"], errors="coerce")
    comparable = effective.notna() & dmc_first.notna()
    assert (effective[comparable] <= dmc_first[comparable]).all()

    valid = pd.to_numeric(bridge["true_career_age_years"], errors="coerce").dropna()
    assert (valid >= 0).all()
    assert set(bridge["true_career_stage"].dropna().unique()) <= {"early", "middle", "late"}
    assert set(debut["debut_age_group"].dropna().unique()) <= {
        "early_entrant", "typical_entrant", "late_starter"
    }

    assert comp["reception_outcomes_loaded"] is False
    assert comp["critic_scores_read"] is False
    assert comp["audience_scores_read"] is False
    assert comp["reception_comparisons_performed"] == 0
    assert comp["late_starter_threshold_frozen_before_outcome_reopening"] is True
    assert comp["career_stage_cutpoints_frozen_before_outcome_reopening"] is True
    assert comp["actor_principal_credit_limitation_explicit"] is True
    assert comp["unresolved_debut_year_conflicts"] == 0
    assert comp["larger_than_one_year_conflicts_fail_closed"] is True

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.1.1 source-hash, source-year-reconciliation, true-career-age, late-starter-design, "
        "actor-source-limitation, outcome-blind, and output-hash guardrails verified."
    )


if __name__ == "__main__":
    main()
