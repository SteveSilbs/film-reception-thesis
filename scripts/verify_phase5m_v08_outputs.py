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

from dmc_thesis.phase5m_v08 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_oof_decomposition_v08.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.8 output {key}: {p}")

    stage = pd.read_csv(paths["stage_tests"])
    stage_metrics = pd.read_csv(paths["stage_metrics"])
    practical = pd.read_csv(paths["practical_significance"])
    winners = pd.read_csv(paths["rowwise_winner_share"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert len(stage) == 36
    assert set(stage["comparison"]) == {"experience_vs_age", "experience_vs_career"}
    assert set(stage["experience_stage"]) == {"novice", "established", "veteran"}

    for comp_name, g in stage.groupby("comparison"):
        assert len(g) == 18
        assert pd.to_numeric(g["p_adjust_bh_family"], errors="raise").between(0, 1).all()

    assert set(stage_metrics["model"]) == {
        "creator_intercept_only", "chronological_age",
        "true_career_year", "accumulated_experience"
    }
    assert len(practical) == 6

    # Winner shares sum to 1 within each role/outcome cell.
    sums = winners.groupby(["role", "outcome"])["fractional_rowwise_winner_share"].sum()
    assert ((sums - 1.0).abs() < 1e-10).all()

    assert comp["v07_hash_manifest_verified"] is True
    assert comp["v03_hash_manifest_verified"] is True
    assert comp["v07_predictions_used_without_refitting"] is True
    assert comp["new_reception_models_fit"] == 0
    assert comp["v07_fold_assignments_unchanged"] is True
    assert comp["v07_predictions_unchanged"] is True
    assert comp["overall_clock_superiority_claim_remains_v07_only"] is True
    assert comp["experience_stage_decomposition_multiplicity_adjusted"] is True
    assert comp["age_band_decomposition_descriptive_only"] is True
    assert comp["career_stage_decomposition_descriptive_only"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["causal_claim_allowed"] is False
    assert protocol["actor_performance_quality_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.8 frozen-OOF-prediction, no-refit, experience-stage "
        "decomposition, clustered subgroup, multiplicity, practical-significance, "
        "overall-v07-boundary, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
