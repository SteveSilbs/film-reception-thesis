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

from dmc_thesis.phase5l_v02 import sha256_file

CFG = yaml.safe_load((ROOT / "config" / "phase5l_creator_age_v02.yaml").read_text(encoding="utf-8"))


def main() -> None:
    out = CFG["outputs"]
    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figures_dir"}}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing Phase 5L v0.2 output {key}: {path}")

    bridge = pd.read_csv(paths["analysis_bridge"], low_memory=False)
    profile = pd.read_csv(paths["creator_balanced_age_profile"], low_memory=False)
    coverage = pd.read_csv(paths["outcome_coverage"], low_memory=False)
    compliance = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    required = {
        "person_id", "role", "film_key", "release_year", "age_at_release", "age_band",
        "critic_score", "audience_score", "score_gap", "absolute_score_gap",
        "critic_score_year_z", "audience_score_year_z",
    }
    missing = required - set(bridge.columns)
    if missing:
        raise AssertionError(f"Analysis bridge missing columns: {sorted(missing)}")

    if bridge.duplicated(["person_id", "film_key", "role"]).any():
        raise AssertionError("Duplicate person-film-role rows in v0.2 bridge.")

    for score in ("critic_score", "audience_score"):
        s = pd.to_numeric(bridge[score], errors="coerce").dropna()
        if not s.between(CFG["outcomes"]["score_min"], CFG["outcomes"]["score_max"]).all():
            raise AssertionError(f"{score} outside configured range.")

    calc_gap = pd.to_numeric(bridge["audience_score"], errors="coerce") - pd.to_numeric(bridge["critic_score"], errors="coerce")
    actual_gap = pd.to_numeric(bridge["score_gap"], errors="coerce")
    both = calc_gap.notna() & actual_gap.notna()
    if not ((calc_gap[both] - actual_gap[both]).abs() < 1e-10).all():
        raise AssertionError("score_gap does not equal audience_score - critic_score.")

    assert set(profile["role"]) == {"actor", "director", "writer"}
    assert set(coverage["role"]) == {"actor", "director", "writer"}
    assert protocol["formal_null_hypothesis_tests"] == 0
    assert protocol["within_person_fixed_effect_models"] == 0
    assert compliance["formal_null_hypothesis_tests"] == 0
    assert compliance["within_person_fixed_effect_models"] == 0
    assert compliance["causal_claims"] == 0
    assert compliance["v01_support_rule_modified"] is False
    assert compliance["v01_age_bands_modified"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Hashed output missing: {rel}")
        if sha256_file(p) != meta["sha256"]:
            raise AssertionError(f"Hash mismatch: {rel}")
        if p.stat().st_size != int(meta["bytes"]):
            raise AssertionError(f"Byte-size mismatch: {rel}")

    print("PASS — all Phase 5L v0.2 outcome-join, score-range, gap-definition, frozen-design, no-inference, and hash guardrails verified.")


if __name__ == "__main__":
    main()
