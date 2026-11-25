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

from dmc_thesis.phase5m_v17 import (
    assert_outcome_blind_columns,
    sha256_file,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_project_mix_freeze_v17.yaml")
    .read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k != "report_dir"
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.7 output {key}: {p}")

    bridge = pd.read_csv(paths["project_mix_bridge"], low_memory=False)
    mapping = pd.read_csv(paths["film_mapping_audit"])
    support = pd.read_csv(paths["role_support"])
    spec = json.loads(paths["frozen_feature_spec"].read_text(encoding="utf-8"))
    source = json.loads(paths["source_fingerprint"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert_outcome_blind_columns(
        bridge.columns,
        CFG["outcome_blind_v17"]["forbidden_column_fragments"],
    )

    cov = mapping["mapped"].astype(str).str.casefold().eq("true").mean()
    assert cov >= float(CFG["film_join"]["minimum_join_coverage"])
    assert abs(cov - float(summary["film_mapping_coverage"])) < 1e-12

    mapped = mapping[
        mapping["mapped"].astype(str).str.casefold().eq("true")
    ]
    assert not mapped["film_key"].duplicated().any()
    assert not mapped["mapped_imdb_id"].isna().any()

    assert set(support["role"]) == {"actor", "director", "writer"}
    assert set(support["variant"]) == {"core", "extended"}

    assert "budget" in spec["not_available"]
    assert "validated explicit franchise/sequel indicator" in spec["not_available"]
    assert len(spec["top_distributors"]) <= 25
    assert float(spec["runtime_scaling"]["sd"]) > 0

    master = ROOT / source["canonical_film_metadata_path"]
    assert master.exists()
    assert sha256_file(master) == source["canonical_film_metadata_sha256"]
    assert master.stat().st_size == int(source["canonical_film_metadata_bytes"])

    assert comp["v03_hash_manifest_verified"] is True
    assert comp["v16_hash_manifest_verified"] is True
    assert comp["reception_columns_loaded"] is False
    assert comp["reception_models_fit"] == 0
    assert comp["canonical_master_source_fingerprinted"] is True
    assert comp["direct_imdb_key_mapping_preferred"] is True
    assert comp["title_year_fallback_unique_only"] is True
    assert comp["film_mapping_coverage_gate_passed"] is True
    assert comp["runtime_scaling_frozen_outcome_blind"] is True
    assert comp["mpa_levels_frozen_outcome_blind"] is True
    assert comp["top25_distributors_frozen_outcome_blind"] is True
    assert comp["project_mix_core_spec_frozen_before_outcome_join"] is True
    assert comp["project_mix_extended_spec_frozen_before_outcome_join"] is True
    assert comp["same_sample_base_vs_adjusted_comparison_frozen"] is True
    assert comp["budget_not_inferred"] is True
    assert comp["franchise_status_not_inferred"] is True
    assert comp["coefficient_change_formal_test_frozen"] is False
    assert comp["causal_claims_allowed"] is False

    assert protocol["reception_columns_loaded_in_v17"] is False
    assert protocol["reception_models_fit_in_v17"] == 0
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.7 outcome-blind source-fingerprint, "
        "film-key mapping, unique fallback, project-mix feature freeze, "
        "runtime/distributor level freeze, role-support, same-sample future-model, "
        "no-budget/no-franchise-inference, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
