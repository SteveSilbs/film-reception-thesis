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

from dmc_thesis.phase5m_v18 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_project_mix_sensitivity_v18.yaml")
    .read_text(encoding="utf-8")
)


def focal(df):
    return df[df["term"] == "novice"].copy()


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.8 output {key}: {p}")

    base_core = pd.read_csv(paths["base_core_coefficients"])
    core = pd.read_csv(paths["core_coefficients"])
    base_ext = pd.read_csv(paths["base_extended_coefficients"])
    ext = pd.read_csv(paths["extended_coefficients"])
    comp = pd.read_csv(paths["focal_comparison"])
    support = pd.read_csv(paths["model_support"])
    diag = pd.read_csv(paths["model_diagnostics"])
    audit = pd.read_csv(paths["design_audit"])
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    compliance = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    for df in [base_core, core, base_ext, ext]:
        f = focal(df)
        expected = 6
        if df is ext:
            expected = int(summary["extended_test_cells"])
        assert len(f) == expected
        assert "novice" in set(df["term"])

    assert focal(core)["p_adjust_bh_novice"].notna().all()
    assert focal(ext)["p_adjust_bh_novice"].notna().all()

    core_support = support[support["family"] == "core_project_mix"]
    base_core_support = support[support["family"] == "base_core_same_sample"]
    core_merge = base_core_support.merge(
        core_support,
        on=["role", "outcome"],
        suffixes=("_base", "_adjusted"),
        validate="one_to_one",
    )
    for c in ["n_rows", "n_creators", "n_films"]:
        assert (
            pd.to_numeric(core_merge[f"{c}_base"], errors="raise")
            == pd.to_numeric(core_merge[f"{c}_adjusted"], errors="raise")
        ).all()

    ext_support = support[support["family"] == "extended_project_mix"]
    base_ext_support = support[support["family"] == "base_extended_same_sample"]
    ext_merge = base_ext_support.merge(
        ext_support,
        on=["role", "outcome"],
        suffixes=("_base", "_adjusted"),
        validate="one_to_one",
    )
    for c in ["n_rows", "n_creators", "n_films"]:
        assert (
            pd.to_numeric(ext_merge[f"{c}_base"], errors="raise")
            == pd.to_numeric(ext_merge[f"{c}_adjusted"], errors="raise")
        ).all()

    assert (
        pd.to_numeric(diag["design_rank"], errors="raise")
        == pd.to_numeric(diag["design_columns_retained"], errors="raise")
    ).all()
    assert (
        pd.to_numeric(diag["demean_last_max_change"], errors="raise")
        < float(CFG["inference"]["demean_tolerance"])
    ).all()

    focal_absorbed = audit[
        audit["is_focal"].astype(str).str.casefold().eq("true")
        & audit["fully_absorbed"].astype(str).str.casefold().eq("true")
    ]
    assert focal_absorbed.empty

    assert set(comp["comparison"]) == {
        "base_core_vs_core", "base_extended_vs_extended"
    }

    assert compliance["v17_hash_manifest_verified"] is True
    assert compliance["phase5l_v02_hash_manifest_verified"] is True
    assert compliance["v17_core_authorization_respected"] is True
    assert compliance["v17_extended_authorization_respected"] is True
    assert compliance["v17_frozen_feature_spec_used"] is True
    assert compliance["base_core_core_exact_same_rows_verified"] is True
    assert compliance["base_extended_extended_exact_same_rows_verified"] is True
    assert compliance["core_six_test_BH_family_used"] is True
    assert compliance["extended_authorized_cell_BH_family_used"] is True
    assert compliance["creator_fixed_effects"] is True
    assert compliance["release_year_fixed_effects"] is True
    assert compliance["chronological_age_band_controls"] is True
    assert compliance["two_way_creator_film_clustered_covariance"] is True
    assert compliance["coefficient_change_formally_tested"] is False
    assert compliance["budget_inferred"] is False
    assert compliance["franchise_sequel_status_inferred"] is False
    assert compliance["mediation_claims_allowed"] is False
    assert compliance["causal_claims_allowed"] is False

    assert protocol["causal_claim_allowed"] is False
    assert protocol["mediation_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.8 same-sample base/core/extended, frozen project-mix, "
        "creator/year-FE, age-band, two-way clustering, multiplicity, rank, "
        "attenuation-reporting, no-budget/no-franchise-inference, non-mediation, "
        "non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
