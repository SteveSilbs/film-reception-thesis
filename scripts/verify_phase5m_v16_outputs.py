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

from dmc_thesis.phase5m_v16 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_complete_window_replication_v16.yaml")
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
            raise FileNotFoundError(f"Missing Phase 5M v1.6 output {key}: {p}")

    primary = pd.read_csv(paths["primary_coefficients"])
    yearz = pd.read_csv(paths["year_z_coefficients"])
    broader = pd.read_csv(paths["broader_coefficients"])
    cohorts = pd.read_csv(paths["cohort_coefficients"])
    support = pd.read_csv(paths["primary_support"])
    cohort_support = pd.read_csv(paths["cohort_support_used"])
    diag = pd.read_csv(paths["model_diagnostics"])
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    for df in [primary, yearz, broader]:
        f = focal(df)
        assert len(f) == 6
        assert set(f["role"]) == {"actor", "director", "writer"}
        assert pd.to_numeric(
            f["p_adjust_bh_novice_6"], errors="raise"
        ).between(0, 1).all()

    assert set(primary["outcome"]) == {"critic_score", "audience_score"}
    assert set(yearz["outcome"]) == {
        "critic_score_year_z", "audience_score_year_z"
    }
    assert set(broader["outcome"]) == {"critic_score", "audience_score"}

    assert set(support["role"]) == {"actor", "director", "writer"}
    assert (pd.to_numeric(support["n_creators"], errors="raise") >= 30).all()
    assert (pd.to_numeric(support["n_films"], errors="raise") >= 50).all()

    assert cohorts["formal_significance_claim_allowed"].astype(
        str
    ).str.casefold().eq("false").all()

    # Exactly two outcome models for each supported role/cohort stratum.
    counts = cohort_support.groupby(
        ["role", "debut_cohort"]
    )["outcome"].nunique()
    assert (counts == 2).all()

    assert (
        pd.to_numeric(diag["design_rank"], errors="raise")
        == pd.to_numeric(diag["design_columns_retained"], errors="raise")
    ).all()
    assert (
        pd.to_numeric(diag["demean_last_max_change"], errors="raise")
        < float(CFG["inference"]["demean_tolerance"])
    ).all()

    assert comp["v15_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v15_authorized_roles_respected"] is True
    assert comp["v15_mature_window_sample_used_without_redefinition"] is True
    assert comp["v15_left_truncation_clean_sample_used_without_redefinition"] is True
    assert comp["primary_raw_model_matches_v15_freeze"] is True
    assert comp["primary_bh_six_test_family_used"] is True
    assert comp["year_z_sensitivity_matches_v15_freeze"] is True
    assert comp["year_z_bh_six_test_family_used"] is True
    assert comp["broader_left_truncation_clean_sensitivity_matches_v15_freeze"] is True
    assert comp["broader_bh_six_test_family_used"] is True
    assert comp["only_v15_supported_cohort_strata_fit"] is True
    assert comp["cohort_strata_formal_significance_claims"] is False
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["chronological_age_band_controls"] is True
    assert comp["two_way_creator_film_clustered_covariance"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.6 mature-window, post-1970-debut, raw/year-z, "
        "experience-stage, age-band, creator/year-FE, two-way clustering, "
        "six-test multiplicity, descriptive cohort, non-causal, and hash "
        "guardrails verified."
    )


if __name__ == "__main__":
    main()
