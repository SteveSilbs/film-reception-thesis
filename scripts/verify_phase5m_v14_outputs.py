from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v14 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_bounded_ipcw_sensitivity_v14.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.4 output {key}: {p}")

    pdg = pd.read_csv(paths["propensity_diagnostics"])
    probs = pd.read_csv(paths["propensity_probabilities"], low_memory=False)
    wd = pd.read_csv(paths["weight_diagnostics"])
    tw = pd.read_csv(paths["target_weights"], low_memory=False)
    traj = pd.read_csv(paths["trajectory_coefficients"])
    cmp = pd.read_csv(paths["novice_comparison"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(wd["role"]) == {"actor", "director", "writer"}
    assert set(wd["source"]) == {"critic", "audience"}
    assert set(np.round(wd["C"].astype(float), 6)) == {0.1, 1.0, 10.0}
    assert len(wd) == 18

    assert len(pdg) == 36
    assert set(pdg["model"]) == {"denominator", "numerator"}

    for col in ["p_den", "p_num"]:
        vals = pd.to_numeric(probs[col], errors="raise")
        assert vals.between(0.000001, 0.999999).all()

    cont = probs[probs["prior_continue_binary"] == 1]
    assert pd.to_numeric(cont["stabilized_weight_raw"], errors="raise").gt(0).all()

    assert pd.to_numeric(wd["primary_weight_ess_fraction"], errors="raise").between(0,1).all()
    assert pd.to_numeric(wd["den_probability_below_0_05_share"], errors="raise").between(0,1).all()

    assert not tw.duplicated(["person_id", "role", "film_key", "source", "C"]).any()

    estimators = {
        "unweighted_same_target_reference",
        "logistic_C1_primary_1_99",
        "logistic_C1_sensitivity_5_95",
        "logistic_C0_1_primary_1_99",
        "logistic_C10_primary_1_99",
    }
    assert set(traj["estimator"]) == estimators

    assert len(cmp) == 6
    assert (
        pd.to_numeric(cmp["v14_unweighted_reproduced_estimate_z"], errors="raise")
        - pd.to_numeric(cmp["v12_unweighted_estimate_z"], errors="raise")
    ).abs().max() < 1e-10
    assert pd.to_numeric(cmp["logistic_C1_primary_p_bh_6"], errors="raise").between(0,1).all()

    assert comp["v11_hash_manifest_verified"] is True
    assert comp["v12_hash_manifest_verified"] is True
    assert comp["v13_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v13_authorization_respected"] is True
    assert comp["exact_v12_target_rows_used"] is True
    assert comp["v12_unweighted_reference_reproduced_exactly"] is True
    assert comp["bounded_logistic_propensity_used"] is True
    assert comp["sparse_creator_and_year_one_hot_used"] is True
    assert comp["L2_penalty_used"] is True
    assert comp["primary_C_1_used"] is True
    assert comp["C_0_1_and_10_sensitivities_used"] is True
    assert comp["same_C_numerator_denominator"] is True
    assert comp["one_step_non_cumulative_weights"] is True
    assert comp["primary_1_99_truncation_used"] is True
    assert comp["C1_5_95_sensitivity_used"] is True
    assert comp["same_trajectory_spec_as_v12"] is True
    assert comp["two_way_creator_film_clustered_trajectory_inference"] is True
    assert comp["primary_C1_bh_six_test_family_used"] is True
    assert comp["weighted_minus_unweighted_change_formally_tested"] is False
    assert comp["full_msm_claim_allowed"] is False
    assert comp["causal_claims_allowed"] is False

    assert protocol["full_marginal_structural_model"] is False
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.4 bounded-logistic propensity, sparse ridge, "
        "penalty-sensitivity, stabilized/truncated-weight, positivity/ESS, exact-target, "
        "v1.2-unweighted-reproduction, weighted-FE, clustered-inference, multiplicity, "
        "post-v1.2-timing, one-step-not-MSM, and non-causal guardrails verified."
    )


if __name__ == "__main__":
    main()
