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

from dmc_thesis.phase5m_v12 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_ipcw_sensitivity_v12.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v1.2 output {key}: {p}")

    probs = pd.read_csv(paths["selection_probabilities"], low_memory=False)
    wd = pd.read_csv(paths["weight_diagnostics"])
    tw = pd.read_csv(paths["target_weights"], low_memory=False)
    traj = pd.read_csv(paths["trajectory_coefficients"])
    diag = pd.read_csv(paths["trajectory_model_diagnostics"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(wd["role"]) == {"actor", "director", "writer"}
    assert set(wd["source"]) == {"critic", "audience"}
    assert len(wd) == 6

    for col in ["p_den_clipped", "p_num_clipped"]:
        assert pd.to_numeric(probs[col], errors="raise").between(0.01, 0.99).all()

    cont = probs[probs["prior_continue_binary"] == 1]
    assert pd.to_numeric(
        cont["stabilized_weight_raw"], errors="raise"
    ).gt(0).all()

    assert pd.to_numeric(
        wd["primary_weight_ess_fraction"], errors="raise"
    ).between(0, 1).all()

    assert not tw.duplicated(
        ["person_id", "role", "film_key", "source"]
    ).any()

    assert set(traj["estimator"]) == {
        "unweighted_same_target",
        "ipcw_primary_1_99",
        "ipcw_sensitivity_5_95",
    }
    assert len(
        traj[
            (traj["term"] == "novice")
            & traj["estimator"].eq("unweighted_same_target")
        ]
    ) == 6
    assert len(
        traj[
            (traj["term"] == "novice")
            & traj["estimator"].eq("ipcw_primary_1_99")
        ]
    ) == 6

    assert (
        pd.to_numeric(diag["design_rank"], errors="raise")
        == pd.to_numeric(diag["design_columns_retained"], errors="raise")
    ).all()
    assert (
        pd.to_numeric(diag["demean_last_max_change"], errors="raise")
        < float(CFG["inference"]["demean_tolerance"])
    ).all()

    assert comp["v11_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v041_hash_manifest_verified"] is True
    assert comp["v11_role_authorization_respected"] is True
    assert comp["selection_model_unit_creator_role_year"] is True
    assert comp["lagged_same_source_reception_used"] is True
    assert comp["same_row_reception_not_used_for_its_own_weight"] is True
    assert comp["probability_clip_01_99_used"] is True
    assert comp["primary_weight_truncation_01_99_used"] is True
    assert comp["sensitivity_weight_truncation_05_95_used"] is True
    assert comp["one_step_weights_not_cumulative"] is True
    assert comp["unweighted_same_target_model_fit"] is True
    assert comp["primary_ipcw_same_target_model_fit"] is True
    assert comp["sensitivity_ipcw_same_target_model_fit"] is True
    assert comp["creator_fixed_effects"] is True
    assert comp["release_year_fixed_effects"] is True
    assert comp["age_band_controls"] is True
    assert comp["two_way_creator_film_clustered_trajectory_inference"] is True
    assert comp["unweighted_bh_six_test_family_used"] is True
    assert comp["primary_ipcw_bh_six_test_family_used"] is True
    assert comp["weighted_minus_unweighted_change_inference_claimed"] is False
    assert comp["full_msm_claim_allowed"] is False
    assert comp["causal_claims_allowed"] is False

    assert protocol["one_step_not_cumulative"] is True
    assert protocol["full_marginal_structural_model"] is False
    assert protocol["causal_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v1.2 lagged-selection, creator-role-year propensity, "
        "probability-clipping, stabilized/truncated-weight, positivity/ESS, "
        "matched-sample unweighted/IPCW, weighted-FE, clustered-inference, "
        "multiplicity, one-step-not-MSM, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
