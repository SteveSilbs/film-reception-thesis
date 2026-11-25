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

from dmc_thesis.phase5m_v06 import basis_values, film_fold, sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_clock_comparison_v06.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {k: ROOT / v for k, v in CFG["outputs"].items() if k != "report_dir"}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.6 output {key}: {p}")

    bridge = pd.read_csv(paths["cv_bridge"], low_memory=False)
    creators = pd.read_csv(paths["creator_support"])
    roles = pd.read_csv(paths["role_support"])
    folds = pd.read_csv(paths["fold_audit"])
    spec = json.loads(paths["basis_spec"].read_text(encoding="utf-8"))
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(roles["role"]) == {"actor", "director", "writer"}
    assert set(bridge["role"]) == {"actor", "director", "writer"}
    assert bridge["cv_fold"].between(0, CFG["cross_validation"]["n_folds"] - 1).all()
    assert bridge.groupby("film_key")["cv_fold"].nunique().max() == 1
    assert (folds["test_creators_unseen_in_training"] == 0).all()

    elig = creators[creators["eligible_clock_cv"].astype(str).str.casefold().eq("true")]
    assert (elig["n_unique_films"] >= CFG["scope"]["minimum_creator_films"]).all()
    assert (
        elig["n_distinct_folds"]
        >= CFG["scope"]["minimum_distinct_cv_folds_per_creator"]
    ).all()

    clocks = CFG["clocks"]
    for role in CFG["scope"]["roles"]:
        rg = bridge[bridge["role"] == role]
        for cname, cinfo in clocks.items():
            rs = spec["role_clock_specs"][role][cname]
            B = basis_values(rg[cinfo["column"]], rs)
            assert B.shape[1] == CFG["basis"]["parameters_per_clock"]
            assert np.linalg.matrix_rank(B) == CFG["basis"]["parameters_per_clock"]

    # Recompute sample fold assignments deterministically.
    salt = CFG["cross_validation"]["fold_salt"]
    nfolds = CFG["cross_validation"]["n_folds"]
    sample = bridge[["film_key", "cv_fold"]].drop_duplicates().head(1000)
    recomputed = sample["film_key"].astype(str).map(
        lambda k: film_fold(k, salt=salt, n_folds=nfolds)
    )
    assert (recomputed.to_numpy(int) == sample["cv_fold"].to_numpy(int)).all()

    assert comp["reception_outcomes_loaded"] is False
    assert comp["new_reception_models_fit"] == 0
    assert comp["film_grouped_folds_frozen"] is True
    assert comp["same_film_single_fold_verified"] is True
    assert comp["all_eligible_test_creators_seen_in_training"] is True
    assert comp["equal_four_parameter_basis_for_all_clocks"] is True
    assert comp["basis_knots_derived_from_predictors_only"] is True
    assert comp["primary_mae_metric_frozen"] is True
    assert comp["primary_clock_comparisons_frozen"] is True
    assert comp["primary_multiplicity_family_frozen"] is True
    assert comp["two_way_creator_film_loss_inference_frozen"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["outcomes_loaded_in_v06"] is False
    assert protocol["new_reception_models_fit_in_v06"] == 0

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.6 film-grouped-CV, creator-support, equal-clock-basis, "
        "predictor-only-freeze, no-outcome-model, superiority-family, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
