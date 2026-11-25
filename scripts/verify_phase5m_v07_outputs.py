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

from dmc_thesis.phase5m_v07 import sha256_file

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_clock_comparison_v07.yaml").read_text(encoding="utf-8")
)


def main():
    paths = {
        k: ROOT / v
        for k, v in CFG["outputs"].items()
        if k not in {"report_dir", "figure_dir"}
    }
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 5M v0.7 output {key}: {p}")

    pred = pd.read_csv(paths["predictions"], low_memory=False)
    fold = pd.read_csv(paths["fold_metrics"])
    agg = pd.read_csv(paths["aggregate_metrics"])
    pri = pd.read_csv(paths["primary_tests"])
    sec = pd.read_csv(paths["secondary_tests"])
    coef = pd.read_csv(paths["coefficient_audit"])
    diag = pd.read_csv(paths["model_diagnostics"])
    comp = json.loads(paths["compliance"].read_text(encoding="utf-8"))
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    hashes = json.loads(paths["hashes"].read_text(encoding="utf-8"))

    assert set(pred["role"]) == {"actor", "director", "writer"}
    assert set(pred["outcome"]) == {
        "critic_score_year_z", "audience_score_year_z"
    }
    assert pred["cv_fold"].between(0, 4).all()
    assert not pred.duplicated(
        ["person_id", "role", "film_key", "outcome"]
    ).any()

    # Same film is globally one fold in every outcome/role row.
    assert pred.groupby("film_key")["cv_fold"].nunique().max() == 1

    models = {
        "creator_intercept_only",
        "chronological_age",
        "true_career_year",
        "accumulated_experience",
    }
    assert set(fold["model"]) == models
    assert set(agg["model"]) == models

    # Six role-outcome cells x four models.
    assert len(agg) == 24

    # 5 folds x 6 role/outcome cells x 3 clock models x 4 coefficients.
    assert len(coef) == 5 * 6 * 3 * 4
    assert set(coef["basis_term"]) == {1, 2, 3, 4}

    assert len(pri) == 12
    assert set(pri["comparison"]) == {
        "accumulated_experience_minus_chronological_age",
        "accumulated_experience_minus_true_career_year",
    }
    assert pd.to_numeric(pri["p_adjust_bh_12"], errors="raise").between(0, 1).all()

    assert len(sec) == 6
    assert set(sec["comparison"]) == {
        "true_career_year_minus_chronological_age"
    }
    assert pd.to_numeric(sec["p_adjust_bh_6"], errors="raise").between(0, 1).all()

    assert (diag["basis_columns"] == 4).all()
    assert (diag["within_basis_rank"] == 4).all()

    # Loss differences exactly reconcile with model MAEs.
    for _, r in pri.iterrows():
        lhs = float(r["mean_absolute_error_difference"])
        rhs = float(r["mae_first"]) - float(r["mae_second"])
        assert abs(lhs - rhs) < 1e-10
    for _, r in sec.iterrows():
        lhs = float(r["mean_absolute_error_difference"])
        rhs = float(r["mae_first"]) - float(r["mae_second"])
        assert abs(lhs - rhs) < 1e-10

    assert comp["v06_hash_manifest_verified"] is True
    assert comp["phase5l_v02_hash_manifest_verified"] is True
    assert comp["v06_film_folds_used_without_modification"] is True
    assert comp["v06_basis_spec_used_without_modification"] is True
    assert comp["all_clock_models_four_parameters"] is True
    assert comp["all_within_basis_full_rank"] is True
    assert comp["creator_intercepts_training_only"] is True
    assert comp["same_film_single_fold_verified"] is True
    assert comp["primary_metric_mae"] is True
    assert comp["primary_12_test_family_used"] is True
    assert comp["secondary_6_test_family_used"] is True
    assert comp["two_way_creator_film_clustered_loss_inference"] is True
    assert comp["bh_multiplicity_used"] is True
    assert comp["causal_claims_allowed"] is False

    assert protocol["causal_claim_allowed"] is False
    assert protocol["actor_performance_quality_claim_allowed"] is False

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        assert p.exists()
        assert sha256_file(p) == meta["sha256"]
        assert p.stat().st_size == int(meta["bytes"])

    print(
        "PASS — all Phase 5M v0.7 film-grouped out-of-fold prediction, training-only "
        "creator-intercept, equal-four-parameter clock, full-rank, MAE-reconciliation, "
        "two-way clustered superiority, multiplicity, non-causal, and hash guardrails verified."
    )


if __name__ == "__main__":
    main()
