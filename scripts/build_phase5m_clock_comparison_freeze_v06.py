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

from dmc_thesis.phase5m_v06 import (
    as_bool,
    basis_values,
    film_fold,
    role_clock_spec,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_clock_comparison_v06.yaml").read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    scope = CFG["scope"]
    cv = CFG["cross_validation"]
    basis_cfg = CFG["basis"]
    clocks = CFG["clocks"]

    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v05_hashes"])

    x = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)

    required = {
        "person_id", "role", "film_key", "release_year",
        "age_at_release", "true_career_age_years",
        "prior_qualifying_movie_credits", "primary_support_eligible",
    }
    missing = required - set(x.columns)
    if missing:
        raise KeyError(f"Phase 5M v0.3 bridge missing: {sorted(missing)}")

    x["primary_support_eligible"] = as_bool(x["primary_support_eligible"])
    x = x[x["primary_support_eligible"] & x["role"].isin(scope["roles"])].copy()

    for cname, cinfo in clocks.items():
        col = cinfo["column"]
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.dropna(
        subset=[
            "person_id", "role", "film_key", "release_year",
            *[c["column"] for c in clocks.values()],
        ]
    ).copy()

    # Deterministic global film fold: identical film_key always gets one fold.
    n_folds = int(cv["n_folds"])
    salt = str(cv["fold_salt"])
    unique_films = pd.Series(x["film_key"].astype(str).unique())
    fold_map = {
        film: film_fold(film, salt=salt, n_folds=n_folds)
        for film in unique_films
    }
    x["cv_fold"] = x["film_key"].astype(str).map(fold_map).astype(int)

    # Creator support filter, frozen before future outcome fitting.
    per_creator = (
        x.groupby(["person_id", "role"])
        .agg(
            n_unique_films=("film_key", "nunique"),
            n_distinct_folds=("cv_fold", "nunique"),
            min_year=("release_year", "min"),
            max_year=("release_year", "max"),
        )
        .reset_index()
    )
    per_creator["eligible_clock_cv"] = (
        (per_creator["n_unique_films"] >= int(scope["minimum_creator_films"]))
        & (
            per_creator["n_distinct_folds"]
            >= int(scope["minimum_distinct_cv_folds_per_creator"])
        )
    )

    elig = per_creator.loc[
        per_creator["eligible_clock_cv"], ["person_id", "role"]
    ].assign(_eligible=True)
    cv_bridge = x.merge(elig, on=["person_id", "role"], how="inner")
    cv_bridge = cv_bridge.drop(columns=["_eligible"])

    # Predictor-only role-specific basis freeze.
    spec = {
        "version": CFG["version"],
        "basis_type": basis_cfg["type"],
        "parameters_per_clock": int(basis_cfg["parameters_per_clock"]),
        "lower_clip_quantile": float(basis_cfg["lower_clip_quantile"]),
        "upper_clip_quantile": float(basis_cfg["upper_clip_quantile"]),
        "internal_knot_quantiles": list(basis_cfg["internal_knot_quantiles"]),
        "role_clock_specs": {},
    }
    for role in scope["roles"]:
        rg = cv_bridge[cv_bridge["role"] == role]
        spec["role_clock_specs"][role] = {}
        for cname, cinfo in clocks.items():
            rs = role_clock_spec(
                rg[cinfo["column"]],
                lower_q=float(basis_cfg["lower_clip_quantile"]),
                upper_q=float(basis_cfg["upper_clip_quantile"]),
                knot_qs=[float(q) for q in basis_cfg["internal_knot_quantiles"]],
            )
            # Verify the basis is truly four-dimensional in the frozen sample.
            B = basis_values(rg[cinfo["column"]], rs)
            rank = int(pd.DataFrame(B).rank().shape[1])  # number of columns, actual matrix rank below
            import numpy as np
            matrix_rank = int(np.linalg.matrix_rank(B))
            if matrix_rank != int(basis_cfg["parameters_per_clock"]):
                raise RuntimeError(
                    f"{role}/{cname} basis rank {matrix_rank} != "
                    f"{basis_cfg['parameters_per_clock']}; fail closed."
                )
            rs["matrix_rank_on_frozen_sample"] = matrix_rank
            spec["role_clock_specs"][role][cname] = rs

    # Fold-level support and the future known-creator prediction property.
    fold_rows = []
    for role in scope["roles"]:
        rg = cv_bridge[cv_bridge["role"] == role]
        for fold in range(n_folds):
            test = rg[rg["cv_fold"] == fold]
            train = rg[rg["cv_fold"] != fold]
            train_people = set(train["person_id"].astype(str))
            unseen_test_people = set(test["person_id"].astype(str)) - train_people

            fold_rows.append({
                "role": role,
                "cv_fold": fold,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "train_unique_films": int(train["film_key"].nunique()),
                "test_unique_films": int(test["film_key"].nunique()),
                "test_unique_creators": int(test["person_id"].nunique()),
                "test_creators_unseen_in_training": int(len(unseen_test_people)),
                "test_rows_with_unseen_creator": int(
                    test["person_id"].astype(str).isin(unseen_test_people).sum()
                ),
            })
    fold_audit = pd.DataFrame(fold_rows)

    if (fold_audit["test_creators_unseen_in_training"] > 0).any():
        raise RuntimeError(
            "At least one frozen eligible creator is absent from training in a test fold. "
            "Increase predictor-only support requirement before any outcome comparison."
        )

    # Same film cannot cross folds, by construction; verify explicitly.
    film_fold_counts = cv_bridge.groupby("film_key")["cv_fold"].nunique()
    if int(film_fold_counts.max()) != 1:
        raise AssertionError("A film appears in multiple CV folds.")

    role_rows = []
    for role in scope["roles"]:
        rg = cv_bridge[cv_bridge["role"] == role]
        pc = per_creator[
            (per_creator["role"] == role) & per_creator["eligible_clock_cv"]
        ]
        role_rows.append({
            "role": role,
            "eligible_creators": int(pc["person_id"].nunique()),
            "person_film_rows": int(len(rg)),
            "unique_films": int(rg["film_key"].nunique()),
            "release_years": int(rg["release_year"].nunique()),
            "min_release_year": int(pd.to_numeric(rg["release_year"]).min()),
            "max_release_year": int(pd.to_numeric(rg["release_year"]).max()),
            "median_films_per_creator": float(pc["n_unique_films"].median()),
            "median_distinct_folds_per_creator": float(pc["n_distinct_folds"].median()),
            "all_test_creators_seen_in_training": bool(
                not (
                    (fold_audit["role"] == role)
                    & (fold_audit["test_creators_unseen_in_training"] > 0)
                ).any()
            ),
        })
    role_support = pd.DataFrame(role_rows)

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.6",
        "status": "CLOCK_COMPARISON_DESIGN_FREEZE_BEFORE_V07_MODEL_FITTING",
        "question": (
            "Which professional/biological clock most consistently organizes held-out "
            "within-creator reception: chronological age, reconstructed elapsed career years, "
            "or accumulated prior-film experience?"
        ),
        "future_outcomes": scope["future_outcomes"],
        "cv_design": {
            "folds": n_folds,
            "group": "film_key",
            "deterministic_hash_salt": salt,
            "same_film_never_crosses_train_test_within_fold": True,
            "creator_minimum_films": int(scope["minimum_creator_films"]),
            "creator_minimum_distinct_folds": int(scope["minimum_distinct_cv_folds_per_creator"]),
        },
        "future_models": {
            "baseline": "creator intercept estimated from training fold only",
            "clock_models": (
                "creator intercept + four-parameter role-specific continuous piecewise-linear "
                "basis for exactly one clock"
            ),
            "clock_complexity_equal": True,
            "outcome_scale": "release-year-standardized reception",
            "release_year_fixed_effect": False,
        },
        "formal_primary_comparisons": [
            "accumulated_experience minus chronological_age held-out loss",
            "accumulated_experience minus true_career_year held-out loss",
        ],
        "primary_metric": "MAE",
        "secondary_metrics": ["RMSE", "R2"],
        "paired_loss_inference": (
            "two-way creator+film clustered intercept test on out-of-fold row-level "
            "absolute-error differences"
        ),
        "multiplicity": {
            "primary": "BH across 12 accumulated-experience superiority tests",
            "secondary": "BH across 6 true-career-year vs chronological-age tests",
        },
        "interpretive_boundary": (
            "Lower out-of-fold prediction error means one clock organizes reception variation "
            "better under this frozen representation. It does not establish a causal aging or "
            "experience mechanism."
        ),
        "outcomes_loaded_in_v06": False,
        "new_reception_models_fit_in_v06": 0,
    }

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "v05_hash_manifest_verified": True,
        "reception_outcomes_loaded": False,
        "new_reception_models_fit": 0,
        "film_grouped_folds_frozen": True,
        "same_film_single_fold_verified": True,
        "all_eligible_test_creators_seen_in_training": True,
        "equal_four_parameter_basis_for_all_clocks": True,
        "basis_knots_derived_from_predictors_only": True,
        "primary_mae_metric_frozen": True,
        "primary_clock_comparisons_frozen": True,
        "primary_multiplicity_family_frozen": True,
        "two_way_creator_film_loss_inference_frozen": True,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "roles": {
            r["role"]: {
                "eligible_creators": int(r["eligible_creators"]),
                "person_film_rows": int(r["person_film_rows"]),
                "unique_films": int(r["unique_films"]),
            }
            for _, r in role_support.iterrows()
        },
        "cv_folds": n_folds,
        "all_test_creators_seen_in_training": True,
        "reception_outcomes_loaded": False,
        "ready_for_v07": True,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["cv_bridge"], cv_bridge)
    write_csv(paths["creator_support"], per_creator)
    write_csv(paths["role_support"], role_support)
    write_json(paths["basis_spec"], spec)
    write_csv(paths["fold_audit"], fold_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v0.6 clock-comparison design freeze complete.\n"
        "Reception outcomes loaded: NO\n"
        "New reception models fit: 0\n"
        f"CV folds: {n_folds}, grouped by film_key\n"
        "All eligible test creators seen in training: YES\n"
        "Equal basis complexity across clocks: 4 parameters\n"
        "Ready for Phase 5M v0.7: YES\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["cv_bridge"], paths["creator_support"], paths["role_support"],
        paths["basis_spec"], paths["fold_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"],
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in targets
        },
    })

    print("PASS — Phase 5M v0.6 clock-comparison design freeze complete.")
    print("Reception outcomes loaded: NO")
    print("New reception models fit: 0")
    print("")
    for _, r in role_support.iterrows():
        print(
            f"{r['role'].title()}: {int(r['eligible_creators']):,} eligible creators; "
            f"{int(r['person_film_rows']):,} person-film rows; "
            f"{int(r['unique_films']):,} unique films; "
            f"median films/creator={r['median_films_per_creator']:.1f}"
        )
    print("")
    print("Film-grouped fold audit:")
    for _, r in fold_audit.iterrows():
        print(
            f"  {r['role'].title()} fold {int(r['cv_fold'])}: "
            f"test films={int(r['test_unique_films']):,}; "
            f"test creators={int(r['test_unique_creators']):,}; "
            f"unseen test creators={int(r['test_creators_unseen_in_training'])}"
        )
    print("")
    print("Equal four-parameter clock basis frozen from predictors only.")
    print("Primary future metric: held-out MAE.")
    print("Primary future superiority family: accumulated experience vs age + vs true career year.")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
