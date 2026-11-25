from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v07 import (
    basis_values,
    bh_adjust,
    fit_clock_training_model,
    metrics,
    predict_clock,
    predict_creator_baseline,
    sha256_file,
    two_way_clustered_mean_test,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_clock_comparison_v07.yaml").read_text(encoding="utf-8")
)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        compression={"method": "gzip", "mtime": 0},
        lineterminator="\n",
    )


def outcome_short(outcome: str) -> str:
    return {
        "critic_score_year_z": "Critic",
        "audience_score_year_z": "Audience",
    }[outcome]


def model_order():
    return [
        "creator_intercept_only",
        "chronological_age",
        "true_career_year",
        "accumulated_experience",
    ]


def clock_cols():
    return {
        "chronological_age": "age_at_release",
        "true_career_year": "true_career_age_years",
        "accumulated_experience": "prior_qualifying_movie_credits",
    }


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    scope = CFG["scope"]
    cv = CFG["cross_validation"]
    model_cfg = CFG["model"]
    tests_cfg = CFG["formal_tests"]

    verify_hash_manifest(ROOT, ROOT / inp["v06_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    bridge = pd.read_csv(ROOT / inp["v06_cv_bridge"], low_memory=False)
    basis_spec = json.loads((ROOT / inp["v06_basis_spec"]).read_text(encoding="utf-8"))
    reception = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    required_bridge = {
        "person_id", "role", "film_key", "release_year", "cv_fold",
        "age_at_release", "true_career_age_years", "prior_qualifying_movie_credits",
    }
    missing = required_bridge - set(bridge.columns)
    if missing:
        raise KeyError(f"v0.6 CV bridge missing: {sorted(missing)}")

    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        *scope["outcomes"],
    ]
    missing_rec = set(rec_cols) - set(reception.columns)
    if missing_rec:
        raise KeyError(f"Phase 5L v0.2 reception bridge missing: {sorted(missing_rec)}")

    rec = reception[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role keys in reception bridge.")

    x = bridge.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    year_mismatch = (
        pd.to_numeric(x["release_year"], errors="coerce").notna()
        & pd.to_numeric(x["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(x["release_year"], errors="coerce")
            != pd.to_numeric(x["release_year_reception"], errors="coerce")
        )
    )
    if year_mismatch.any():
        raise RuntimeError(f"Release-year mismatch on {int(year_mismatch.sum())} rows.")
    x = x.drop(columns=["release_year_reception"])

    for outcome in scope["outcomes"]:
        x[outcome] = pd.to_numeric(x[outcome], errors="coerce")
    for col in clock_cols().values():
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x["cv_fold"] = pd.to_numeric(x["cv_fold"], errors="raise").astype(int)

    if x.groupby("film_key")["cv_fold"].nunique().max() != 1:
        raise RuntimeError("Film-grouped fold invariant violated after outcome join.")

    prediction_rows = []
    fold_metric_rows = []
    coef_rows = []
    intercept_rows = []
    diag_rows = []

    n_folds = int(cv["n_folds"])
    clocks = clock_cols()

    for role in scope["roles"]:
        rg0 = x[x["role"] == role].copy()
        role_spec = basis_spec["role_clock_specs"][role]

        for outcome in scope["outcomes"]:
            rg = rg0[
                rg0[outcome].notna()
                & rg0[list(clocks.values())].notna().all(axis=1)
            ].copy()

            if len(rg) == 0:
                raise RuntimeError(f"No valid rows for {role}/{outcome}")

            # R2 reference is frozen to the full held-out evaluation population mean
            # for this role/outcome; same denominator for every model.
            r2_reference_mean = float(rg[outcome].mean())

            for fold in range(n_folds):
                train = rg[rg["cv_fold"] != fold].copy()
                test = rg[rg["cv_fold"] == fold].copy()
                if len(test) == 0:
                    raise RuntimeError(f"Empty test fold {fold} for {role}/{outcome}")

                train_people = set(train["person_id"].astype(str))
                unseen = set(test["person_id"].astype(str)) - train_people
                if unseen:
                    raise RuntimeError(
                        f"{role}/{outcome}/fold{fold}: {len(unseen)} unseen test creators"
                    )

                ytest = test[outcome].to_numpy(float)

                # Baseline: creator training mean only.
                pred_base, base_intercepts = predict_creator_baseline(
                    train, test, outcome=outcome
                )
                mm = metrics(ytest, pred_base, r2_reference_mean=r2_reference_mean)
                fold_metric_rows.append({
                    "role": role,
                    "outcome": outcome,
                    "cv_fold": fold,
                    "model": "creator_intercept_only",
                    "n_test_rows": int(len(test)),
                    "n_test_films": int(test["film_key"].nunique()),
                    "n_test_creators": int(test["person_id"].nunique()),
                    **mm,
                })
                for r in base_intercepts.itertuples(index=False):
                    intercept_rows.append({
                        "role": role,
                        "outcome": outcome,
                        "cv_fold": fold,
                        "model": "creator_intercept_only",
                        "person_id": r.person_id,
                        "creator_intercept": float(r.creator_intercept),
                    })

                pred_by_model = {"creator_intercept_only": pred_base}

                # Three equal-complexity clock models.
                for clock_name, predictor in clocks.items():
                    spec = role_spec[clock_name]
                    beta, intercepts, diag = fit_clock_training_model(
                        train,
                        outcome=outcome,
                        predictor=predictor,
                        basis_spec=spec,
                        rank_tolerance=float(model_cfg["rank_tolerance"]),
                    )
                    if len(beta) != int(model_cfg["basis_parameters_per_clock"]):
                        raise RuntimeError(
                            f"{role}/{outcome}/{fold}/{clock_name}: "
                            f"beta length {len(beta)} != frozen basis size"
                        )

                    pred = predict_clock(
                        test,
                        predictor=predictor,
                        basis_spec=spec,
                        beta=beta,
                        intercepts=intercepts,
                    )
                    pred_by_model[clock_name] = pred

                    mm = metrics(ytest, pred, r2_reference_mean=r2_reference_mean)
                    fold_metric_rows.append({
                        "role": role,
                        "outcome": outcome,
                        "cv_fold": fold,
                        "model": clock_name,
                        "n_test_rows": int(len(test)),
                        "n_test_films": int(test["film_key"].nunique()),
                        "n_test_creators": int(test["person_id"].nunique()),
                        **mm,
                    })
                    for j, b in enumerate(beta):
                        coef_rows.append({
                            "role": role,
                            "outcome": outcome,
                            "cv_fold": fold,
                            "clock": clock_name,
                            "basis_term": j + 1,
                            "coefficient": float(b),
                        })
                    for r in intercepts.itertuples(index=False):
                        intercept_rows.append({
                            "role": role,
                            "outcome": outcome,
                            "cv_fold": fold,
                            "model": clock_name,
                            "person_id": r.person_id,
                            "creator_intercept": float(r.creator_intercept),
                        })
                    diag_rows.append({
                        "role": role,
                        "outcome": outcome,
                        "cv_fold": fold,
                        "clock": clock_name,
                        **diag,
                    })

                # One row per held-out person-film with every model prediction.
                test_keys = test[
                    ["person_id", "role", "film_key", "release_year", "cv_fold", outcome]
                ].reset_index(drop=True)
                for i in range(len(test_keys)):
                    row = test_keys.iloc[i]
                    outrow = {
                        "person_id": row["person_id"],
                        "role": role,
                        "film_key": row["film_key"],
                        "release_year": int(row["release_year"]),
                        "cv_fold": fold,
                        "outcome": outcome,
                        "observed": float(row[outcome]),
                    }
                    for m in model_order():
                        pred = float(pred_by_model[m][i])
                        outrow[f"pred__{m}"] = pred
                        outrow[f"abs_error__{m}"] = abs(float(row[outcome]) - pred)
                        outrow[f"sq_error__{m}"] = (float(row[outcome]) - pred) ** 2
                    prediction_rows.append(outrow)

    predictions = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    coefficients = pd.DataFrame(coef_rows)
    intercepts = pd.DataFrame(intercept_rows)
    diagnostics = pd.DataFrame(diag_rows)

    # Every eligible evaluation row must appear exactly once per role/outcome.
    dup = predictions.duplicated(["person_id", "role", "film_key", "outcome"])
    if dup.any():
        raise RuntimeError(f"Duplicate OOF prediction rows: {int(dup.sum())}")

    expected_models = set(model_order())
    if set(fold_metrics["model"]) != expected_models:
        raise RuntimeError("Not all frozen models were evaluated.")

    # Aggregate held-out metrics directly from OOF rows.
    aggregate_rows = []
    for (role, outcome), g in predictions.groupby(["role", "outcome"], sort=True):
        y = g["observed"].to_numpy(float)
        ref = float(np.mean(y))
        for model in model_order():
            pred = g[f"pred__{model}"].to_numpy(float)
            mm = metrics(y, pred, r2_reference_mean=ref)
            aggregate_rows.append({
                "role": role,
                "outcome": outcome,
                "model": model,
                "n_oof_rows": int(len(g)),
                "n_unique_films": int(g["film_key"].nunique()),
                "n_unique_creators": int(g["person_id"].nunique()),
                **mm,
            })
    aggregate_metrics = pd.DataFrame(aggregate_rows)

    # Formal MAE superiority tests.
    primary_rows = []
    secondary_rows = []
    comparison_specs = [
        (
            "accumulated_experience",
            "chronological_age",
            "primary",
            "accumulated_experience_minus_chronological_age",
        ),
        (
            "accumulated_experience",
            "true_career_year",
            "primary",
            "accumulated_experience_minus_true_career_year",
        ),
        (
            "true_career_year",
            "chronological_age",
            "secondary",
            "true_career_year_minus_chronological_age",
        ),
    ]

    for role in scope["roles"]:
        for outcome in scope["outcomes"]:
            g = predictions[
                (predictions["role"] == role)
                & (predictions["outcome"] == outcome)
            ].copy()

            for first, second, family, label in comparison_specs:
                diff = (
                    g[f"abs_error__{first}"].to_numpy(float)
                    - g[f"abs_error__{second}"].to_numpy(float)
                )
                res = two_way_clustered_mean_test(
                    diff,
                    g["person_id"].astype(str),
                    g["film_key"].astype(str),
                )

                mae_first = float(g[f"abs_error__{first}"].mean())
                mae_second = float(g[f"abs_error__{second}"].mean())
                row = {
                    "family": family,
                    "comparison": label,
                    "first_model": first,
                    "second_model": second,
                    "role": role,
                    "outcome": outcome,
                    "mae_first": mae_first,
                    "mae_second": mae_second,
                    "mean_absolute_error_difference": res["mean_loss_difference"],
                    "percent_mae_change_vs_second": (
                        100.0 * res["mean_loss_difference"] / mae_second
                        if mae_second != 0 else np.nan
                    ),
                    "negative_favors_first_model": True,
                    **{k: v for k, v in res.items() if k != "mean_loss_difference"},
                }
                (primary_rows if family == "primary" else secondary_rows).append(row)

    primary_tests = pd.DataFrame(primary_rows)
    secondary_tests = pd.DataFrame(secondary_rows)

    primary_tests["p_adjust_bh_12"] = bh_adjust(primary_tests["p_value"])
    primary_tests["significant_bh05"] = primary_tests["p_adjust_bh_12"] < float(tests_cfg["alpha"])
    primary_tests["first_model_better_direction"] = (
        primary_tests["mean_absolute_error_difference"] < 0
    )
    primary_tests["first_model_superior_bh05"] = (
        primary_tests["first_model_better_direction"]
        & primary_tests["significant_bh05"]
    )

    secondary_tests["p_adjust_bh_6"] = bh_adjust(secondary_tests["p_value"])
    secondary_tests["significant_bh05"] = secondary_tests["p_adjust_bh_6"] < float(tests_cfg["alpha"])
    secondary_tests["first_model_better_direction"] = (
        secondary_tests["mean_absolute_error_difference"] < 0
    )
    secondary_tests["first_model_superior_bh05"] = (
        secondary_tests["first_model_better_direction"]
        & secondary_tests["significant_bh05"]
    )

    join_audit = {
        "version": CFG["version"],
        "v06_cv_bridge_rows": int(len(bridge)),
        "joined_rows": int(len(x)),
        "release_year_mismatches": int(year_mismatch.sum()),
        "outcome_coverage": {
            outcome: float(x[outcome].notna().mean())
            for outcome in scope["outcomes"]
        },
        "same_film_single_fold_after_join": bool(
            x.groupby("film_key")["cv_fold"].nunique().max() == 1
        ),
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.7",
        "status": "FORMAL_CROSS_VALIDATED_CLOCK_COMPARISON",
        "question": (
            "Does accumulated prior-film experience organize held-out within-creator "
            "reception better than chronological age or reconstructed elapsed career years "
            "under equal-complexity clock representations?"
        ),
        "outcomes": scope["outcomes"],
        "cv": {
            "folds": int(cv["n_folds"]),
            "group": "film_key",
            "same_film_never_crosses_train_test": True,
            "creator_intercepts_estimated_from_training_only": True,
        },
        "models": {
            "baseline": "creator training-fold mean",
            "chronological_age": "creator FE + frozen four-parameter age basis",
            "true_career_year": "creator FE + frozen four-parameter true-career-year basis",
            "accumulated_experience": "creator FE + frozen four-parameter prior-credit basis",
        },
        "basis": "Phase 5M v0.6 predictor-only frozen role-specific four-parameter piecewise-linear basis",
        "primary_metric": "held-out MAE",
        "secondary_metrics": ["held-out RMSE", "held-out R2"],
        "formal_primary_family": (
            "experience-age and experience-career MAE differences, 12 tests, "
            "two-way creator+film clustered inference, BH corrected"
        ),
        "formal_secondary_family": (
            "true-career-year versus chronological-age MAE differences, 6 tests, "
            "two-way creator+film clustered inference, BH corrected"
        ),
        "interpretation_boundary": (
            "A clock is called superior only when it has lower out-of-fold MAE and the "
            "paired loss difference survives the frozen multiplicity correction. This is "
            "predictive/organizational superiority, not causal-mechanism identification."
        ),
        "causal_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v06_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v06_film_folds_used_without_modification": True,
        "v06_basis_spec_used_without_modification": True,
        "all_clock_models_four_parameters": bool(
            (diagnostics["basis_columns"] == int(model_cfg["basis_parameters_per_clock"])).all()
        ),
        "all_within_basis_full_rank": bool(
            (diagnostics["within_basis_rank"] == int(model_cfg["basis_parameters_per_clock"])).all()
        ),
        "creator_intercepts_training_only": True,
        "same_film_single_fold_verified": True,
        "primary_metric_mae": True,
        "primary_12_test_family_used": True,
        "secondary_6_test_family_used": True,
        "two_way_creator_film_clustered_loss_inference": True,
        "bh_multiplicity_used": True,
        "causal_claims_allowed": False,
    }

    # Compact summary.
    summary_rows = []
    for role in scope["roles"]:
        for outcome in scope["outcomes"]:
            am = aggregate_metrics[
                (aggregate_metrics["role"] == role)
                & (aggregate_metrics["outcome"] == outcome)
            ].set_index("model")

            ea = primary_tests[
                (primary_tests["role"] == role)
                & (primary_tests["outcome"] == outcome)
                & (
                    primary_tests["comparison"]
                    == "accumulated_experience_minus_chronological_age"
                )
            ].iloc[0]
            ec = primary_tests[
                (primary_tests["role"] == role)
                & (primary_tests["outcome"] == outcome)
                & (
                    primary_tests["comparison"]
                    == "accumulated_experience_minus_true_career_year"
                )
            ].iloc[0]
            ca = secondary_tests[
                (secondary_tests["role"] == role)
                & (secondary_tests["outcome"] == outcome)
            ].iloc[0]

            summary_rows.append({
                "role": role,
                "outcome": outcome,
                "mae": {
                    m: float(am.loc[m, "mae"]) for m in model_order()
                },
                "experience_vs_age": {
                    "mae_difference": float(ea["mean_absolute_error_difference"]),
                    "percent_change": float(ea["percent_mae_change_vs_second"]),
                    "p_bh": float(ea["p_adjust_bh_12"]),
                    "experience_superior_bh05": bool(ea["first_model_superior_bh05"]),
                },
                "experience_vs_career": {
                    "mae_difference": float(ec["mean_absolute_error_difference"]),
                    "percent_change": float(ec["percent_mae_change_vs_second"]),
                    "p_bh": float(ec["p_adjust_bh_12"]),
                    "experience_superior_bh05": bool(ec["first_model_superior_bh05"]),
                },
                "career_vs_age": {
                    "mae_difference": float(ca["mean_absolute_error_difference"]),
                    "percent_change": float(ca["percent_mae_change_vs_second"]),
                    "p_bh": float(ca["p_adjust_bh_6"]),
                    "career_superior_bh05": bool(ca["first_model_superior_bh05"]),
                },
            })

    summary = {
        "version": CFG["version"],
        "role_outcome_results": summary_rows,
        "primary_experience_superiority_count": int(
            primary_tests["first_model_superior_bh05"].sum()
        ),
        "primary_test_count": int(len(primary_tests)),
        "secondary_career_over_age_superiority_count": int(
            secondary_tests["first_model_superior_bh05"].sum()
        ),
        "causal_claims_made": 0,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k not in {"report_dir", "figure_dir"}
    }
    figdir = ROOT / out["figure_dir"]

    write_csv_gz(paths["predictions"], predictions)
    write_csv(paths["fold_metrics"], fold_metrics)
    write_csv(paths["aggregate_metrics"], aggregate_metrics)
    write_csv(paths["primary_tests"], primary_tests)
    write_csv(paths["secondary_tests"], secondary_tests)
    write_csv(paths["coefficient_audit"], coefficients)
    write_csv_gz(paths["creator_intercept_audit"], intercepts)
    write_csv(paths["model_diagnostics"], diagnostics)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    # Figure 1: MAE by clock.
    figdir.mkdir(parents=True, exist_ok=True)
    fig1 = figdir / "phase5m_v07_clock_mae_comparison.png"
    p = aggregate_metrics[
        aggregate_metrics["model"].isin(
            ["chronological_age", "true_career_year", "accumulated_experience"]
        )
    ].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
    )
    labels = list(dict.fromkeys(p["label"].tolist()))
    models = ["chronological_age", "true_career_year", "accumulated_experience"]
    offsets = {"chronological_age": -0.18, "true_career_year": 0.0, "accumulated_experience": 0.18}
    ypos = {lab: i for i, lab in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(10, 6))
    for m in models:
        d = p[p["model"] == m]
        yy = [ypos[v] + offsets[m] for v in d["label"]]
        ax.scatter(d["mae"], yy, label=m.replace("_", " ").title())
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Out-of-fold MAE (release-year-standardized score units; lower is better)")
    ax.set_title("Phase 5M v0.7 formal clock comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: primary experience superiority tests.
    fig2 = figdir / "phase5m_v07_experience_superiority_forest.png"
    q = primary_tests.copy()
    q["label"] = (
        q["role"].str.title()
        + " / "
        + q["outcome"].map({
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
        + " | "
        + q["second_model"].map({
            "chronological_age": "vs Age",
            "true_career_year": "vs Career Years",
        })
    )
    q = q.reset_index(drop=True)
    y = np.arange(len(q))
    xerr_center = q["mean_absolute_error_difference"].to_numpy(float)
    lo = q["ci95_low"].to_numpy(float)
    hi = q["ci95_high"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.errorbar(
        xerr_center, y,
        xerr=[xerr_center - lo, hi - xerr_center],
        fmt="o", capsize=3,
    )
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, q["label"])
    ax.set_xlabel("Experience MAE − comparator MAE (negative favors experience)")
    ax.set_title("Accumulated-experience clock superiority tests")
    fig.tight_layout()
    fig.savefig(fig2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    complete = (
        "PASS — Phase 5M v0.7 formal cross-validated clock comparison complete.\n"
        "Film-grouped five-fold CV: YES\n"
        "Equal four-parameter clock bases: YES\n"
        "Creator intercepts estimated from training only: YES\n"
        "Primary metric: held-out MAE\n"
        f"Primary superiority tests: {len(primary_tests)}\n"
        f"Experience-superior BH-significant comparisons: "
        f"{int(primary_tests['first_model_superior_bh05'].sum())}/{len(primary_tests)}\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["predictions"], paths["fold_metrics"], paths["aggregate_metrics"],
        paths["primary_tests"], paths["secondary_tests"], paths["coefficient_audit"],
        paths["creator_intercept_audit"], paths["model_diagnostics"],
        paths["join_audit"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"], fig1, fig2,
    ]
    write_json(paths["hashes"], {
        "version": CFG["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in hash_targets
        },
    })

    print("PASS — Phase 5M v0.7 formal cross-validated clock comparison complete.")
    print("")
    print("AGGREGATE HELD-OUT MAE — lower is better")
    for role in scope["roles"]:
        for outcome in scope["outcomes"]:
            d = aggregate_metrics[
                (aggregate_metrics["role"] == role)
                & (aggregate_metrics["outcome"] == outcome)
            ].set_index("model")
            print(
                f"{role.title()} / {outcome}: "
                f"baseline={d.loc['creator_intercept_only','mae']:.5f}; "
                f"age={d.loc['chronological_age','mae']:.5f}; "
                f"career={d.loc['true_career_year','mae']:.5f}; "
                f"experience={d.loc['accumulated_experience','mae']:.5f}"
            )

    print("")
    print("PRIMARY SUPERIORITY — experience MAE minus comparator MAE")
    print("(negative = accumulated experience predicts better)")
    for _, r in primary_tests.iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']} / "
            f"experience vs {r['second_model']}: "
            f"ΔMAE={r['mean_absolute_error_difference']:+.6f} "
            f"({r['percent_mae_change_vs_second']:+.3f}%); "
            f"95% CI {r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}; "
            f"BH p={r['p_adjust_bh_12']:.6g}; "
            f"superior={bool(r['first_model_superior_bh05'])}"
        )

    print("")
    print("SECONDARY — true career year MAE minus chronological age MAE")
    print("(negative = reconstructed career-year clock predicts better)")
    for _, r in secondary_tests.iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"ΔMAE={r['mean_absolute_error_difference']:+.6f} "
            f"({r['percent_mae_change_vs_second']:+.3f}%); "
            f"95% CI {r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}; "
            f"BH p={r['p_adjust_bh_6']:.6g}; "
            f"career superior={bool(r['first_model_superior_bh05'])}"
        )

    print("")
    print(
        f"Experience-superior primary comparisons: "
        f"{int(primary_tests['first_model_superior_bh05'].sum())}/{len(primary_tests)}"
    )
    print("Interpretation: predictive/organizational clock comparison, not causal mechanism.")
    print("Causal claims made: 0")
    print("Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
