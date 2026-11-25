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

from dmc_thesis.phase5m_v12 import (
    AGE_BANDS,
    category_dummies,
    fit_weighted_absorbed_reception,
)
from dmc_thesis.phase5m_v14 import (
    bh_adjust,
    bool_from_roundtrip,
    build_sparse_propensity_matrix,
    fit_sparse_logistic,
    sha256_file,
    verify_hash_manifest,
    weight_summary,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_bounded_ipcw_sensitivity_v14.yaml").read_text(encoding="utf-8")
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


def trajectory_design(g):
    return pd.concat([
        category_dummies(
            g["experience_stage"],
            categories=["novice", "established", "veteran"],
            reference="established",
        ),
        category_dummies(
            g["age_band"],
            categories=AGE_BANDS,
            reference="40-44",
            prefix="ageband__",
        ),
    ], axis=1)


def get_novice(coef):
    r = coef[coef["term"] == "novice"]
    if len(r) != 1:
        raise RuntimeError("Expected exactly one novice coefficient.")
    return r.iloc[0]


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    pcfg = CFG["propensity"]
    wcfg = CFG["weights"]
    tcfg = CFG["trajectory"]
    dcfg = CFG["diagnostics"]

    verify_hash_manifest(ROOT, ROOT / inp["v11_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v12_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v13_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    v13_summary = json.loads((ROOT / inp["v13_summary"]).read_text(encoding="utf-8"))
    if not bool(v13_summary.get("ready_for_v14", False)):
        raise RuntimeError("Phase 5M v1.3 did not authorize v1.4.")

    target = pd.read_csv(ROOT / inp["v11_target_bridge"], low_memory=False)
    selection = pd.read_csv(ROOT / inp["v11_selection_year_bridge"], low_memory=False)
    v12_compare = pd.read_csv(ROOT / inp["v12_novice_comparison"], low_memory=False)
    rec = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    # Join current-film reception to the exact v1.1/v1.2 target ledger.
    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        "critic_score_year_z", "audience_score_year_z",
    ]
    rec = rec[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role reception keys.")

    target = target.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    mismatch = (
        pd.to_numeric(target["release_year"], errors="coerce").notna()
        & pd.to_numeric(target["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(target["release_year"], errors="coerce")
            != pd.to_numeric(target["release_year_reception"], errors="coerce")
        )
    )
    if mismatch.any():
        raise RuntimeError(f"Release-year mismatch on {int(mismatch.sum())} target rows.")
    target = target.drop(columns=["release_year_reception"])
    target["v12_primary_target_row"] = (
        target["v12_primary_target_row"].astype(str).str.casefold().eq("true")
    )

    # Prior creator-role-year mean reception, exactly as in v1.2.
    year_rec = (
        rec.groupby(["person_id", "role", "release_year"], as_index=False)
        .agg(
            prior_mean_critic_score_year_z=("critic_score_year_z", "mean"),
            prior_mean_audience_score_year_z=("audience_score_year_z", "mean"),
            prior_reception_films_in_year=("film_key", "nunique"),
        )
        .rename(columns={"release_year": "prior_release_year"})
    )
    selection = selection.merge(
        year_rec,
        on=["person_id", "role", "prior_release_year"],
        how="left",
        validate="one_to_one",
    )
    selection["prior_continue_within_5y"] = bool_from_roundtrip(
        selection["prior_continue_within_5y"]
    )
    selection["prior_continue_binary"] = (
        selection["prior_continue_within_5y"].astype(int)
    )

    needed_prior = [
        "prior_mean_critic_score_year_z",
        "prior_mean_audience_score_year_z",
        "prior_experience_stage",
        "prior_age_band",
        "prior_true_career_stage",
    ]
    if selection[needed_prior].isna().any().any():
        raise RuntimeError("Missing prior selection predictors after reception join.")

    source_cfg = CFG["scope"]["sources"]
    C_values = [float(c) for c in pcfg["C_values"]]
    primary_C = float(pcfg["primary_C"])
    prob_lo, prob_hi = [float(v) for v in pcfg["probability_numeric_clip"]]
    qlo, qhi = [float(v) for v in wcfg["primary_truncation_quantiles"]]
    q5lo, q5hi = [float(v) for v in wcfg["sensitivity_truncation_quantiles"]]

    prop_diag_rows = []
    probability_frames = []
    weight_diag_rows = []
    target_weight_frames = []

    for role in CFG["scope"]["roles"]:
        srisk = selection[selection["role"] == role].copy().reset_index(drop=True)
        y = srisk["prior_continue_binary"].to_numpy(int)

        for source, scfg in source_cfg.items():
            for C in C_values:
                # Denominator includes lagged same-source reception.
                Xden, den_meta = build_sparse_propensity_matrix(
                    srisk,
                    reception_col=scfg["prior_year_mean_column"],
                    experience_categories=pcfg["nuisance_categories"]["experience"],
                    age_categories=pcfg["nuisance_categories"]["age_band"],
                    career_categories=pcfg["nuisance_categories"]["true_career_stage"],
                )
                den_model, pden_raw, den_diag = fit_sparse_logistic(
                    Xden, y,
                    C=C,
                    solver=pcfg["solver"],
                    max_iter=int(pcfg["max_iter"]),
                    tol=float(pcfg["tolerance"]),
                    fit_intercept=bool(pcfg["fit_intercept"]),
                    random_state=int(pcfg["random_state"]),
                )

                # Numerator omits lagged reception.
                Xnum, num_meta = build_sparse_propensity_matrix(
                    srisk,
                    reception_col=None,
                    experience_categories=pcfg["nuisance_categories"]["experience"],
                    age_categories=pcfg["nuisance_categories"]["age_band"],
                    career_categories=pcfg["nuisance_categories"]["true_career_stage"],
                )
                num_model, pnum_raw, num_diag = fit_sparse_logistic(
                    Xnum, y,
                    C=C,
                    solver=pcfg["solver"],
                    max_iter=int(pcfg["max_iter"]),
                    tol=float(pcfg["tolerance"]),
                    fit_intercept=bool(pcfg["fit_intercept"]),
                    random_state=int(pcfg["random_state"]),
                )

                pden = np.clip(pden_raw, prob_lo, prob_hi)
                pnum = np.clip(pnum_raw, prob_lo, prob_hi)

                for model_name, diag, meta in [
                    ("denominator", den_diag, den_meta),
                    ("numerator", num_diag, num_meta),
                ]:
                    prop_diag_rows.append({
                        "role": role,
                        "source": source,
                        "C": C,
                        "model": model_name,
                        "n_rows": int(len(srisk)),
                        "events": int(y.sum()),
                        "nonevents": int(len(y) - y.sum()),
                        "event_rate": float(y.mean()),
                        "n_features": int(meta["n_features"]),
                        "n_creator_levels": int(meta["n_creator_levels"]),
                        "n_year_levels": int(meta["n_year_levels"]),
                        **diag,
                    })

                probs = srisk[
                    ["person_id", "role", "prior_release_year", "prior_continue_binary"]
                ].copy()
                probs["source"] = source
                probs["C"] = C
                probs["p_den_raw"] = pden_raw
                probs["p_num_raw"] = pnum_raw
                probs["p_den"] = pden
                probs["p_num"] = pnum
                probs["stabilized_weight_raw"] = np.where(
                    probs["prior_continue_binary"].eq(1),
                    probs["p_num"] / probs["p_den"],
                    np.nan,
                )
                probability_frames.append(probs)

                contw = probs[probs["prior_continue_binary"].eq(1)].copy()
                raw = contw["stabilized_weight_raw"].to_numpy(float)
                primary_bounds = np.quantile(raw, [qlo, qhi])
                sens_bounds = np.quantile(raw, [q5lo, q5hi])
                contw["weight_primary_1_99"] = np.clip(
                    raw, primary_bounds[0], primary_bounds[1]
                )
                contw["weight_sensitivity_5_95"] = np.clip(
                    raw, sens_bounds[0], sens_bounds[1]
                )

                tw = target[
                    (target["role"] == role)
                    & target["v12_primary_target_row"]
                ].copy()
                tw = tw.merge(
                    contw[
                        [
                            "person_id", "role", "prior_release_year",
                            "stabilized_weight_raw",
                            "weight_primary_1_99",
                            "weight_sensitivity_5_95",
                        ]
                    ],
                    on=["person_id", "role", "prior_release_year"],
                    how="left",
                    validate="many_to_one",
                )
                if tw[
                    ["weight_primary_1_99", "weight_sensitivity_5_95"]
                ].isna().any().any():
                    raise RuntimeError(f"Missing target weights {role}/{source}/C={C}")
                tw["source"] = source
                tw["C"] = C
                target_weight_frames.append(tw)

                pden_q = np.quantile(pden, [0.01, 0.50, 0.99])
                pnum_q = np.quantile(pnum, [0.01, 0.50, 0.99])
                raw_sum = weight_summary(raw)
                pri_sum = weight_summary(tw["weight_primary_1_99"])
                sen_sum = weight_summary(tw["weight_sensitivity_5_95"])

                den_low_share = float(np.mean(pden < 0.05))
                den_high_share = float(np.mean(pden > 0.95))
                converged = bool(den_diag["converged_without_warning"]) and bool(
                    num_diag["converged_without_warning"]
                )
                reasons = []
                if den_low_share > float(
                    dcfg["warn_if_denominator_probability_below_0_05_share_gt"]
                ):
                    reasons.append("den_probability_below_0_05_share_gt_10pct")
                if raw_sum["p99"] > float(dcfg["warn_if_raw_weight_p99_gt"]):
                    reasons.append("raw_weight_p99_gt_10")
                if pri_sum["ess_fraction"] < float(
                    dcfg["warn_if_primary_ess_fraction_lt"]
                ):
                    reasons.append("primary_ess_fraction_lt_50pct")
                if not converged:
                    reasons.append("logistic_convergence_warning")

                weight_diag_rows.append({
                    "role": role,
                    "source": source,
                    "C": C,
                    "selection_risk_rows": int(len(srisk)),
                    "selection_events": int(y.sum()),
                    "selection_nonevents": int(len(y) - y.sum()),
                    "target_rows": int(len(tw)),
                    "target_creators": int(tw["person_id"].nunique()),
                    "target_films": int(tw["film_key"].nunique()),
                    "den_probability_min": float(np.min(pden)),
                    "den_probability_p01": float(pden_q[0]),
                    "den_probability_p50": float(pden_q[1]),
                    "den_probability_p99": float(pden_q[2]),
                    "den_probability_max": float(np.max(pden)),
                    "num_probability_min": float(np.min(pnum)),
                    "num_probability_p01": float(pnum_q[0]),
                    "num_probability_p50": float(pnum_q[1]),
                    "num_probability_p99": float(pnum_q[2]),
                    "num_probability_max": float(np.max(pnum)),
                    "den_probability_below_0_05_share": den_low_share,
                    "den_probability_above_0_95_share": den_high_share,
                    "raw_weight_min": raw_sum["min"],
                    "raw_weight_p01": raw_sum["p01"],
                    "raw_weight_p50": raw_sum["p50"],
                    "raw_weight_p99": raw_sum["p99"],
                    "raw_weight_max": raw_sum["max"],
                    "primary_truncation_lower": float(primary_bounds[0]),
                    "primary_truncation_upper": float(primary_bounds[1]),
                    "primary_weight_min": pri_sum["min"],
                    "primary_weight_p50": pri_sum["p50"],
                    "primary_weight_max": pri_sum["max"],
                    "primary_weight_ess": pri_sum["ess"],
                    "primary_weight_ess_fraction": pri_sum["ess_fraction"],
                    "sensitivity_truncation_lower": float(sens_bounds[0]),
                    "sensitivity_truncation_upper": float(sens_bounds[1]),
                    "sensitivity_weight_ess": sen_sum["ess"],
                    "sensitivity_weight_ess_fraction": sen_sum["ess_fraction"],
                    "den_converged_without_warning": bool(
                        den_diag["converged_without_warning"]
                    ),
                    "num_converged_without_warning": bool(
                        num_diag["converged_without_warning"]
                    ),
                    "diagnostic_warning": bool(reasons),
                    "warning_reasons": "|".join(reasons),
                })

    prop_diag = pd.DataFrame(prop_diag_rows)
    probabilities = pd.concat(probability_frames, ignore_index=True)
    weight_diag = pd.DataFrame(weight_diag_rows)
    target_weights = pd.concat(target_weight_frames, ignore_index=True)

    # Refit same target unweighted once per role/source and then bounded-IPCW variants.
    trajectory_rows = []
    trajectory_diag_rows = []
    comparison_rows = []

    for role in CFG["scope"]["roles"]:
        for source, scfg in source_cfg.items():
            g0 = target_weights[
                (target_weights["role"] == role)
                & (target_weights["source"] == source)
                & np.isclose(target_weights["C"].astype(float), primary_C)
            ].copy()
            outcome = scfg["current_outcome_column"]
            g0[outcome] = pd.to_numeric(g0[outcome], errors="coerce")
            g0 = g0[
                g0[outcome].notna()
                & g0["experience_stage"].notna()
                & g0["age_band"].notna()
            ].copy()
            design0 = trajectory_design(g0)

            unweighted_coef, unweighted_diag = fit_weighted_absorbed_reception(
                g0,
                outcome=outcome,
                design=design0,
                weights=np.ones(len(g0)),
                target_terms=["novice"],
                tol=1e-10,
                max_iter=10000,
            )
            unweighted_coef.insert(0, "C", np.nan)
            unweighted_coef.insert(0, "source", source)
            unweighted_coef.insert(0, "role", role)
            unweighted_coef.insert(0, "estimator", "unweighted_same_target_reference")
            trajectory_rows.append(unweighted_coef)
            trajectory_diag_rows.append({
                "role": role, "source": source, "C": np.nan,
                "estimator": "unweighted_same_target_reference",
                **unweighted_diag,
            })
            u = get_novice(unweighted_coef)

            # Validate exact unweighted reference against frozen v1.2 output.
            v12r = v12_compare[
                (v12_compare["role"] == role)
                & (v12_compare["source"] == source)
            ]
            if len(v12r) != 1:
                raise RuntimeError(f"Missing v1.2 comparison row {role}/{source}")
            v12r = v12r.iloc[0]
            if abs(
                float(u["estimate"])
                - float(v12r["unweighted_same_target_estimate_z"])
            ) > 1e-10:
                raise RuntimeError(
                    f"Unweighted same-target coefficient does not reproduce v1.2 "
                    f"for {role}/{source}."
                )

            estimates = {
                "unweighted_same_target_reference": u,
            }

            for C in C_values:
                g = target_weights[
                    (target_weights["role"] == role)
                    & (target_weights["source"] == source)
                    & np.isclose(target_weights["C"].astype(float), C)
                ].copy()
                g[outcome] = pd.to_numeric(g[outcome], errors="coerce")
                g = g[
                    g[outcome].notna()
                    & g["experience_stage"].notna()
                    & g["age_band"].notna()
                ].copy()
                design = trajectory_design(g)

                coef, diag = fit_weighted_absorbed_reception(
                    g,
                    outcome=outcome,
                    design=design,
                    weights=g["weight_primary_1_99"].to_numpy(float),
                    target_terms=["novice"],
                    tol=1e-10,
                    max_iter=10000,
                )
                est_name = (
                    "logistic_C1_primary_1_99" if np.isclose(C, 1.0)
                    else "logistic_C0_1_primary_1_99" if np.isclose(C, 0.1)
                    else "logistic_C10_primary_1_99"
                )
                coef.insert(0, "C", C)
                coef.insert(0, "source", source)
                coef.insert(0, "role", role)
                coef.insert(0, "estimator", est_name)
                trajectory_rows.append(coef)
                trajectory_diag_rows.append({
                    "role": role, "source": source, "C": C,
                    "estimator": est_name, **diag,
                })
                estimates[est_name] = get_novice(coef)

                if np.isclose(C, primary_C):
                    coef5, diag5 = fit_weighted_absorbed_reception(
                        g,
                        outcome=outcome,
                        design=design,
                        weights=g["weight_sensitivity_5_95"].to_numpy(float),
                        target_terms=["novice"],
                        tol=1e-10,
                        max_iter=10000,
                    )
                    name5 = "logistic_C1_sensitivity_5_95"
                    coef5.insert(0, "C", C)
                    coef5.insert(0, "source", source)
                    coef5.insert(0, "role", role)
                    coef5.insert(0, "estimator", name5)
                    trajectory_rows.append(coef5)
                    trajectory_diag_rows.append({
                        "role": role, "source": source, "C": C,
                        "estimator": name5, **diag5,
                    })
                    estimates[name5] = get_novice(coef5)

            comparison_rows.append({
                "role": role,
                "source": source,
                "v12_unweighted_estimate_z": float(
                    v12r["unweighted_same_target_estimate_z"]
                ),
                "v12_unweighted_p_bh_6": float(
                    v12r["unweighted_same_target_p_bh_6"]
                ),
                "v12_FE_LPM_IPCW_estimate_z": float(
                    v12r["ipcw_primary_estimate_z"]
                ),
                "v12_FE_LPM_IPCW_p_bh_6": float(
                    v12r["ipcw_primary_p_bh_6"]
                ),
                "v14_unweighted_reproduced_estimate_z": float(u["estimate"]),
                "logistic_C1_primary_estimate_z": float(
                    estimates["logistic_C1_primary_1_99"]["estimate"]
                ),
                "logistic_C1_primary_ci95_low_z": float(
                    estimates["logistic_C1_primary_1_99"]["ci95_low"]
                ),
                "logistic_C1_primary_ci95_high_z": float(
                    estimates["logistic_C1_primary_1_99"]["ci95_high"]
                ),
                "logistic_C1_primary_p": float(
                    estimates["logistic_C1_primary_1_99"]["p_value"]
                ),
                "logistic_C1_5_95_estimate_z": float(
                    estimates["logistic_C1_sensitivity_5_95"]["estimate"]
                ),
                "logistic_C0_1_primary_estimate_z": float(
                    estimates["logistic_C0_1_primary_1_99"]["estimate"]
                ),
                "logistic_C10_primary_estimate_z": float(
                    estimates["logistic_C10_primary_1_99"]["estimate"]
                ),
                "C1_minus_unweighted_change_z_descriptive": float(
                    estimates["logistic_C1_primary_1_99"]["estimate"] - u["estimate"]
                ),
                "C0_1_minus_unweighted_change_z_descriptive": float(
                    estimates["logistic_C0_1_primary_1_99"]["estimate"] - u["estimate"]
                ),
                "C10_minus_unweighted_change_z_descriptive": float(
                    estimates["logistic_C10_primary_1_99"]["estimate"] - u["estimate"]
                ),
            })

    trajectory = pd.concat(trajectory_rows, ignore_index=True)
    trajectory_diag = pd.DataFrame(trajectory_diag_rows)
    comparison = pd.DataFrame(comparison_rows)

    comparison["logistic_C1_primary_p_bh_6"] = bh_adjust(
        comparison["logistic_C1_primary_p"]
    )
    comparison["logistic_C1_primary_significant_bh05"] = (
        comparison["logistic_C1_primary_p_bh_6"] < 0.05
    )

    primary_wd = weight_diag[np.isclose(weight_diag["C"].astype(float), primary_C)].copy()
    warning_count = int(primary_wd["diagnostic_warning"].sum())

    join_audit = {
        "version": CFG["version"],
        "v13_ready_for_v14": True,
        "current_target_release_year_mismatches": int(mismatch.sum()),
        "selection_risk_rows": int(len(selection)),
        "target_primary_rows": int(target["v12_primary_target_row"].sum()),
        "propensity_models_fit": int(len(prop_diag)),
        "trajectory_models_fit": int(
            trajectory[["role", "source", "estimator"]].drop_duplicates().shape[0]
        ),
        "unweighted_reference_reproduced_v12_exactly": True,
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.4",
        "status": "BOUNDED_LOGISTIC_ONE_STEP_IPCW_MODEL_FORM_SENSITIVITY",
        "timing": (
            "Post-v1.2 robustness branch authorized by v1.2's predeclared denominator "
            "clipping diagnostic and frozen in v1.3 before these logistic weights were fit."
        ),
        "propensity": (
            "Sparse L2 logistic with full one-hot creator, prior-year, experience-stage, "
            "age-band, and true-career-stage nuisance effects. Denominator adds lagged "
            "same-source creator-role-year mean reception z; numerator omits reception."
        ),
        "penalties": {
            "primary_C": primary_C,
            "sensitivities": [0.1, 10.0],
            "same_C_numerator_denominator": True,
        },
        "weights": (
            "One-step stabilized continuer weight p_num/p_den. Primary 1/99 truncation; "
            "C=1 also reports 5/95 truncation sensitivity."
        ),
        "trajectory": (
            "Exact v1.2 target rows and exact v1.2 trajectory specification. The v1.4 "
            "unweighted coefficient is required to reproduce the v1.2 unweighted result."
        ),
        "primary_inference": (
            "C=1, 1/99 bounded-IPCW novice-vs-established coefficient with two-way "
            "creator/film clustered covariance and BH correction across six role/source cells."
        ),
        "coefficient_change_boundary": (
            "Weighted-minus-unweighted changes and differences across C values are descriptive."
        ),
        "positivity_boundary": (
            "Warnings concern denominator probabilities below .05, raw weight p99 above 10, "
            "ESS below 50%, or logistic convergence warnings."
        ),
        "full_marginal_structural_model": False,
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v11_hash_manifest_verified": True,
        "v12_hash_manifest_verified": True,
        "v13_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v13_authorization_respected": True,
        "exact_v12_target_rows_used": True,
        "v12_unweighted_reference_reproduced_exactly": True,
        "bounded_logistic_propensity_used": True,
        "sparse_creator_and_year_one_hot_used": True,
        "L2_penalty_used": True,
        "primary_C_1_used": True,
        "C_0_1_and_10_sensitivities_used": True,
        "same_C_numerator_denominator": True,
        "one_step_non_cumulative_weights": True,
        "primary_1_99_truncation_used": True,
        "C1_5_95_sensitivity_used": True,
        "same_trajectory_spec_as_v12": True,
        "two_way_creator_film_clustered_trajectory_inference": True,
        "primary_C1_bh_six_test_family_used": True,
        "weighted_minus_unweighted_change_formally_tested": False,
        "full_msm_claim_allowed": False,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "primary_C1_warning_cells": warning_count,
        "primary_C1_novice_results": [
            {
                "role": r["role"],
                "source": r["source"],
                "unweighted_estimate_z": float(r["v14_unweighted_reproduced_estimate_z"]),
                "v12_FE_LPM_IPCW_estimate_z": float(r["v12_FE_LPM_IPCW_estimate_z"]),
                "logistic_C1_estimate_z": float(r["logistic_C1_primary_estimate_z"]),
                "logistic_C1_p_bh": float(r["logistic_C1_primary_p_bh_6"]),
                "C1_minus_unweighted_change_z_descriptive": float(
                    r["C1_minus_unweighted_change_z_descriptive"]
                ),
                "C0_1_estimate_z": float(r["logistic_C0_1_primary_estimate_z"]),
                "C10_estimate_z": float(r["logistic_C10_primary_estimate_z"]),
            }
            for _, r in comparison.iterrows()
        ],
        "causal_claims_made": 0,
        "full_msm_claim_made": False,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k not in {"report_dir", "figure_dir"}
    }
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["propensity_diagnostics"], prop_diag)
    write_csv_gz(paths["propensity_probabilities"], probabilities)
    write_csv(paths["weight_diagnostics"], weight_diag)
    write_csv_gz(paths["target_weights"], target_weights)
    write_csv(paths["trajectory_coefficients"], trajectory)
    write_csv(paths["trajectory_model_diagnostics"], trajectory_diag)
    write_csv(paths["novice_comparison"], comparison)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    # Figure 1: coefficient comparison.
    figdir.mkdir(parents=True, exist_ok=True)
    fig1 = figdir / "phase5m_v14_bounded_ipcw_novice_comparison.png"
    labels = (comparison["role"].str.title() + " / " + comparison["source"].str.title()).tolist()
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(comparison["v14_unweighted_reproduced_estimate_z"], y - 0.18, label="Unweighted")
    ax.scatter(comparison["v12_FE_LPM_IPCW_estimate_z"], y - 0.06, label="v1.2 FE-LPM IPCW")
    ax.scatter(comparison["logistic_C1_primary_estimate_z"], y + 0.06, label="v1.4 logistic C=1")
    ax.scatter(comparison["logistic_C0_1_primary_estimate_z"], y + 0.18, label="v1.4 logistic C=.1")
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Novice minus established reception (release-year z units)")
    ax.set_title("Phase 5M v1.4 bounded-propensity survivorship sensitivity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: weight p99 and ESS for primary C=1.
    fig2 = figdir / "phase5m_v14_primary_weight_diagnostics.png"
    p = primary_wd.copy()
    p["label"] = p["role"].str.title() + " / " + p["source"].str.title()
    y = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(p["primary_weight_ess_fraction"], y)
    ax.axvline(float(dcfg["warn_if_primary_ess_fraction_lt"]), linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Primary C=1 truncated-weight ESS / nominal rows")
    ax.set_title("Phase 5M v1.4 bounded-IPCW effective sample size")
    fig.tight_layout()
    fig.savefig(fig2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    complete = (
        "PASS — Phase 5M v1.4 bounded-logistic one-step IPCW sensitivity complete.\n"
        f"Sparse logistic propensity model fits: {len(prop_diag)}\n"
        f"Trajectory model fits: "
        f"{trajectory[['role','source','estimator']].drop_duplicates().shape[0]}\n"
        "v1.2 unweighted same-target estimates reproduced exactly: YES\n"
        f"Primary C=1 diagnostic warning cells: {warning_count}/6\n"
        "Primary bounded-IPCW novice BH family: YES\n"
        "Full marginal structural model claim: NO\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["propensity_diagnostics"], paths["propensity_probabilities"],
        paths["weight_diagnostics"], paths["target_weights"],
        paths["trajectory_coefficients"], paths["trajectory_model_diagnostics"],
        paths["novice_comparison"], paths["join_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"],
        fig1, fig2,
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

    print("PASS — Phase 5M v1.4 bounded-logistic one-step IPCW sensitivity complete.")
    print("")
    print("PRIMARY C=1 WEIGHT / POSITIVITY DIAGNOSTICS")
    for _, r in primary_wd.iterrows():
        print(
            f"{r['role'].title()} / {r['source']}: "
            f"Pden<.05={100*r['den_probability_below_0_05_share']:.2f}%; "
            f"Pden p01={r['den_probability_p01']:.3f}, "
            f"p50={r['den_probability_p50']:.3f}, p99={r['den_probability_p99']:.3f}; "
            f"raw w p01={r['raw_weight_p01']:.3f}, "
            f"p50={r['raw_weight_p50']:.3f}, p99={r['raw_weight_p99']:.3f}, "
            f"max={r['raw_weight_max']:.3f}; "
            f"ESS={r['primary_weight_ess']:.1f}/{int(r['target_rows']):,} "
            f"({100*r['primary_weight_ess_fraction']:.1f}%); "
            f"warning={bool(r['diagnostic_warning'])}"
        )
        if str(r["warning_reasons"]) not in ("", "nan"):
            print(f"  warning reasons: {r['warning_reasons']}")

    print("")
    print("NOVICE MINUS ESTABLISHED — EXACT SAME LAGGED TARGET SAMPLE")
    print("(release-year standardized reception; coefficient-change comparisons are descriptive)")
    for _, r in comparison.iterrows():
        print(
            f"{r['role'].title()} / {r['source']}: "
            f"unweighted={r['v14_unweighted_reproduced_estimate_z']:+.4f}; "
            f"v1.2 FE-LPM IPCW={r['v12_FE_LPM_IPCW_estimate_z']:+.4f}; "
            f"logit C=1={r['logistic_C1_primary_estimate_z']:+.4f} "
            f"(BH p={r['logistic_C1_primary_p_bh_6']:.6g}); "
            f"C=.1={r['logistic_C0_1_primary_estimate_z']:+.4f}; "
            f"C=10={r['logistic_C10_primary_estimate_z']:+.4f}; "
            f"C1-unweighted Δ={r['C1_minus_unweighted_change_z_descriptive']:+.4f}"
        )

    print("")
    print(
        f"Primary C=1 positivity/convergence warning cells: {warning_count}/6"
    )
    print("Interpretation: post-v1.2 bounded-propensity model-form sensitivity only.")
    print("One-step lagged weighting; not a full marginal structural model.")
    print("Causal claims made: 0")
    print("Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
