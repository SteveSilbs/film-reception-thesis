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
    bh_adjust,
    bool_from_roundtrip,
    category_dummies,
    fit_fe_lpm_with_predictions,
    fit_weighted_absorbed_reception,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_ipcw_sensitivity_v12.yaml").read_text(encoding="utf-8")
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


def selection_design(g, reception_col=None):
    parts = []
    if reception_col is not None:
        parts.append(pd.DataFrame({
            "prior_year_mean_reception_z": pd.to_numeric(
                g[reception_col], errors="raise"
            ).astype(float)
        }, index=g.index))
    parts.append(category_dummies(
        g["prior_experience_stage"],
        categories=["novice", "established", "veteran"],
        reference="established",
        prefix="exp__",
    ))
    parts.append(category_dummies(
        g["prior_age_band"],
        categories=AGE_BANDS,
        reference="40-44",
        prefix="age__",
    ))
    parts.append(category_dummies(
        g["prior_true_career_stage"],
        categories=["early", "middle", "late"],
        reference="middle",
        prefix="career__",
    ))
    return pd.concat(parts, axis=1)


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


def model_label(source, estimator):
    return f"{source}__{estimator}"


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    inf = CFG["inference"]
    diag_cfg = CFG["diagnostics"]

    verify_hash_manifest(ROOT, ROOT / inp["v11_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v041_hashes"])

    target = pd.read_csv(ROOT / inp["v11_lagged_target_bridge"], low_memory=False)
    selection = pd.read_csv(ROOT / inp["v11_selection_year_bridge"], low_memory=False)
    support11 = pd.read_csv(ROOT / inp["v11_support_audit"])
    rec = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)
    v041 = pd.read_csv(ROOT / inp["v041_primary_coefficients"], low_memory=False)

    ready_roles = support11.loc[
        support11["v12_weighted_trajectory_ready"].astype(str).str.casefold().eq("true"),
        "role",
    ].tolist()
    if sorted(ready_roles) != ["actor", "director", "writer"]:
        raise RuntimeError(f"v1.1 did not authorize all configured roles: {ready_roles}")

    # Current-film reception and prior creator-role-year mean reception.
    rec_cols = [
        "person_id", "role", "film_key", "release_year",
        "critic_score_year_z", "audience_score_year_z",
    ]
    missing = set(rec_cols) - set(rec.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.2 bridge missing: {sorted(missing)}")
    rec = rec[rec_cols].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate reception person-film-role keys.")

    target = target.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    year_mismatch = (
        pd.to_numeric(target["release_year"], errors="coerce").notna()
        & pd.to_numeric(target["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(target["release_year"], errors="coerce")
            != pd.to_numeric(target["release_year_reception"], errors="coerce")
        )
    )
    if year_mismatch.any():
        raise RuntimeError(f"Current-film release-year mismatch on {int(year_mismatch.sum())} rows.")
    target = target.drop(columns=["release_year_reception"])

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
    selection["prior_continue_binary"] = selection["prior_continue_within_5y"].astype(int)

    if selection[
        ["prior_mean_critic_score_year_z", "prior_mean_audience_score_year_z"]
    ].isna().any().any():
        raise RuntimeError("Missing prior-year reception in selection-risk sample.")

    target["v12_primary_target_row"] = (
        target["v12_primary_target_row"].astype(str).str.casefold().eq("true")
    )
    target["release_year"] = pd.to_numeric(target["release_year"], errors="raise").astype(int)
    target["prior_release_year"] = pd.to_numeric(
        target["prior_release_year"], errors="coerce"
    )

    selection_coef_rows = []
    probability_frames = []
    weight_diag_rows = []
    target_weight_frames = []

    sources = {
        "critic": {
            "selection_col": "prior_mean_critic_score_year_z",
            "current_col": "critic_score_year_z",
        },
        "audience": {
            "selection_col": "prior_mean_audience_score_year_z",
            "current_col": "audience_score_year_z",
        },
    }

    for role in ["actor", "director", "writer"]:
        srisk = selection[selection["role"] == role].copy()
        for source, scfg in sources.items():
            # Denominator selection model adds lagged reception.
            den_design = selection_design(srisk, scfg["selection_col"])
            den_coef, p_den_raw, den_diag = fit_fe_lpm_with_predictions(
                srisk,
                outcome="prior_continue_binary",
                design=den_design,
                group1="person_id",
                group2="prior_release_year",
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            den_coef.insert(0, "source", source)
            den_coef.insert(0, "role", role)
            den_coef.insert(0, "model", "denominator")
            selection_coef_rows.append(den_coef)

            # Numerator omits lagged reception.
            num_design = selection_design(srisk, None)
            num_coef, p_num_raw, num_diag = fit_fe_lpm_with_predictions(
                srisk,
                outcome="prior_continue_binary",
                design=num_design,
                group1="person_id",
                group2="prior_release_year",
                tol=float(inf["demean_tolerance"]),
                max_iter=int(inf["demean_max_iter"]),
            )
            num_coef.insert(0, "source", source)
            num_coef.insert(0, "role", role)
            num_coef.insert(0, "model", "numerator")
            selection_coef_rows.append(num_coef)

            lower, upper = [float(v) for v in CFG["selection_model"]["probability_clip"]]
            p_den = np.clip(p_den_raw, lower, upper)
            p_num = np.clip(p_num_raw, lower, upper)

            probs = srisk[
                ["person_id", "role", "prior_release_year", "prior_continue_binary"]
            ].copy()
            probs["source"] = source
            probs["p_den_raw"] = p_den_raw
            probs["p_num_raw"] = p_num_raw
            probs["p_den_clipped"] = p_den
            probs["p_num_clipped"] = p_num
            probs["den_clipped"] = (p_den_raw < lower) | (p_den_raw > upper)
            probs["num_clipped"] = (p_num_raw < lower) | (p_num_raw > upper)
            probs["stabilized_weight_raw"] = np.where(
                probs["prior_continue_binary"].eq(1),
                p_num / p_den,
                np.nan,
            )
            probability_frames.append(probs)

            contw = probs[probs["prior_continue_binary"].eq(1)].copy()
            if contw["stabilized_weight_raw"].isna().any():
                raise RuntimeError("Missing continuer weights.")

            q01, q99 = np.quantile(
                contw["stabilized_weight_raw"], [0.01, 0.99]
            )
            q05, q95 = np.quantile(
                contw["stabilized_weight_raw"], [0.05, 0.95]
            )
            contw["weight_primary_1_99"] = np.clip(
                contw["stabilized_weight_raw"], q01, q99
            )
            contw["weight_sensitivity_5_95"] = np.clip(
                contw["stabilized_weight_raw"], q05, q95
            )

            # Attach prior-event weights to current target films.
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
                raise RuntimeError(f"Missing target weights for {role}/{source}.")
            tw["source"] = source
            target_weight_frames.append(tw)

            wraw = tw["stabilized_weight_raw"].to_numpy(float)
            wpri = tw["weight_primary_1_99"].to_numpy(float)
            wsen = tw["weight_sensitivity_5_95"].to_numpy(float)
            esspri = float((wpri.sum() ** 2) / np.sum(wpri ** 2))
            esssen = float((wsen.sum() ** 2) / np.sum(wsen ** 2))
            raw_q = np.quantile(wraw, [0.01, 0.50, 0.99])

            den_clip_share = float(probs["den_clipped"].mean())
            num_clip_share = float(probs["num_clipped"].mean())
            raw_p99 = float(raw_q[2])
            ess_fraction = esspri / len(tw)

            warning_reasons = []
            if den_clip_share > float(diag_cfg["denominator_clip_warning_threshold"]):
                warning_reasons.append("denominator_clip_share_gt_10pct")
            if ess_fraction < float(diag_cfg["ess_fraction_warning_threshold"]):
                warning_reasons.append("primary_weight_ess_fraction_below_50pct")
            if raw_p99 > float(diag_cfg["raw_weight_p99_warning_threshold"]):
                warning_reasons.append("raw_weight_p99_above_10")

            weight_diag_rows.append({
                "role": role,
                "source": source,
                "selection_risk_rows": int(len(srisk)),
                "selection_events": int(srisk["prior_continue_binary"].sum()),
                "target_rows": int(len(tw)),
                "target_creators": int(tw["person_id"].nunique()),
                "target_films": int(tw["film_key"].nunique()),
                "den_prediction_min_raw": float(np.min(p_den_raw)),
                "den_prediction_max_raw": float(np.max(p_den_raw)),
                "num_prediction_min_raw": float(np.min(p_num_raw)),
                "num_prediction_max_raw": float(np.max(p_num_raw)),
                "den_prediction_clip_share": den_clip_share,
                "num_prediction_clip_share": num_clip_share,
                "raw_weight_min": float(np.min(wraw)),
                "raw_weight_p01": float(raw_q[0]),
                "raw_weight_p50": float(raw_q[1]),
                "raw_weight_p99": raw_p99,
                "raw_weight_max": float(np.max(wraw)),
                "primary_truncation_lower": float(q01),
                "primary_truncation_upper": float(q99),
                "primary_weight_min": float(np.min(wpri)),
                "primary_weight_p50": float(np.median(wpri)),
                "primary_weight_max": float(np.max(wpri)),
                "primary_weight_ess": esspri,
                "primary_weight_ess_fraction": ess_fraction,
                "sensitivity_truncation_lower": float(q05),
                "sensitivity_truncation_upper": float(q95),
                "sensitivity_weight_ess": esssen,
                "sensitivity_weight_ess_fraction": esssen / len(tw),
                "diagnostic_warning": bool(warning_reasons),
                "warning_reasons": "|".join(warning_reasons),
                "den_within_rank": int(den_diag["within_design_rank"]),
                "den_retained_columns": int(den_diag["design_columns_retained"]),
                "den_dropped_terms": den_diag["dropped_fully_absorbed_terms"],
                "num_within_rank": int(num_diag["within_design_rank"]),
                "num_retained_columns": int(num_diag["design_columns_retained"]),
                "num_dropped_terms": num_diag["dropped_fully_absorbed_terms"],
            })

    selection_coefs = pd.concat(selection_coef_rows, ignore_index=True)
    probabilities = pd.concat(probability_frames, ignore_index=True)
    target_weights = pd.concat(target_weight_frames, ignore_index=True)
    weight_diagnostics = pd.DataFrame(weight_diag_rows)

    # Weighted/unweighted matched-target reception trajectories.
    traj_rows = []
    model_diag_rows = []
    novice_rows = []

    # v0.4.1 contextual coefficient mapping.
    v04 = v041[v041["term"] == "novice"].copy()
    v04["source"] = v04["outcome"].map({
        "critic_score": "critic",
        "audience_score": "audience",
    })

    for role in ["actor", "director", "writer"]:
        for source, scfg in sources.items():
            g = target_weights[
                (target_weights["role"] == role)
                & (target_weights["source"] == source)
            ].copy()
            outcome = scfg["current_col"]
            g[outcome] = pd.to_numeric(g[outcome], errors="coerce")
            g = g[
                g[outcome].notna()
                & g["experience_stage"].notna()
                & g["age_band"].notna()
            ].copy()

            design = trajectory_design(g)
            estimators = [
                ("unweighted_same_target", np.ones(len(g), dtype=float)),
                ("ipcw_primary_1_99", g["weight_primary_1_99"].to_numpy(float)),
                ("ipcw_sensitivity_5_95", g["weight_sensitivity_5_95"].to_numpy(float)),
            ]
            est_results = {}

            for estimator, weights in estimators:
                coef, diag = fit_weighted_absorbed_reception(
                    g,
                    outcome=outcome,
                    design=design,
                    weights=weights,
                    target_terms=["novice"],
                    tol=float(inf["demean_tolerance"]),
                    max_iter=int(inf["demean_max_iter"]),
                )
                coef.insert(0, "source", source)
                coef.insert(0, "role", role)
                coef.insert(0, "estimator", estimator)
                traj_rows.append(coef)

                model_diag_rows.append({
                    "role": role,
                    "source": source,
                    "estimator": estimator,
                    **diag,
                })
                est_results[estimator] = coef

            def get_novice(est):
                r = est_results[est]
                z = r[r["term"] == "novice"]
                if len(z) != 1:
                    raise RuntimeError(f"Missing novice coefficient {role}/{source}/{est}")
                return z.iloc[0]

            u = get_novice("unweighted_same_target")
            p = get_novice("ipcw_primary_1_99")
            s = get_novice("ipcw_sensitivity_5_95")
            context = v04[(v04["role"] == role) & (v04["source"] == source)]
            if len(context) != 1:
                raise RuntimeError(f"Missing v0.4.1 context {role}/{source}")
            c = context.iloc[0]

            novice_rows.append({
                "role": role,
                "source": source,
                "v041_original_estimate_points_raw_score": float(c["estimate"]),
                "v041_original_ci95_low_points": float(c["ci95_low"]),
                "v041_original_ci95_high_points": float(c["ci95_high"]),
                "unweighted_same_target_estimate_z": float(u["estimate"]),
                "unweighted_same_target_ci95_low_z": float(u["ci95_low"]),
                "unweighted_same_target_ci95_high_z": float(u["ci95_high"]),
                "unweighted_same_target_p": float(u["p_value"]),
                "ipcw_primary_estimate_z": float(p["estimate"]),
                "ipcw_primary_ci95_low_z": float(p["ci95_low"]),
                "ipcw_primary_ci95_high_z": float(p["ci95_high"]),
                "ipcw_primary_p": float(p["p_value"]),
                "ipcw_5_95_estimate_z": float(s["estimate"]),
                "ipcw_5_95_ci95_low_z": float(s["ci95_low"]),
                "ipcw_5_95_ci95_high_z": float(s["ci95_high"]),
                "ipcw_5_95_p_unadjusted": float(s["p_value"]),
                "primary_weight_minus_unweighted_change_z_descriptive": float(
                    p["estimate"] - u["estimate"]
                ),
                "sensitivity_weight_minus_unweighted_change_z_descriptive": float(
                    s["estimate"] - u["estimate"]
                ),
            })

    trajectory = pd.concat(traj_rows, ignore_index=True)
    model_diagnostics = pd.DataFrame(model_diag_rows)
    novice_comparison = pd.DataFrame(novice_rows)

    # Multiplicity exactly as frozen for matched unweighted and primary IPCW.
    novice_comparison["unweighted_same_target_p_bh_6"] = bh_adjust(
        novice_comparison["unweighted_same_target_p"]
    )
    novice_comparison["unweighted_same_target_significant_bh05"] = (
        novice_comparison["unweighted_same_target_p_bh_6"] < 0.05
    )
    novice_comparison["ipcw_primary_p_bh_6"] = bh_adjust(
        novice_comparison["ipcw_primary_p"]
    )
    novice_comparison["ipcw_primary_significant_bh05"] = (
        novice_comparison["ipcw_primary_p_bh_6"] < 0.05
    )

    join_audit = {
        "version": CFG["version"],
        "v11_target_rows": int(len(target)),
        "selection_risk_rows": int(len(selection)),
        "current_film_release_year_mismatches": int(year_mismatch.sum()),
        "missing_selection_reception_rows": 0,
        "roles_ready_from_v11": ready_roles,
        "trajectory_models_fit": 18,
        "selection_models_fit": 12,
    }

    warning_count = int(weight_diagnostics["diagnostic_warning"].sum())
    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.2",
        "status": "ONE_STEP_LAGGED_IPCW_SURVIVORSHIP_SENSITIVITY",
        "selection_model_unit": "creator-role-prior-release-year",
        "selection_models": (
            "Denominator adds prior-year mean same-source reception z to experience stage, "
            "age band, true-career stage, creator FE, and year FE. Numerator omits reception."
        ),
        "weight": (
            "For observed continuers, clipped numerator probability / clipped denominator "
            "probability; primary truncation 1/99, sensitivity 5/95 within role/source."
        ),
        "weighted_target": (
            "Later DMC person-film-role rows whose immediately preceding distinct DMC year "
            "is fully observed through five years and continued into the current year."
        ),
        "trajectory_model": (
            "current release-year-standardized reception ~ novice + veteran + age-band controls "
            "+ creator FE + release-year FE; compare unweighted same target, 1/99 IPCW WLS, "
            "and 5/95 IPCW WLS."
        ),
        "multiplicity": {
            "unweighted_same_target_novice": "BH across 6",
            "primary_ipcw_novice": "BH across 6",
            "5_95_ipcw": "descriptive sensitivity; unadjusted inference only",
        },
        "weighted_change_boundary": (
            "The weighted-minus-unweighted coefficient change is descriptive because v1.1 did "
            "not freeze a paired bootstrap for the difference."
        ),
        "v041_context_boundary": (
            "v0.4.1 estimates are shown only as original full-sample context; they are not on "
            "the same score scale or sample as v1.2 and must not be numerically subtracted."
        ),
        "positivity_warning_count": warning_count,
        "one_step_not_cumulative": True,
        "full_marginal_structural_model": False,
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v11_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "v041_hash_manifest_verified": True,
        "v11_role_authorization_respected": True,
        "selection_model_unit_creator_role_year": True,
        "lagged_same_source_reception_used": True,
        "same_row_reception_not_used_for_its_own_weight": True,
        "probability_clip_01_99_used": True,
        "primary_weight_truncation_01_99_used": True,
        "sensitivity_weight_truncation_05_95_used": True,
        "one_step_weights_not_cumulative": True,
        "unweighted_same_target_model_fit": True,
        "primary_ipcw_same_target_model_fit": True,
        "sensitivity_ipcw_same_target_model_fit": True,
        "creator_fixed_effects": True,
        "release_year_fixed_effects": True,
        "age_band_controls": True,
        "two_way_creator_film_clustered_trajectory_inference": True,
        "unweighted_bh_six_test_family_used": True,
        "primary_ipcw_bh_six_test_family_used": True,
        "weighted_minus_unweighted_change_inference_claimed": False,
        "full_msm_claim_allowed": False,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "positivity_or_weight_warning_count": warning_count,
        "novice_results": [
            {
                "role": r["role"],
                "source": r["source"],
                "unweighted_same_target_estimate_z": float(
                    r["unweighted_same_target_estimate_z"]
                ),
                "unweighted_same_target_p_bh": float(
                    r["unweighted_same_target_p_bh_6"]
                ),
                "ipcw_primary_estimate_z": float(r["ipcw_primary_estimate_z"]),
                "ipcw_primary_p_bh": float(r["ipcw_primary_p_bh_6"]),
                "ipcw_5_95_estimate_z": float(r["ipcw_5_95_estimate_z"]),
                "primary_weight_minus_unweighted_change_z_descriptive": float(
                    r["primary_weight_minus_unweighted_change_z_descriptive"]
                ),
            }
            for _, r in novice_comparison.iterrows()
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

    write_csv(paths["selection_model_coefficients"], selection_coefs)
    write_csv_gz(paths["selection_probabilities"], probabilities)
    write_csv(paths["weight_diagnostics"], weight_diagnostics)
    write_csv_gz(paths["target_weights"], target_weights)
    write_csv(paths["trajectory_coefficients"], trajectory)
    write_csv(paths["trajectory_model_diagnostics"], model_diagnostics)
    write_csv(paths["novice_comparison"], novice_comparison)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    # Figure 1: matched-sample unweighted vs IPCW novice coefficients.
    figdir.mkdir(parents=True, exist_ok=True)
    fig1 = figdir / "phase5m_v12_novice_unweighted_vs_ipcw.png"
    labels = (
        novice_comparison["role"].str.title()
        + " / "
        + novice_comparison["source"].str.title()
    ).tolist()
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        novice_comparison["unweighted_same_target_estimate_z"],
        y - 0.12,
        label="Unweighted same target",
    )
    ax.scatter(
        novice_comparison["ipcw_primary_estimate_z"],
        y + 0.12,
        label="1/99 lagged IPCW",
    )
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Novice minus established reception (release-year z units)")
    ax.set_title("Phase 5M v1.2: matched-sample trajectory before and after survivorship weighting")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: weight stability.
    fig2 = figdir / "phase5m_v12_weight_stability.png"
    p = weight_diagnostics.copy()
    p["label"] = p["role"].str.title() + " / " + p["source"].str.title()
    y = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(p["primary_weight_ess_fraction"], y)
    ax.axvline(float(diag_cfg["ess_fraction_warning_threshold"]), linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Primary truncated-weight effective sample size / nominal rows")
    ax.set_title("Phase 5M v1.2 weight stability")
    fig.tight_layout()
    fig.savefig(fig2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    complete = (
        "PASS — Phase 5M v1.2 one-step lagged IPCW survivorship sensitivity complete.\n"
        "Selection models fit: 12\n"
        "Trajectory models fit: 18\n"
        "Same-row reception used to generate its own weight: NO\n"
        "Primary 1/99 truncation: YES\n"
        "5/95 truncation sensitivity: YES\n"
        f"Positivity/weight diagnostic warning cells: {warning_count}/6\n"
        "Full marginal structural model claim: NO\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["selection_model_coefficients"], paths["selection_probabilities"],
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

    print("PASS — Phase 5M v1.2 one-step lagged IPCW survivorship sensitivity complete.")
    print("")
    print("WEIGHT / POSITIVITY DIAGNOSTICS")
    for _, r in weight_diagnostics.iterrows():
        print(
            f"{r['role'].title()} / {r['source']}: "
            f"den clip={100*r['den_prediction_clip_share']:.2f}%; "
            f"raw w p01={r['raw_weight_p01']:.3f}, p50={r['raw_weight_p50']:.3f}, "
            f"p99={r['raw_weight_p99']:.3f}, max={r['raw_weight_max']:.3f}; "
            f"primary ESS={r['primary_weight_ess']:.1f}/{int(r['target_rows']):,} "
            f"({100*r['primary_weight_ess_fraction']:.1f}%); "
            f"warning={bool(r['diagnostic_warning'])}"
        )
        if str(r["warning_reasons"]):
            if str(r["warning_reasons"]) != "nan":
                print(f"  warning reasons: {r['warning_reasons']}")

    print("")
    print("NOVICE MINUS ESTABLISHED RECEPTION — SAME LAGGED TARGET SAMPLE")
    print("(release-year standardized score units)")
    for _, r in novice_comparison.iterrows():
        print(
            f"{r['role'].title()} / {r['source']}: "
            f"unweighted={r['unweighted_same_target_estimate_z']:+.4f} "
            f"(BH p={r['unweighted_same_target_p_bh_6']:.6g}); "
            f"IPCW 1/99={r['ipcw_primary_estimate_z']:+.4f} "
            f"(BH p={r['ipcw_primary_p_bh_6']:.6g}); "
            f"IPCW 5/95={r['ipcw_5_95_estimate_z']:+.4f}; "
            f"weighted-unweighted Δ={r['primary_weight_minus_unweighted_change_z_descriptive']:+.4f}"
        )

    print("")
    print("IMPORTANT: weighted-minus-unweighted coefficient changes are descriptive, not separately tested.")
    print("v0.4.1 full-sample raw-score estimates are context only and are not directly subtracted from z-scale v1.2 estimates.")
    print("One-step lagged survivorship sensitivity only; not a full marginal structural model.")
    print("Causal claims made: 0")
    print("Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
