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

from dmc_thesis.phase5m_v08 import (
    bh_adjust,
    metric_block,
    sha256_file,
    two_way_clustered_mean_test,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_oof_decomposition_v08.yaml").read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def comparison_specs():
    return [
        ("accumulated_experience", "chronological_age", "experience_vs_age"),
        ("accumulated_experience", "true_career_year", "experience_vs_career"),
    ]


def all_models():
    return [
        "creator_intercept_only",
        "chronological_age",
        "true_career_year",
        "accumulated_experience",
    ]


def subgroup_metrics(x, subgroup_col, subgroup_order):
    rows = []
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            rg = x[(x["role"] == role) & (x["outcome"] == outcome)]
            for subgroup in subgroup_order:
                g = rg[rg[subgroup_col].astype(str) == str(subgroup)]
                if len(g) == 0:
                    continue
                for m in metric_block(g, all_models()):
                    rows.append({
                        "role": role,
                        "outcome": outcome,
                        "subgroup_variable": subgroup_col,
                        "subgroup": subgroup,
                        **m,
                    })
    return pd.DataFrame(rows)


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]

    verify_hash_manifest(ROOT, ROOT / inp["v07_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])

    pred = pd.read_csv(ROOT / inp["v07_predictions"], low_memory=False)
    exp = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)

    predictor_cols = [
        "person_id", "role", "film_key",
        "experience_stage", "age_band", "true_career_stage",
    ]
    missing = set(predictor_cols) - set(exp.columns)
    if missing:
        raise KeyError(f"v0.3 bridge missing columns: {sorted(missing)}")

    meta = exp[predictor_cols].drop_duplicates(["person_id", "role", "film_key"])
    if meta.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate metadata keys after deduplication.")

    x = pred.merge(
        meta,
        on=["person_id", "role", "film_key"],
        how="left",
        validate="many_to_one",
    )
    if x[["experience_stage", "age_band", "true_career_stage"]].isna().any().any():
        bad = x[
            x[["experience_stage", "age_band", "true_career_stage"]].isna().any(axis=1)
        ]
        raise RuntimeError(f"Missing decomposition metadata on {len(bad)} OOF rows.")

    # Primary diagnostic decomposition by experience stage.
    stage_test_rows = []
    for first, second, label in comparison_specs():
        for role in CFG["scope"]["roles"]:
            for outcome in CFG["scope"]["outcomes"]:
                rg = x[(x["role"] == role) & (x["outcome"] == outcome)]
                for stage in CFG["scope"]["experience_stages"]:
                    g = rg[rg["experience_stage"] == stage].copy()
                    diff = (
                        pd.to_numeric(g[f"abs_error__{first}"], errors="raise").to_numpy(float)
                        - pd.to_numeric(g[f"abs_error__{second}"], errors="raise").to_numpy(float)
                    )
                    res = two_way_clustered_mean_test(
                        diff,
                        g["person_id"].astype(str),
                        g["film_key"].astype(str),
                    )
                    stage_test_rows.append({
                        "comparison": label,
                        "first_model": first,
                        "second_model": second,
                        "role": role,
                        "outcome": outcome,
                        "experience_stage": stage,
                        "negative_favors_accumulated_experience": True,
                        **res,
                    })
    stage_tests = pd.DataFrame(stage_test_rows)
    stage_tests["p_adjust_bh_family"] = np.nan
    for comp, idx in stage_tests.groupby("comparison").groups.items():
        idx = list(idx)
        stage_tests.loc[idx, "p_adjust_bh_family"] = bh_adjust(
            stage_tests.loc[idx, "p_value"]
        )
    stage_tests["accumulated_experience_better_direction"] = (
        stage_tests["mean_loss_difference"] < 0
    )
    stage_tests["significant_bh05"] = stage_tests["p_adjust_bh_family"] < 0.05
    stage_tests["accumulated_experience_superior_in_stage_bh05"] = (
        stage_tests["accumulated_experience_better_direction"]
        & stage_tests["significant_bh05"]
    )

    stage_metrics = subgroup_metrics(
        x, "experience_stage", CFG["scope"]["experience_stages"]
    )
    age_band_metrics = subgroup_metrics(
        x, "age_band", CFG["scope"]["age_bands"]
    )
    career_stage_metrics = subgroup_metrics(
        x, "true_career_stage", CFG["scope"]["true_career_stages"]
    )

    # Practical significance from aggregate OOF errors.
    practical_rows = []
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            g = x[(x["role"] == role) & (x["outcome"] == outcome)]
            maes = {
                m: float(pd.to_numeric(g[f"abs_error__{m}"], errors="raise").mean())
                for m in all_models()
            }
            b = maes["creator_intercept_only"]
            a = maes["chronological_age"]
            c = maes["true_career_year"]
            e = maes["accumulated_experience"]
            age_gain = b - a
            career_gain = b - c
            practical_rows.append({
                "role": role,
                "outcome": outcome,
                "baseline_mae": b,
                "age_mae": a,
                "career_mae": c,
                "experience_mae": e,
                "age_percent_improvement_vs_baseline": 100 * (b - a) / b,
                "career_percent_improvement_vs_baseline": 100 * (b - c) / b,
                "experience_percent_improvement_vs_baseline": 100 * (b - e) / b,
                "experience_incremental_mae_gain_vs_age": a - e,
                "experience_incremental_gain_vs_age_as_fraction_of_age_gain": (
                    (a - e) / age_gain if age_gain != 0 else np.nan
                ),
                "experience_incremental_mae_gain_vs_career": c - e,
                "experience_incremental_gain_vs_career_as_fraction_of_career_gain": (
                    (c - e) / career_gain if career_gain != 0 else np.nan
                ),
            })
    practical = pd.DataFrame(practical_rows)

    # Descriptive per-row winner shares among three clocks.
    winner_rows = []
    clock_models = ["chronological_age", "true_career_year", "accumulated_experience"]
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            g = x[(x["role"] == role) & (x["outcome"] == outcome)].copy()
            errs = np.column_stack([
                pd.to_numeric(g[f"abs_error__{m}"], errors="raise").to_numpy(float)
                for m in clock_models
            ])
            mins = errs.min(axis=1)
            iswin = np.isclose(errs, mins[:, None], atol=1e-12, rtol=0)
            weights = iswin / iswin.sum(axis=1, keepdims=True)
            for j, m in enumerate(clock_models):
                winner_rows.append({
                    "role": role,
                    "outcome": outcome,
                    "model": m,
                    "fractional_rowwise_winner_share": float(weights[:, j].mean()),
                    "n_rows": int(len(g)),
                })
    winner_share = pd.DataFrame(winner_rows)

    join_audit = {
        "version": CFG["version"],
        "v07_prediction_rows": int(len(pred)),
        "joined_rows": int(len(x)),
        "missing_decomposition_metadata": 0,
        "new_reception_models_fit": 0,
        "formal_overall_clock_superiority_retested": False,
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.8",
        "status": "POST_V07_OOF_CLOCK_ADVANTAGE_DECOMPOSITION",
        "purpose": (
            "Localize the already-observed v0.7 out-of-fold clock differences without "
            "refitting or retuning any reception model."
        ),
        "primary_diagnostic": (
            "Within novice, established, and veteran experience stages, estimate OOF "
            "absolute-error differences for accumulated experience vs age and vs true "
            "career years, using two-way creator+film clustered inference."
        ),
        "multiplicity": (
            "BH separately across 18 role x outcome x experience-stage tests for each "
            "of the two clock-comparison families."
        ),
        "secondary_descriptive": [
            "clock MAE by chronological age band",
            "clock MAE by true career stage",
            "percent MAE improvement over creator-only baseline",
            "incremental experience gain relative to age/career baseline gain",
            "fractional rowwise lowest-error winner share",
        ],
        "interpretation_boundary": (
            "v0.8 can identify where v0.7 clock advantages are concentrated. It cannot "
            "upgrade an overall nonsignificant v0.7 comparison into overall superiority "
            "and cannot overturn the frozen v0.7 primary result."
        ),
        "causal_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v07_hash_manifest_verified": True,
        "v03_hash_manifest_verified": True,
        "v07_predictions_used_without_refitting": True,
        "new_reception_models_fit": 0,
        "v07_fold_assignments_unchanged": True,
        "v07_predictions_unchanged": True,
        "overall_clock_superiority_claim_remains_v07_only": True,
        "experience_stage_decomposition_multiplicity_adjusted": True,
        "age_band_decomposition_descriptive_only": True,
        "career_stage_decomposition_descriptive_only": True,
        "causal_claims_allowed": False,
    }

    # Compact summary.
    summary_rows = []
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            p = practical[
                (practical["role"] == role) & (practical["outcome"] == outcome)
            ].iloc[0]
            s = stage_tests[
                (stage_tests["role"] == role) & (stage_tests["outcome"] == outcome)
            ]
            summary_rows.append({
                "role": role,
                "outcome": outcome,
                "experience_percent_improvement_vs_baseline": float(
                    p["experience_percent_improvement_vs_baseline"]
                ),
                "experience_incremental_gain_vs_age_fraction": float(
                    p["experience_incremental_gain_vs_age_as_fraction_of_age_gain"]
                ),
                "experience_incremental_gain_vs_career_fraction": float(
                    p["experience_incremental_gain_vs_career_as_fraction_of_career_gain"]
                ),
                "stage_localization": [
                    {
                        "comparison": r["comparison"],
                        "experience_stage": r["experience_stage"],
                        "delta_mae": float(r["mean_loss_difference"]),
                        "p_bh": float(r["p_adjust_bh_family"]),
                        "experience_superior_bh05": bool(
                            r["accumulated_experience_superior_in_stage_bh05"]
                        ),
                    }
                    for _, r in s.iterrows()
                ],
            })
    summary = {
        "version": CFG["version"],
        "role_outcome_results": summary_rows,
        "new_reception_models_fit": 0,
        "formal_overall_superiority_retested": False,
        "causal_claims_made": 0,
    }

    paths = {
        k: ROOT / v
        for k, v in out.items()
        if k not in {"report_dir", "figure_dir"}
    }
    figdir = ROOT / out["figure_dir"]

    write_csv(paths["stage_tests"], stage_tests)
    write_csv(paths["stage_metrics"], stage_metrics)
    write_csv(paths["age_band_metrics"], age_band_metrics)
    write_csv(paths["career_stage_metrics"], career_stage_metrics)
    write_csv(paths["practical_significance"], practical)
    write_csv(paths["rowwise_winner_share"], winner_share)
    write_json(paths["join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figdir.mkdir(parents=True, exist_ok=True)

    # Figure 1: experience-stage loss decomposition.
    fig1 = figdir / "phase5m_v08_experience_stage_loss_decomposition.png"
    p = stage_tests.copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({
            "critic_score_year_z": "Critic",
            "audience_score_year_z": "Audience",
        })
        + " / "
        + p["experience_stage"].str.title()
        + " / "
        + p["comparison"].map({
            "experience_vs_age": "vs Age",
            "experience_vs_career": "vs Career",
        })
    )
    p = p.reset_index(drop=True)
    y = np.arange(len(p))
    center = p["mean_loss_difference"].to_numpy(float)
    lo = p["ci95_low"].to_numpy(float)
    hi = p["ci95_high"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(11, 14))
    ax.errorbar(center, y, xerr=[center-lo, hi-center], fmt="o", capsize=2)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("OOF MAE difference (negative favors accumulated experience)")
    ax.set_title("Phase 5M v0.8: where does the experience-clock advantage occur?")
    fig.tight_layout()
    fig.savefig(fig1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: baseline-relative improvement.
    fig2 = figdir / "phase5m_v08_baseline_relative_clock_improvement.png"
    qrows = []
    for _, r in practical.iterrows():
        for model, col in [
            ("Age", "age_percent_improvement_vs_baseline"),
            ("Career years", "career_percent_improvement_vs_baseline"),
            ("Experience", "experience_percent_improvement_vs_baseline"),
        ]:
            qrows.append({
                "label": r["role"].title() + " / " + (
                    "Critic" if r["outcome"] == "critic_score_year_z" else "Audience"
                ),
                "model": model,
                "improvement": r[col],
            })
    q = pd.DataFrame(qrows)
    labels = list(dict.fromkeys(q["label"]))
    ypos = {lab: i for i, lab in enumerate(labels)}
    offsets = {"Age": -0.18, "Career years": 0.0, "Experience": 0.18}
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in offsets:
        d = q[q["model"] == model]
        yy = [ypos[v] + offsets[model] for v in d["label"]]
        ax.scatter(d["improvement"], yy, label=model)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Held-out MAE improvement vs creator-only baseline (%)")
    ax.set_title("Clock gains are real but modest in absolute predictive terms")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    complete = (
        "PASS — Phase 5M v0.8 OOF clock-advantage decomposition complete.\n"
        "New reception models fit: 0\n"
        "v0.7 predictions modified: NO\n"
        "Primary diagnostic: experience-stage OOF loss decomposition\n"
        "Two-way clustered subgroup inference: YES\n"
        "Subgroup multiplicity adjustment: YES\n"
        "Formal overall superiority claim re-tested: NO\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["stage_tests"], paths["stage_metrics"], paths["age_band_metrics"],
        paths["career_stage_metrics"], paths["practical_significance"],
        paths["rowwise_winner_share"], paths["join_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"], fig1, fig2,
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

    print("PASS — Phase 5M v0.8 OOF clock-advantage decomposition complete.")
    print("New reception models fit: 0")
    print("")
    print("PRACTICAL SIGNIFICANCE — held-out MAE improvement vs creator-only baseline")
    for _, r in practical.iterrows():
        print(
            f"{r['role'].title()} / {r['outcome']}: "
            f"age={r['age_percent_improvement_vs_baseline']:+.3f}%; "
            f"career={r['career_percent_improvement_vs_baseline']:+.3f}%; "
            f"experience={r['experience_percent_improvement_vs_baseline']:+.3f}%"
        )

    print("")
    print("EXPERIENCE-STAGE LOCALIZATION — experience ΔMAE vs age / career")
    print("(negative favors accumulated experience; BH is within each 18-test comparison family)")
    for role in CFG["scope"]["roles"]:
        for outcome in CFG["scope"]["outcomes"]:
            print(f"{role.title()} / {outcome}")
            s = stage_tests[
                (stage_tests["role"] == role) & (stage_tests["outcome"] == outcome)
            ]
            for _, r in s.iterrows():
                print(
                    f"  {r['experience_stage']}: {r['comparison']} "
                    f"ΔMAE={r['mean_loss_difference']:+.6f}; "
                    f"95% CI {r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}; "
                    f"BH p={r['p_adjust_bh_family']:.6g}; "
                    f"stage-superior={bool(r['accumulated_experience_superior_in_stage_bh05'])}"
                )

    print("")
    print("Formal overall clock superiority remains the Phase 5M v0.7 result.")
    print("v0.8 is diagnostic/localizing only; it cannot upgrade nonsignificant v0.7 cells.")
    print("Causal claims made: 0")
    print("Figures written: 2")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
