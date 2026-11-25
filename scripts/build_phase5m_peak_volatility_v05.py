from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v05 import (
    aggregate_randomization_effect,
    as_bool,
    bh_adjust,
    fractional_tail_weights,
    gini_mean_difference,
    permutation_variance_stage_contrast,
    permutation_variance_stage_share,
    sha256_file,
    verify_hash_manifest,
)

CFG = yaml.safe_load((ROOT / "config/phase5m_peak_volatility_v05.yaml").read_text(encoding="utf-8"))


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


def tail_k(n: int, definition: str) -> int:
    if definition == "best1":
        return 1
    if definition == "top2":
        return 2
    if definition == "quartile":
        return int(math.ceil(0.25 * n))
    raise ValueError(definition)


def analyze_creator_tail(g: pd.DataFrame, *, score_col: str, definition: str) -> dict:
    scores = pd.to_numeric(g[score_col], errors="raise").to_numpy(float)
    novice = g["experience_stage"].eq("novice").to_numpy(bool)
    n = len(g)
    k = tail_k(n, definition)

    upper_w = fractional_tail_weights(scores, k=k, upper=True)
    lower_w = fractional_tail_weights(scores, k=k, upper=False)

    opportunity = float(novice.mean())
    upper_share = float(np.dot(novice.astype(float), upper_w) / upper_w.sum())
    lower_share = float(np.dot(novice.astype(float), lower_w) / lower_w.sum())

    upper_excess = upper_share - opportunity
    lower_excess = lower_share - opportunity
    asymmetry = upper_excess - lower_excess

    return {
        "n_films": n,
        "tail_k": k,
        "novice_film_share": opportunity,
        "upper_novice_share": upper_share,
        "lower_novice_share": lower_share,
        "upper_excess": upper_excess,
        "lower_excess": lower_excess,
        "upper_null_variance": permutation_variance_stage_share(novice, upper_w),
        "lower_null_variance": permutation_variance_stage_share(novice, lower_w),
        "asymmetry_upper_minus_lower": asymmetry,
        "asymmetry_null_variance": permutation_variance_stage_contrast(
            novice, upper_w, lower_w
        ),
        "upper_fractional_tie_used": bool(np.any((upper_w > 0) & (upper_w < 1))),
        "lower_fractional_tie_used": bool(np.any((lower_w > 0) & (lower_w < 1))),
    }


def tail_creator_stats(base: pd.DataFrame, *, roles, raw_outcomes, z_outcomes, cfg):
    rows = []
    outcome_pairs = list(zip(raw_outcomes, z_outcomes))
    definitions = ["best1", "top2", "quartile"]

    for role in roles:
        rg = base[base["role"] == role]
        for raw_col, z_col in outcome_pairs:
            outcome_name = raw_col
            for scale, score_col in [("raw", raw_col), ("year_z", z_col)]:
                og = rg[rg[score_col].notna()].copy()
                for pid, g in og.groupby("person_id", sort=True):
                    # Require novice and established stages, matching the v0.4 cross-clock population concept.
                    stages = set(g["experience_stage"].dropna().astype(str))
                    if not {"novice", "established"}.issubset(stages):
                        continue
                    g = g.sort_values(["release_year", "film_key"], kind="stable")
                    for definition in definitions:
                        min_n = (
                            int(cfg["tail_analysis"]["minimum_films_quartile"])
                            if definition == "quartile"
                            else int(cfg["tail_analysis"]["minimum_films_best_top2"])
                        )
                        if len(g) < min_n:
                            continue
                        r = analyze_creator_tail(g, score_col=score_col, definition=definition)
                        rows.append({
                            "role": role,
                            "outcome": outcome_name,
                            "score_scale": scale,
                            "person_id": pid,
                            "tail_definition": definition,
                            **r,
                        })
    return pd.DataFrame(rows)


def aggregate_tail_tests(stats_df: pd.DataFrame):
    tail_rows = []
    asym_rows = []

    keys = ["role", "outcome", "score_scale", "tail_definition"]
    for key, g in stats_df.groupby(keys, sort=True):
        role, outcome, scale, definition = key

        up = aggregate_randomization_effect(
            g["upper_excess"], g["upper_null_variance"]
        )
        lo = aggregate_randomization_effect(
            g["lower_excess"], g["lower_null_variance"]
        )
        asym = aggregate_randomization_effect(
            g["asymmetry_upper_minus_lower"], g["asymmetry_null_variance"]
        )

        for tail_side, res in [("upper", up), ("lower", lo)]:
            tail_rows.append({
                "role": role,
                "outcome": outcome,
                "score_scale": scale,
                "tail_definition": definition,
                "tail_side": tail_side,
                **res,
            })
        asym_rows.append({
            "role": role,
            "outcome": outcome,
            "score_scale": scale,
            "tail_definition": definition,
            **res_asym(asym),
        })

    tails = pd.DataFrame(tail_rows)
    asym = pd.DataFrame(asym_rows)

    # Secondary families: upper and lower separately within score scale.
    tails["p_adjust_bh_secondary_family"] = np.nan
    for (scale, side), idx in tails.groupby(["score_scale", "tail_side"]).groups.items():
        idx = list(idx)
        tails.loc[idx, "p_adjust_bh_secondary_family"] = bh_adjust(
            tails.loc[idx, "p_value"]
        )
    tails["significant_bh05"] = tails["p_adjust_bh_secondary_family"] < 0.05

    # All asymmetry definitions within each score scale: secondary family.
    asym["p_adjust_bh_all_asymmetry_defs"] = np.nan
    for scale, idx in asym.groupby("score_scale").groups.items():
        idx = list(idx)
        asym.loc[idx, "p_adjust_bh_all_asymmetry_defs"] = bh_adjust(
            asym.loc[idx, "p_value"]
        )
    asym["significant_all_asymmetry_defs_bh05"] = (
        asym["p_adjust_bh_all_asymmetry_defs"] < 0.05
    )

    # Primary family = raw quartile asymmetry, six role x outcome tests.
    asym["p_adjust_bh_primary_raw_quartile_6"] = np.nan
    primary = (asym["score_scale"] == "raw") & (asym["tail_definition"] == "quartile")
    asym.loc[primary, "p_adjust_bh_primary_raw_quartile_6"] = bh_adjust(
        asym.loc[primary, "p_value"]
    )
    asym["significant_primary_raw_quartile_bh05"] = (
        asym["p_adjust_bh_primary_raw_quartile_6"] < 0.05
    )

    # Year-standardized quartile sensitivity, separately corrected across six.
    asym["p_adjust_bh_year_z_quartile_6"] = np.nan
    zq = (asym["score_scale"] == "year_z") & (asym["tail_definition"] == "quartile")
    asym.loc[zq, "p_adjust_bh_year_z_quartile_6"] = bh_adjust(
        asym.loc[zq, "p_value"]
    )
    asym["significant_year_z_quartile_bh05"] = (
        asym["p_adjust_bh_year_z_quartile_6"] < 0.05
    )

    return tails, asym


def res_asym(d):
    return {
        "n_creators": d["n_creators"],
        "mean_asymmetry_upper_minus_lower": d["mean_effect"],
        "null_se": d["null_se"],
        "z": d["z"],
        "p_value": d["p_value"],
        "ci95_low": d["ci95_low"],
        "ci95_high": d["ci95_high"],
    }


def dispersion_creator_stats(base: pd.DataFrame, *, roles, raw_outcomes, z_outcomes, min_stage_n):
    rows = []
    for role in roles:
        rg = base[base["role"] == role]
        for raw_col, z_col in zip(raw_outcomes, z_outcomes):
            og = rg[rg[z_col].notna()].copy()
            for pid, g in og.groupby("person_id", sort=True):
                novice = pd.to_numeric(
                    g.loc[g["experience_stage"] == "novice", z_col],
                    errors="coerce",
                ).dropna().to_numpy(float)
                established = pd.to_numeric(
                    g.loc[g["experience_stage"] == "established", z_col],
                    errors="coerce",
                ).dropna().to_numpy(float)

                if len(novice) < min_stage_n or len(established) < min_stage_n:
                    continue

                ng = gini_mean_difference(novice)
                eg = gini_mean_difference(established)
                rows.append({
                    "role": role,
                    "outcome": raw_col,
                    "person_id": pid,
                    "novice_n": int(len(novice)),
                    "established_n": int(len(established)),
                    "novice_gmd_year_z": ng,
                    "established_gmd_year_z": eg,
                    "novice_minus_established_gmd": ng - eg,
                })
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values, *, reps, seed):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=float)
    # Bound memory by generating one bootstrap sample at a time.
    for b in range(reps):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(x[idx]))
    return tuple(np.quantile(means, [0.025, 0.975]).astype(float))


def aggregate_dispersion_tests(df, *, reps, seed):
    rows = []
    for i, ((role, outcome), g) in enumerate(
        df.groupby(["role", "outcome"], sort=True)
    ):
        d = pd.to_numeric(g["novice_minus_established_gmd"], errors="coerce").dropna()
        n = len(d)
        if n < 2:
            mean = se = t = p = lo = hi = np.nan
        else:
            mean = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(n))
            tt = stats.ttest_1samp(d.to_numpy(float), popmean=0.0, nan_policy="omit")
            t = float(tt.statistic)
            p = float(tt.pvalue)
            lo, hi = bootstrap_mean_ci(
                d.to_numpy(float), reps=reps, seed=seed + i
            )
        rows.append({
            "role": role,
            "outcome": outcome,
            "n_creators": int(n),
            "mean_novice_minus_established_gmd_year_z": mean,
            "standard_error": se,
            "t_value": t,
            "p_value": p,
            "bootstrap95_low": lo,
            "bootstrap95_high": hi,
        })
    out = pd.DataFrame(rows)
    out["p_adjust_bh_6"] = bh_adjust(out["p_value"])
    out["significant_bh05"] = out["p_adjust_bh_6"] < 0.05
    return out


def plot_quartile_asymmetry(asym, path):
    p = asym[
        (asym["score_scale"] == "raw")
        & (asym["tail_definition"] == "quartile")
    ].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    p = p.reset_index(drop=True)
    y = np.arange(len(p))
    x = 100.0 * p["mean_asymmetry_upper_minus_lower"].astype(float)
    lo = 100.0 * p["ci95_low"].astype(float)
    hi = 100.0 * p["ci95_high"].astype(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Upper-quartile minus lower-quartile novice excess (percentage points)")
    ax.set_title("Phase 5M v0.5 primary peak-versus-volatility asymmetry")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_upper_lower_quartile(tails, path):
    p = tails[
        (tails["score_scale"] == "raw")
        & (tails["tail_definition"] == "quartile")
    ].copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    labels = list(dict.fromkeys(p["label"].tolist()))
    ypos = {label: i for i, label in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(9, 5.8))
    for side, offset in [("upper", -0.10), ("lower", 0.10)]:
        g = p[p["tail_side"] == side]
        y = [ypos[v] + offset for v in g["label"]]
        ax.scatter(100.0 * g["mean_effect"], y, label=f"{side.title()} quartile")
    ax.axvline(0, linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Novice tail-share excess over opportunity (percentage points)")
    ax.set_title("Are both extremes concentrated in novice professional stages?")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_dispersion(disp, path):
    p = disp.copy()
    p["label"] = (
        p["role"].str.title()
        + " / "
        + p["outcome"].map({"critic_score": "Critic", "audience_score": "Audience"})
    )
    p = p.reset_index(drop=True)
    y = np.arange(len(p))
    x = p["mean_novice_minus_established_gmd_year_z"].astype(float)
    lo = p["bootstrap95_low"].astype(float)
    hi = p["bootstrap95_high"].astype(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt="o", capsize=3)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y, p["label"])
    ax.set_xlabel("Novice minus established Gini mean difference (release-year z units)")
    ax.set_title("Within-creator dispersion: novice vs established professional stage")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    scope = CFG["scope"]
    disp_cfg = CFG["dispersion_analysis"]

    # Lock all upstream states used by this branch.
    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v041_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v02_hashes"])

    exp = pd.read_csv(ROOT / inp["v03_experience_bridge"], low_memory=False)
    rec = pd.read_csv(ROOT / inp["phase5l_v02_reception_bridge"], low_memory=False)

    needed_rec = [
        "person_id", "role", "film_key", "release_year",
        *scope["raw_outcomes"], *scope["standardized_outcomes"],
    ]
    missing = set(needed_rec) - set(rec.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.2 reception bridge missing: {sorted(missing)}")

    rec = rec[needed_rec].copy()
    if rec.duplicated(["person_id", "role", "film_key"]).any():
        raise RuntimeError("Duplicate person-film-role keys in reception bridge.")

    x = exp.merge(
        rec,
        on=["person_id", "role", "film_key"],
        how="left",
        suffixes=("", "_reception"),
        validate="one_to_one",
    )
    mismatch = (
        pd.to_numeric(x["release_year"], errors="coerce").notna()
        & pd.to_numeric(x["release_year_reception"], errors="coerce").notna()
        & (
            pd.to_numeric(x["release_year"], errors="coerce")
            != pd.to_numeric(x["release_year_reception"], errors="coerce")
        )
    )
    if mismatch.any():
        raise RuntimeError(f"Release-year mismatch on {int(mismatch.sum())} rows.")
    x = x.drop(columns=["release_year_reception"])

    for col in scope["raw_outcomes"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
        if not x[col].dropna().between(0, 100).all():
            raise ValueError(f"{col} outside [0,100].")
    for col in scope["standardized_outcomes"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    x["primary_support_eligible"] = as_bool(x["primary_support_eligible"])
    base = x[
        x["primary_support_eligible"]
        & x["experience_stage"].isin(["novice", "established", "veteran"])
    ].copy()

    creator_stats = tail_creator_stats(
        base,
        roles=scope["roles"],
        raw_outcomes=scope["raw_outcomes"],
        z_outcomes=scope["standardized_outcomes"],
        cfg=CFG,
    )
    tail_tests, asym_tests = aggregate_tail_tests(creator_stats)

    dispersion_stats = dispersion_creator_stats(
        base,
        roles=scope["roles"],
        raw_outcomes=scope["raw_outcomes"],
        z_outcomes=scope["standardized_outcomes"],
        min_stage_n=int(disp_cfg["minimum_films_per_stage"]),
    )
    dispersion_tests = aggregate_dispersion_tests(
        dispersion_stats,
        reps=int(disp_cfg["bootstrap_repetitions"]),
        seed=int(disp_cfg["bootstrap_seed"]),
    )

    # Support audit.
    support_rows = []
    for role in scope["roles"]:
        for outcome, zcol in zip(scope["raw_outcomes"], scope["standardized_outcomes"]):
            for scale, score_col in [("raw", outcome), ("year_z", zcol)]:
                g = base[(base["role"] == role) & base[score_col].notna()].copy()
                per = (
                    g.groupby("person_id")
                    .agg(
                        n_films=("film_key", "nunique"),
                        has_novice=("experience_stage", lambda s: (s == "novice").any()),
                        has_established=("experience_stage", lambda s: (s == "established").any()),
                    )
                    .reset_index()
                )
                eligible5 = per[
                    (per["n_films"] >= int(CFG["tail_analysis"]["minimum_films_best_top2"]))
                    & per["has_novice"] & per["has_established"]
                ]
                eligible8 = per[
                    (per["n_films"] >= int(CFG["tail_analysis"]["minimum_films_quartile"]))
                    & per["has_novice"] & per["has_established"]
                ]
                support_rows.append({
                    "role": role,
                    "outcome": outcome,
                    "score_scale": scale,
                    "creators_min5_novice_established": int(len(eligible5)),
                    "creators_min8_novice_established": int(len(eligible8)),
                })
    support_audit = pd.DataFrame(support_rows)

    join_audit = {
        "version": CFG["version"],
        "experience_bridge_rows": int(len(exp)),
        "joined_rows": int(len(x)),
        "release_year_mismatches": int(mismatch.sum()),
        "raw_score_coverage": {
            col: float(x[col].notna().mean()) for col in scope["raw_outcomes"]
        },
        "year_z_coverage": {
            col: float(x[col].notna().mean()) for col in scope["standardized_outcomes"]
        },
    }

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v0.5",
        "status": "PEAK_VERSUS_VOLATILITY_MECHANISM_TEST",
        "primary_question": (
            "Is novice professional status disproportionately associated with highly received work "
            "without an equivalent concentration of poorly received work?"
        ),
        "primary_statistic": (
            "creator-balanced novice upper-quartile share excess minus novice lower-quartile "
            "share excess, using raw reception scores"
        ),
        "opportunity_adjustment": (
            "For each creator-role-outcome, compare the novice share of a score tail with the novice "
            "share of all observed films. Under the null, score-rank positions are exchangeable across "
            "the creator's observed experience-stage slots."
        ),
        "tail_ties": (
            "All ties at a tail cutoff share the remaining tail weight fractionally so the selected "
            "tail mass sums exactly to k."
        ),
        "primary_interpretation": {
            "positive_asymmetry": (
                "upper-tail reception is more concentrated in novice work than lower-tail reception, "
                "which is inconsistent with a purely symmetric volatility story"
            ),
            "upper_and_lower_both_positive_with_zero_asymmetry": (
                "novice work is compatible with greater two-sided volatility rather than a selective "
                "upper-tail concentration"
            ),
        },
        "secondary_tail_definitions": ["best1", "top2", "quartile"],
        "year_standardized_sensitivity": True,
        "dispersion_sensitivity": (
            "Within creators with >=3 novice and >=3 established films, compare stage-specific "
            "Gini mean differences on release-year-standardized reception scores."
        ),
        "randomization_p_value_boundary": (
            "Within-creator null variances are exact under rank-position exchangeability; aggregate "
            "p-values use a large-sample normal approximation and do not fully account for films "
            "shared across multiple creators."
        ),
        "causal_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v03_hash_manifest_verified": True,
        "v041_hash_manifest_verified": True,
        "phase5l_v02_hash_manifest_verified": True,
        "tail_definitions_frozen_before_v05_execution": True,
        "primary_raw_quartile_asymmetry_frozen_before_v05_execution": True,
        "year_z_quartile_sensitivity_frozen_before_v05_execution": True,
        "fractional_tie_rule_used": True,
        "creator_equal_weighting_used": True,
        "upper_lower_symmetry_test_explicit": True,
        "dispersion_gmd_sensitivity_used": True,
        "focal_multiplicity_adjusted": True,
        "overlapping_film_dependence_limitation_explicit": True,
        "causal_claims_allowed": False,
    }

    # Summary focused on primary and most diagnostic secondary outputs.
    primary_asym = asym_tests[
        (asym_tests["score_scale"] == "raw")
        & (asym_tests["tail_definition"] == "quartile")
    ].copy()
    z_asym = asym_tests[
        (asym_tests["score_scale"] == "year_z")
        & (asym_tests["tail_definition"] == "quartile")
    ].copy()

    model_rows = []
    for role in scope["roles"]:
        for outcome in scope["raw_outcomes"]:
            pa = primary_asym[
                (primary_asym["role"] == role) & (primary_asym["outcome"] == outcome)
            ].iloc[0]
            za = z_asym[
                (z_asym["role"] == role) & (z_asym["outcome"] == outcome)
            ].iloc[0]
            dt = dispersion_tests[
                (dispersion_tests["role"] == role)
                & (dispersion_tests["outcome"] == outcome)
            ]
            dr = dt.iloc[0] if len(dt) else None

            upper_q = tail_tests[
                (tail_tests["role"] == role)
                & (tail_tests["outcome"] == outcome)
                & (tail_tests["score_scale"] == "raw")
                & (tail_tests["tail_definition"] == "quartile")
                & (tail_tests["tail_side"] == "upper")
            ].iloc[0]
            lower_q = tail_tests[
                (tail_tests["role"] == role)
                & (tail_tests["outcome"] == outcome)
                & (tail_tests["score_scale"] == "raw")
                & (tail_tests["tail_definition"] == "quartile")
                & (tail_tests["tail_side"] == "lower")
            ].iloc[0]

            model_rows.append({
                "role": role,
                "outcome": outcome,
                "raw_quartile_upper_novice_excess_pp": 100.0 * float(upper_q["mean_effect"]),
                "raw_quartile_lower_novice_excess_pp": 100.0 * float(lower_q["mean_effect"]),
                "raw_quartile_asymmetry_pp": 100.0 * float(pa["mean_asymmetry_upper_minus_lower"]),
                "raw_quartile_asymmetry_ci95_pp": [
                    100.0 * float(pa["ci95_low"]),
                    100.0 * float(pa["ci95_high"]),
                ],
                "raw_quartile_asymmetry_bh_p": float(pa["p_adjust_bh_primary_raw_quartile_6"]),
                "year_z_quartile_asymmetry_pp": 100.0 * float(za["mean_asymmetry_upper_minus_lower"]),
                "year_z_quartile_asymmetry_bh_p": float(za["p_adjust_bh_year_z_quartile_6"]),
                "dispersion_novice_minus_established_gmd_year_z": (
                    None if dr is None else float(dr["mean_novice_minus_established_gmd_year_z"])
                ),
                "dispersion_bh_p": None if dr is None else float(dr["p_adjust_bh_6"]),
            })

    summary = {
        "version": CFG["version"],
        "primary_hypothesis": "novice upper-tail concentration exceeds novice lower-tail concentration",
        "models": model_rows,
        "causal_claims_made": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figure_dir"}}
    figdir = ROOT / out["figure_dir"]

    write_csv_gz(paths["tail_creator_stats"], creator_stats)
    write_csv(paths["tail_tests"], tail_tests)
    write_csv(paths["asymmetry_tests"], asym_tests)
    write_csv_gz(paths["dispersion_creator_stats"], dispersion_stats)
    write_csv(paths["dispersion_tests"], dispersion_tests)
    write_csv(paths["support_audit"], support_audit)
    write_json(paths["outcome_join_audit"], join_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figures = [
        plot_quartile_asymmetry(
            asym_tests,
            figdir / "phase5m_v05_primary_quartile_asymmetry_forest.png",
        ),
        plot_upper_lower_quartile(
            tail_tests,
            figdir / "phase5m_v05_upper_lower_quartile_excess.png",
        ),
        plot_dispersion(
            dispersion_tests,
            figdir / "phase5m_v05_novice_established_dispersion_forest.png",
        ),
    ]

    complete = (
        "PASS — Phase 5M v0.5 peak-versus-volatility mechanism analysis complete.\n"
        "Primary test: novice upper-quartile excess minus novice lower-quartile excess\n"
        "Opportunity-adjusted within creator: YES\n"
        "Fractional tie handling: YES\n"
        "Year-standardized quartile sensitivity: YES\n"
        "Novice-vs-established dispersion sensitivity: YES\n"
        "Primary BH multiplicity correction: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["tail_creator_stats"], paths["tail_tests"], paths["asymmetry_tests"],
        paths["dispersion_creator_stats"], paths["dispersion_tests"],
        paths["support_audit"], paths["outcome_join_audit"], paths["protocol"],
        paths["compliance"], paths["summary"], paths["reports_complete"], *figures,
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

    print("PASS — Phase 5M v0.5 peak-versus-volatility mechanism analysis complete.")
    print("")
    print("PRIMARY — raw-score novice upper-quartile excess minus lower-quartile excess")
    print("(positive = upper tail is more concentrated in novice work than lower tail)")
    for role in scope["roles"]:
        for outcome in scope["raw_outcomes"]:
            r = primary_asym[
                (primary_asym["role"] == role)
                & (primary_asym["outcome"] == outcome)
            ].iloc[0]
            upper = tail_tests[
                (tail_tests["role"] == role)
                & (tail_tests["outcome"] == outcome)
                & (tail_tests["score_scale"] == "raw")
                & (tail_tests["tail_definition"] == "quartile")
                & (tail_tests["tail_side"] == "upper")
            ].iloc[0]
            lower = tail_tests[
                (tail_tests["role"] == role)
                & (tail_tests["outcome"] == outcome)
                & (tail_tests["score_scale"] == "raw")
                & (tail_tests["tail_definition"] == "quartile")
                & (tail_tests["tail_side"] == "lower")
            ].iloc[0]
            print(
                f"{role.title()} / {outcome}: upper excess={100*upper['mean_effect']:+.2f} pp; "
                f"lower excess={100*lower['mean_effect']:+.2f} pp; "
                f"asymmetry={100*r['mean_asymmetry_upper_minus_lower']:+.2f} pp "
                f"(95% CI {100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}); "
                f"BH p={r['p_adjust_bh_primary_raw_quartile_6']:.6g}"
            )

    print("")
    print("YEAR-Z QUARTILE SENSITIVITY — same asymmetry after release-year standardization")
    for role in scope["roles"]:
        for outcome in scope["raw_outcomes"]:
            r = z_asym[
                (z_asym["role"] == role)
                & (z_asym["outcome"] == outcome)
            ].iloc[0]
            print(
                f"{role.title()} / {outcome}: asymmetry="
                f"{100*r['mean_asymmetry_upper_minus_lower']:+.2f} pp; "
                f"BH p={r['p_adjust_bh_year_z_quartile_6']:.6g}"
            )

    print("")
    print("DISPERSION — novice minus established within-creator Gini mean difference")
    print("(release-year-standardized score units; positive = novice work more dispersed)")
    for role in scope["roles"]:
        for outcome in scope["raw_outcomes"]:
            r = dispersion_tests[
                (dispersion_tests["role"] == role)
                & (dispersion_tests["outcome"] == outcome)
            ]
            if len(r):
                rr = r.iloc[0]
                print(
                    f"{role.title()} / {outcome}: {rr['mean_novice_minus_established_gmd_year_z']:+.4f} "
                    f"(bootstrap 95% CI {rr['bootstrap95_low']:+.4f}, {rr['bootstrap95_high']:+.4f}); "
                    f"BH p={rr['p_adjust_bh_6']:.6g}; n={int(rr['n_creators']):,}"
                )
            else:
                print(f"{role.title()} / {outcome}: insufficient paired dispersion support")

    print("")
    print("Interpretation boundary: tail concentration/volatility association, not causal creator quality.")
    print("Shared films across creators remain an approximation limitation for aggregate randomization p-values.")
    print("Causal claims made: 0")
    print(f"Figures written: {len(figures)}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
