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

from dmc_thesis.phase5l_v04 import (
    aggregate_randomization_test,
    bh_adjust,
    holm_adjust,
    sha256_file,
    stage_from_age_band,
    tied_best_fractional_registry,
    verify_hash_manifest,
)

CFG_PATH = ROOT / "config" / "phase5l_creator_age_v04.yaml"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.casefold().map({"true": True, "false": False}).fillna(False)


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    out = cfg["outputs"]
    pri = cfg["primary"]
    inf = cfg["inference"]

    verify_hash_manifest(ROOT, ROOT / inp["v01_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v02_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v03_hashes"])

    bridge = pd.read_csv(ROOT / inp["v02_bridge"], low_memory=False)
    support = pd.read_csv(ROOT / inp["v01_creator_support"], low_memory=False)

    supported = support[as_bool(support["primary_support_eligible"])][["person_id", "role"]].drop_duplicates()
    supported["_primary_supported"] = True
    x = bridge.merge(supported, on=["person_id", "role"], how="left")
    x = x[x["_primary_supported"] == True].copy()
    x["age_stage"] = x["age_band"].map(stage_from_age_band)

    registry_rows = []
    support_rows = []

    min_films = int(pri["minimum_valid_films"])
    min_bands = int(pri["minimum_distinct_age_bands"])

    for role in pri["roles"]:
        rg = x[x["role"] == role]
        for outcome in pri["outcomes"]:
            eligible_count = 0
            excluded_few_films = 0
            excluded_few_bands = 0
            for pid, g in rg.groupby("person_id", sort=True):
                valid = g[
                    g[outcome].notna()
                    & g["age_at_release"].notna()
                    & g["age_band"].notna()
                    & g["film_key"].notna()
                ].copy()
                n_films = int(valid["film_key"].nunique())
                n_bands = int(valid["age_band"].nunique())
                if n_films < min_films:
                    excluded_few_films += 1
                    continue
                if n_bands < min_bands:
                    excluded_few_bands += 1
                    continue
                eligible_count += 1
                row = tied_best_fractional_registry(valid, outcome=outcome)
                row.update({"person_id": pid, "role": role, "outcome": outcome})
                registry_rows.append(row)

            support_rows.append({
                "role": role,
                "outcome": outcome,
                "primary_supported_creators_available": int(rg["person_id"].nunique()),
                "personal_best_eligible_creators": int(eligible_count),
                "excluded_too_few_valid_films": int(excluded_few_films),
                "excluded_too_few_age_bands": int(excluded_few_bands),
            })

    registry = pd.DataFrame(registry_rows)
    support_audit = pd.DataFrame(support_rows)
    if len(registry) == 0:
        raise RuntimeError("No creators eligible for Phase 5L v0.4.")

    stage_rows = []
    mean_age_rows = []

    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            g = registry[(registry["role"] == role) & (registry["outcome"] == outcome)].copy()
            if len(g) < int(inf["normal_approximation_min_creators"]):
                raise RuntimeError(f"Too few creators for v0.4 inference: {role}/{outcome}")

            for stage in pri["primary_stage_contrasts"]:
                tst = aggregate_randomization_test(
                    g,
                    value_col=f"{stage}_best_share_excess",
                    variance_col=f"{stage}_null_variance_best_share",
                )
                stage_rows.append({
                    "role": role,
                    "outcome": outcome,
                    "stage": stage,
                    "observed_best_share": float(g[f"{stage}_best_share"].mean()),
                    "expected_opportunity_share": float(g[f"{stage}_film_share"].mean()),
                    **tst,
                })

            mt = aggregate_randomization_test(
                g,
                value_col="best_mean_age_shift_vs_opportunity",
                variance_col="null_variance_best_mean_age",
            )
            mean_age_rows.append({
                "role": role,
                "outcome": outcome,
                "observed_mean_personal_best_age": float(g["best_fractional_mean_age"].mean()),
                "expected_mean_age_under_opportunity_null": float(g["mean_observed_age"].mean()),
                **mt,
            })

    stage_tests = pd.DataFrame(stage_rows)
    mean_age_tests = pd.DataFrame(mean_age_rows)

    stage_tests["p_adjust_bh_12_tests"] = bh_adjust(stage_tests["p_value"])
    mean_age_tests["p_adjust_holm_6_tests"] = holm_adjust(mean_age_tests["p_value"])
    alpha = float(inf["alpha"])
    stage_tests["significant_fdr05"] = stage_tests["p_adjust_bh_12_tests"] < alpha
    mean_age_tests["significant_holm05"] = mean_age_tests["p_adjust_holm_6_tests"] < alpha

    protocol = {
        "version": cfg["version"],
        "phase": "Phase 5L v0.4",
        "status": "PERSONAL_BEST_OPPORTUNITY_ADJUSTED_RANDOMIZATION_INFERENCE",
        "sample": pri["sample"],
        "roles": list(pri["roles"]),
        "outcomes": list(pri["outcomes"]),
        "tie_policy": pri["tie_policy"],
        "opportunity_null": (
            "Within each creator-role-outcome, the observed score multiset is exchangeable across "
            "that creator's observed film-age slots. If m films tie at the maximum among n films, "
            "their null positions are a uniformly random subset of size m."
        ),
        "stage_test": (
            "Observed fractional share of tied personal-best films in young/older stages minus "
            "the creator's opportunity share of films in that stage; aggregated equally across creators."
        ),
        "mean_age_test": (
            "Observed mean age among tied personal-best films minus the creator's mean observed film age; "
            "aggregated equally across creators."
        ),
        "exact_null_moments": True,
        "monte_carlo_permutations_required": False,
        "stage_multiplicity": inf["stage_multiple_testing"],
        "mean_age_multiplicity": inf["mean_age_multiple_testing"],
        "causal_age_effect_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
        "next_stage": "review_personal_best_results_then_freeze_survivorship_and_career_age_sensitivity",
    }

    compliance = {
        "version": cfg["version"],
        "v01_hash_manifest_verified": True,
        "v02_hash_manifest_verified": True,
        "v03_hash_manifest_verified": True,
        "v01_primary_support_rule_modified": False,
        "age_stage_cutpoints_modified": False,
        "ties_resolved_by_earliest_age": False,
        "ties_fractionally_weighted": True,
        "within_creator_opportunity_adjustment": True,
        "creator_equal_weighting": True,
        "multiple_testing_adjusted": True,
        "causal_claims_allowed": False,
        "ready_for_interpretation": True,
    }

    summary_models = []
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            s = stage_tests[(stage_tests["role"] == role) & (stage_tests["outcome"] == outcome)]
            m = mean_age_tests[(mean_age_tests["role"] == role) & (mean_age_tests["outcome"] == outcome)].iloc[0]
            summary_models.append({
                "role": role,
                "outcome": outcome,
                "eligible_creators": int(m["n_creators"]),
                "mean_personal_best_age": float(m["observed_mean_personal_best_age"]),
                "opportunity_expected_mean_age": float(m["expected_mean_age_under_opportunity_null"]),
                "mean_best_age_shift_years": float(m["observed_mean_excess"]),
                "mean_age_p_holm": float(m["p_adjust_holm_6_tests"]),
                "mean_age_significant_holm05": bool(m["significant_holm05"]),
                "stage_results": {
                    row["stage"]: {
                        "observed_best_share": float(row["observed_best_share"]),
                        "expected_opportunity_share": float(row["expected_opportunity_share"]),
                        "excess_share": float(row["observed_mean_excess"]),
                        "p_bh": float(row["p_adjust_bh_12_tests"]),
                        "significant_fdr05": bool(row["significant_fdr05"]),
                    }
                    for _, row in s.iterrows()
                },
            })

    summary = {
        "version": cfg["version"],
        "role_outcome_models": 6,
        "stage_tests": int(len(stage_tests)),
        "mean_age_tests": int(len(mean_age_tests)),
        "models": summary_models,
        "causal_claims_made": 0,
        "ready_for_interpretation": True,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["creator_best_registry"], registry)
    write_csv(paths["stage_tests"], stage_tests)
    write_csv(paths["mean_age_tests"], mean_age_tests)
    write_csv(paths["support_audit"], support_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5L v0.4 personal-best opportunity-adjusted analysis complete.\n"
        f"Creator-role-outcome registry rows: {len(registry):,}\n"
        f"Primary stage excess tests: {len(stage_tests)}\n"
        f"Mean personal-best age tests: {len(mean_age_tests)}\n"
        "Tie handling: fractional across all maximum-score films\n"
        "Opportunity adjustment: within creator\n"
        "Multiple-testing adjustment: YES\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["creator_best_registry"], paths["stage_tests"], paths["mean_age_tests"],
        paths["support_audit"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"],
    ]
    hashes = {
        "version": cfg["version"],
        "files": {
            str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in hash_targets
        },
    }
    write_json(paths["hashes"], hashes)

    print("PASS — Phase 5L v0.4 personal-best opportunity-adjusted analysis complete.")
    print("Null: personal-best score positions are exchangeable across each creator's observed film ages.")
    print("Ties: all maximum-score films receive equal fractional best-work weight.")
    print("")
    for role in pri["roles"]:
        for outcome in pri["outcomes"]:
            m = mean_age_tests[(mean_age_tests["role"] == role) & (mean_age_tests["outcome"] == outcome)].iloc[0]
            print(
                f"{role.title()} / {outcome}: best-age shift "
                f"{m['observed_mean_excess']:+.2f} years vs opportunity "
                f"(Holm p={m['p_adjust_holm_6_tests']:.6g})"
            )
            s = stage_tests[(stage_tests["role"] == role) & (stage_tests["outcome"] == outcome)]
            for _, row in s.iterrows():
                print(
                    f"  {row['stage']} best-share excess: "
                    f"{100*row['observed_mean_excess']:+.2f} percentage points "
                    f"(observed {100*row['observed_best_share']:.2f}% vs expected "
                    f"{100*row['expected_opportunity_share']:.2f}%; "
                    f"BH p={row['p_adjust_bh_12_tests']:.6g})"
                )
    print("")
    print("Causal claims made: 0")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
