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

from dmc_thesis.phase5m_v13 import (
    matched_target_support,
    sha256_file,
    trigger_rows,
    verify_hash_manifest,
)

CFG = yaml.safe_load(
    (ROOT / "config/phase5m_bounded_ipcw_freeze_v13.yaml").read_text(encoding="utf-8")
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def main():
    inp = CFG["inputs"]
    out = CFG["outputs"]
    trig = CFG["diagnostic_trigger"]

    verify_hash_manifest(ROOT, ROOT / inp["v11_hashes"])
    verify_hash_manifest(ROOT, ROOT / inp["v12_hashes"])

    target = pd.read_csv(ROOT / inp["v11_target_bridge"], low_memory=False)
    selection = pd.read_csv(ROOT / inp["v11_selection_year_bridge"], low_memory=False)
    wd = pd.read_csv(ROOT / inp["v12_weight_diagnostics"])
    v12_summary = json.loads((ROOT / inp["v12_summary"]).read_text(encoding="utf-8"))

    threshold = float(trig["require_any_v12_denominator_clip_share_gt"])
    trigger = trigger_rows(wd, threshold)
    if not trigger["triggered_bounded_model_sensitivity"].any():
        raise RuntimeError(
            "v1.2 did not trigger the predeclared denominator-clipping warning; "
            "bounded-propensity repair is not authorized."
        )

    support = matched_target_support(target)
    if (support["target_rows"] <= 0).any():
        raise RuntimeError("A role has no matched v1.2 target support.")

    protocol = {
        "version": CFG["version"],
        "phase": "Phase 5M v1.3",
        "status": "POST_V12_BOUNDED_PROPENSITY_IPCW_DESIGN_FREEZE",
        "trigger": (
            "At least one Phase 5M v1.2 FE-LPM denominator prediction clipping share "
            f"exceeded {threshold:.0%}. In fact the trigger is evaluated directly from "
            "the hashed v1.2 weight-diagnostic output."
        ),
        "timing_boundary": (
            "This sensitivity was designed after v1.2 weighting results were observed. "
            "It is therefore a post-result model-form robustness branch, not a pre-v1.2 "
            "preregistered analysis."
        ),
        "future_v14_selection_model": (
            "Sparse L2-penalized logistic continuation model with creator and prior-year "
            "one-hot effects. Denominator includes lagged same-source reception; numerator "
            "omits reception. Primary C=1, sensitivity C=0.1 and 10."
        ),
        "future_v14_weights": (
            "Stabilized numerator/denominator probability ratio for observed continuers; "
            "primary 1/99 truncation, 5/95 sensitivity; one-step lagged weights only."
        ),
        "future_v14_trajectory": (
            "Use the exact v1.2 target rows and exact v1.2 reception model specification. "
            "Compare unweighted, C=1 logistic IPCW, and C-sensitivity IPCW estimates."
        ),
        "why_logistic": (
            "The v1.2 FE-LPM generated many fitted continuation values outside the admissible "
            "probability range, forcing extensive clipping. Logistic regression is bounded by "
            "construction; ridge regularization prevents infinite sparse creator/year effects."
        ),
        "positivity_boundary": (
            "Continuation probabilities close to one are expected for high-continuation roles "
            "and are not by themselves a positivity failure for continuer weights. The main "
            "instability flags are denominator probabilities near zero, extreme weights, or low ESS."
        ),
        "models_fit_in_v13": 0,
        "reception_columns_loaded_in_v13": False,
        "causal_claim_allowed": False,
    }

    compliance = {
        "version": CFG["version"],
        "v11_hash_manifest_verified": True,
        "v12_hash_manifest_verified": True,
        "bounded_branch_triggered_by_frozen_v12_diagnostic": True,
        "trigger_depends_on_weight_diagnostic_not_trajectory_direction": True,
        "same_v11_v12_target_rows_frozen_for_v14": True,
        "same_v12_trajectory_spec_frozen_for_v14": True,
        "logistic_primary_C_1_frozen": True,
        "logistic_C_0_1_and_10_sensitivities_frozen": True,
        "primary_1_99_truncation_retained": True,
        "sensitivity_5_95_truncation_retained": True,
        "one_step_non_cumulative_weighting_retained": True,
        "bounded_propensity_models_fit": 0,
        "weighted_reception_models_fit": 0,
        "reception_columns_loaded": False,
        "post_v12_model_form_sensitivity_explicit": True,
        "causal_claims_allowed": False,
    }

    summary = {
        "version": CFG["version"],
        "v12_warning_cells": int(trigger["diagnostic_warning"].astype(str).str.casefold().eq("true").sum()),
        "v12_denominator_clip_trigger_cells": int(
            trigger["triggered_bounded_model_sensitivity"].sum()
        ),
        "v12_warning_count_from_summary": int(
            v12_summary.get("positivity_or_weight_warning_count", -1)
        ),
        "roles": {
            r["role"]: {
                "target_rows": int(r["target_rows"]),
                "target_creators": int(r["target_creators"]),
                "target_unique_films": int(r["target_unique_films"]),
                "novice_rows": int(r["novice_rows"]),
                "established_rows": int(r["established_rows"]),
            }
            for _, r in support.iterrows()
        },
        "ready_for_v14": True,
        "bounded_propensity_models_fit": 0,
        "weighted_reception_models_fit": 0,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv(paths["support_audit"], support)
    write_csv(paths["v12_trigger_audit"], trigger)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v1.3 bounded-propensity IPCW design freeze complete.\n"
        f"v1.2 denominator-clipping trigger cells: "
        f"{int(trigger['triggered_bounded_model_sensitivity'].sum())}/6\n"
        "Bounded propensity models fit: 0\n"
        "Weighted reception models fit: 0\n"
        "Reception columns loaded: NO\n"
        "Ready for Phase 5M v1.4: YES\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets = [
        paths["support_audit"], paths["v12_trigger_audit"],
        paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"],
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

    print("PASS — Phase 5M v1.3 bounded-propensity IPCW design freeze complete.")
    print(
        f"v1.2 denominator-clipping trigger cells: "
        f"{int(trigger['triggered_bounded_model_sensitivity'].sum())}/6"
    )
    print("Bounded propensity models fit: 0")
    print("Weighted reception models fit: 0")
    print("Reception columns loaded: NO")
    print("")
    print("FROZEN v1.2 TARGET SUPPORT")
    for _, r in support.iterrows():
        print(
            f"{r['role'].title()}: rows={int(r['target_rows']):,}; "
            f"creators={int(r['target_creators']):,}; "
            f"films={int(r['target_unique_films']):,}; "
            f"novice={int(r['novice_rows']):,}; "
            f"established={int(r['established_rows']):,}"
        )
    print("")
    print("Future v1.4 primary bounded propensity: sparse ridge-logit, C=1.")
    print("Penalty sensitivities frozen: C=0.1 and C=10.")
    print("Same target rows, same trajectory estimand, same 1/99 primary truncation.")
    print("Ready for Phase 5M v1.4: YES")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
