from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dmc_thesis.phase5k_v03 import (
    PRIMARY_OUTCOMES,
    build_claims,
    ci_spans_zero,
    deterministic_sha256,
    figure_role_from_row,
    write_csv,
    write_json,
)

R = ROOT / "reports" / "phase5k"

REQUIRED = {
    "v01_summary": R / "phase5k_v01_summary.json",
    "v02_summary": R / "phase5k_v02_summary.json",
    "matched": R / "phase5k_v02_matched_results_summary.csv",
    "winner": R / "phase5k_v02_winner_prepost_results.csv",
    "category": R / "phase5k_v02_category_results.csv",
    "figures": R / "phase5k_v02_figure_registry.csv",
    "design": R / "phase5k_v02_design_compliance.json",
    "dependence_summary": R / "phase5k_v02_control_dependence_sensitivity_summary.json",
    "dependence": R / "phase5k_v02_person_linked_multiplier_bootstrap.csv",
    "loo": R / "phase5k_v02_repeated_control_leave_one_person_out.csv",
}

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

for name, path in REQUIRED.items():
    if not path.is_file():
        raise FileNotFoundError(f"Missing required frozen Phase 5K input ({name}): {path}")

v01 = read_json(REQUIRED["v01_summary"])
v02 = read_json(REQUIRED["v02_summary"])
dep_summary = read_json(REQUIRED["dependence_summary"])

matched = pd.read_csv(REQUIRED["matched"], low_memory=False)
winner = pd.read_csv(REQUIRED["winner"], low_memory=False)
category = pd.read_csv(REQUIRED["category"], low_memory=False)
figures = pd.read_csv(REQUIRED["figures"], low_memory=False)
dependence = pd.read_csv(REQUIRED["dependence"], low_memory=False)
loo = pd.read_csv(REQUIRED["loo"], low_memory=False)

assert bool(v01["design_freeze_ready_for_v02"]) is True
assert int(v01["resolved_first_win_events"]) == 145
assert int(v01["unresolved_event_identities"]) == 0
assert int(v01["unresolved_control_identities"]) == 0

assert int(v02["winner_units"]) == 76
assert int(v02["primary_matched_winner_events"]) == 62
assert int(v02["primary_matched_control_rows"]) == 112
assert int(v02["winner_events_without_eligible_matched_control"]) == 14
assert int(v02["estimator_model_fits_performed"]) == 0
assert int(v02["formal_null_hypothesis_tests_performed"]) == 0
assert bool(v02["causal_claim_allowed"]) is False

assert int(dep_summary["matched_control_rows"]) == 112
assert int(dep_summary["unique_matched_control_people"]) == 93
assert int(dep_summary["repeated_control_people"]) == 14
assert int(dep_summary["duplicate_control_event_rows_beyond_unique_people"]) == 19

try:
    frozen_commit = subprocess.check_output(
        ["git", "rev-parse", "phase5k-v0.2^{commit}"],
        cwd=ROOT,
        text=True,
    ).strip()
except Exception as exc:
    raise RuntimeError(
        "The annotated git tag phase5k-v0.2 must exist before Phase 5K v0.3 reporting closeout."
    ) from exc

registry_rows = []

for r in matched.itertuples(index=False):
    registry_rows.append(
        {
            "result_family": "matched_same_year_category_change_contrast",
            "result_tier": "principal" if str(r.control_set_aggregation) == "median_control_change" else "sensitivity",
            "outcome": r.outcome,
            "aggregation": r.control_set_aggregation,
            "n": int(r.n),
            "mean": float(r.mean),
            "mean_ci_low": float(r.mean_bootstrap_ci_low),
            "mean_ci_high": float(r.mean_bootstrap_ci_high),
            "median": float(r.median),
            "median_ci_low": float(r.median_bootstrap_ci_low),
            "median_ci_high": float(r.median_bootstrap_ci_high),
            "formal_test": False,
            "causal_interpretation_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_matched_results_summary.csv",
        }
    )

for r in winner.itertuples(index=False):
    registry_rows.append(
        {
            "result_family": "winner_within_person_prepost",
            "result_tier": "secondary_descriptive",
            "outcome": r.outcome,
            "aggregation": "not_applicable",
            "n": int(r.n),
            "mean": float(r.mean),
            "mean_ci_low": float(r.mean_bootstrap_ci_low),
            "mean_ci_high": float(r.mean_bootstrap_ci_high),
            "median": float(r.median),
            "median_ci_low": float(r.median_bootstrap_ci_low),
            "median_ci_high": float(r.median_bootstrap_ci_high),
            "formal_test": False,
            "causal_interpretation_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_winner_prepost_results.csv",
        }
    )

for r in dependence.itertuples(index=False):
    registry_rows.append(
        {
            "result_family": "person_linked_multiplier_bootstrap_sensitivity",
            "result_tier": "robustness",
            "outcome": r.outcome,
            "aggregation": r.control_set_aggregation,
            "n": int(r.matched_events),
            "mean": float(r.primary_mean_contrast),
            "mean_ci_low": float(r.multiplier_mean_interval_low),
            "mean_ci_high": float(r.multiplier_mean_interval_high),
            "median": float(r.primary_median_contrast),
            "median_ci_low": float(r.multiplier_median_interval_low),
            "median_ci_high": float(r.multiplier_median_interval_high),
            "formal_test": False,
            "causal_interpretation_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_person_linked_multiplier_bootstrap.csv",
        }
    )

registry = pd.DataFrame(registry_rows)
write_csv(registry, R / "phase5k_v03_canonical_results_registry.csv")

claims = build_claims(matched, winner, dependence)
write_csv(claims, R / "phase5k_v03_claims_registry.csv")

audit = pd.DataFrame(
    [
        ["Phase 5K v0.1.3", "Oscar identity/event/support/control design freeze", False, 0, 0, False, "frozen"],
        ["Phase 5K v0.2", "Frozen-design descriptive reception analysis", True, 0, 0, False, "frozen_at_phase5k-v0.2"],
        ["Phase 5K v0.2 dependence sensitivity", "Repeated-control dependence diagnostic", False, 0, 0, False, "frozen_supporting_robustness"],
        ["Phase 5K v0.3", "Reporting closeout and thesis-integration bridge only", False, 0, 0, False, "current_reporting_phase"],
    ],
    columns=[
        "stage", "purpose", "reception_outcomes_read", "estimator_model_fits",
        "formal_null_tests", "causal_claim_allowed", "status",
    ],
)
write_csv(audit, R / "phase5k_v03_methods_analysis_audit.csv")

limitations = pd.DataFrame(
    [
        ["K01","causal_identification","The event study is descriptive and does not identify a causal effect of winning an acting Oscar.","Use association/descriptive language only; do not use causal Oscar-effect language.","material"],
        ["K02","matched_sample","Only 62 of 76 support-eligible winner events have at least one eligible same-year/category matched control.","Distinguish the 76-winner within-person analysis from the 62-event primary matched analysis.","material"],
        ["K03","control_recurrence","The 112 matched control-event rows represent 93 unique people; 14 controls recur across events.","Report the person-linked multiplier-bootstrap and leave-one-repeated-control-person-out sensitivity.","moderate"],
        ["K04","snapshot_semantics","Rotten Tomatoes outcomes are point-in-time snapshot reception measures rather than release-week reception.","Interpret PRE/POST comparisons as differences in later observed snapshot reception across filmographies.","material"],
        ["K05","support_threshold","The primary winner analysis requires at least three qualifying acting-credit films in both frozen PRE and POST windows.","Generalization is to support-eligible acting careers, not every Oscar winner.","material"],
        ["K06","event_window","PRE is Y-4 through Y excluding the nominated event film; Y+1 is washed out; POST is Y+2 through Y+6.","Interpretation is specific to the predeclared medium-horizon windows.","moderate"],
        ["K07","control_contamination","Controls are restricted by the frozen prior/later acting-win contamination rules.","Do not generalize the comparison to all nominees irrespective of later winner status.","moderate"],
        ["K08","aggregation","Person-period summaries use medians across qualifying films; matched sets use median control change primarily with mean-control sensitivity.","Treat the mean-control specification as sensitivity rather than a separately selected primary estimand.","moderate"],
        ["K09","category_subgroups","Award-category analyses have small matched-event counts and were not subjected to formal multiplicity-controlled testing.","Keep category-specific patterns exploratory and out of the principal thesis claim.","material"],
        ["K10","formal_inference","No formal null-hypothesis tests were performed in Phase 5K v0.2.","Bootstrap intervals are descriptive uncertainty summaries, not a license to report post-hoc significance claims.","moderate"],
        ["K11","identity_backbone","A small number of Academy event films were verified outside the frozen Phase 1A film backbone.","Do not invent internal film IDs; preserve the documented outside-backbone exception semantics.","moderate"],
        ["K12","post_primary_status","Phase 5K was executed after the thesis's original primary predictive experiment and is supplementary evidence.","Do not retroactively redefine the locked Phase 2C primary predictive results or Phase 4A reporting hierarchy.","material"],
    ],
    columns=["limitation_id","category","limitation","reporting_implication","severity"],
)
write_csv(limitations, R / "phase5k_v03_limitations_registry.csv")

rq = pd.DataFrame(
    [
        ["SUPP-RQ1","Do first-time acting Oscar winners show a descriptive change in later film reception after the win?","winner_within_person_prepost","76 support-eligible winner events; frozen PRE/POST medians across four reception outcomes","Audience reception declines descriptively within winners, while critic reception and disagreement measures show little aggregate change.","reports/phase5k/phase5k_v02_winner_prepost_results.csv","secondary_supplementary"],
        ["SUPP-RQ2","Are post-win reception changes distinct from those of comparable non-winning nominees?","matched_same_year_category_change_contrast","62 support-eligible winner events matched to 112 eligible same-year/category control-event rows","No distinct overall matched shift is apparent for critic score, audience score, signed gap, or absolute disagreement.","reports/phase5k/phase5k_v02_matched_results_summary.csv","principal_phase5k"],
        ["SUPP-RQ3","Does winning appear to change critic-audience disagreement?","score_gap_and_absolute_score_gap","Primary matched signed-gap and absolute-gap contrasts","Neither signed nor absolute critic-audience disagreement shows a distinct overall matched post-win shift.","reports/phase5k/phase5k_v02_matched_results_summary.csv","principal_phase5k"],
        ["SUPP-RQ4","Do results vary across acting-award categories?","category_descriptive_heterogeneity","Winner-only and matched category summaries","Some category patterns appear heterogeneous, but subgroup results remain exploratory because samples are small and no multiplicity-controlled formal testing was performed.","reports/phase5k/phase5k_v02_category_results.csv","exploratory_only"],
        ["SUPP-RQ5","Are the primary matched conclusions sensitive to recurring control performers?","control_dependence_sensitivity","Leave-one-repeated-control-person-out analysis plus person-linked multiplier bootstrap","Repeated-control dependence is present but does not materially alter the overall matched conclusion.","reports/phase5k/phase5k_v02_person_linked_multiplier_bootstrap.csv; reports/phase5k/phase5k_v02_repeated_control_leave_one_person_out.csv","robustness"],
    ],
    columns=[
        "rq_id","operational_research_question","analysis_component","canonical_evidence",
        "supported_conclusion","source_reports","relationship_to_thesis",
    ],
)
write_csv(rq, R / "phase5k_v03_research_question_evidence_bridge.csv")

figsel = figures.copy()
roles = figsel.apply(figure_role_from_row, axis=1)
figsel["reporting_role"] = [x[0] for x in roles]
figsel["selection_rationale"] = [x[1] for x in roles]
figsel["phase5k_v02_primary_result_redefinition_allowed"] = False
write_csv(figsel, R / "phase5k_v03_figure_selection.csv")

primary = matched[matched["control_set_aggregation"].astype(str).eq("median_control_change")].copy()
primary_results = {}
for outcome in PRIMARY_OUTCOMES:
    r = primary[primary["outcome"].astype(str).eq(outcome)].iloc[0]
    primary_results[outcome] = {
        "mean_contrast": float(r["mean"]),
        "mean_bootstrap_ci": [float(r["mean_bootstrap_ci_low"]), float(r["mean_bootstrap_ci_high"])],
        "ci_spans_zero": ci_spans_zero(float(r["mean_bootstrap_ci_low"]), float(r["mean_bootstrap_ci_high"])),
    }

guide = {
    "status": "analytical_scaffold_not_submission_ready_prose",
    "frozen_phase5k_v02_commit": frozen_commit,
    "principal_matched_sample": {"winner_events": 62, "control_event_rows": 112, "winner_units_total": 76},
    "principal_results": primary_results,
    "principal_interpretation": "Across the frozen matched sample, first-time acting Oscar winners do not show a distinct overall post-award shift in critic reception, audience reception, or critic-audience disagreement relative to eligible non-winning nominees from the same award year and acting category.",
    "secondary_interpretation": "Within winners, audience reception declines descriptively, but that decline is not winner-specific because the matched audience contrast is approximately null.",
    "robustness_interpretation": "Repeated control performers create cross-event dependence, but dependence-aware sensitivity analyses do not materially alter the overall matched conclusion.",
    "exploratory_boundary": "Category-specific patterns remain exploratory and should not be promoted to principal findings.",
    "prohibited_language": [
        "winning an Oscar caused reception to change",
        "the Oscar win had no causal effect",
        "statistically significant Oscar effect",
    ],
}
write_json(guide, R / "phase5k_v03_thesis_interpretation_guide.json")

summary = {
    "version": "phase5k_reporting_closeout_v0.3",
    "source_freeze_tag": "phase5k-v0.2",
    "source_freeze_commit": frozen_commit,
    "canonical_result_registry_rows": int(len(registry)),
    "claims_registry_rows": int(len(claims)),
    "limitations_registry_rows": int(len(limitations)),
    "research_question_evidence_rows": int(len(rq)),
    "figures_accounted_for": int(len(figsel)),
    "estimator_model_fits_performed": 0,
    "formal_null_hypothesis_tests_performed": 0,
    "new_reception_comparisons_performed": 0,
    "new_model_feature_hyperparameter_selection_performed": False,
    "phase5k_v02_results_modified": False,
    "phase4a_results_modified": False,
    "causal_claim_allowed": False,
}
write_json(summary, R / "phase5k_v03_summary.json")

compliance = {
    "source_phase5k_v02_tag_verified": True,
    "source_phase5k_v02_commit": frozen_commit,
    "phase5k_v02_primary_results_recomputed": False,
    "phase5k_v02_files_modified": False,
    "phase4a_files_modified": False,
    "new_reception_outcomes_read_from_phase1c": False,
    "new_estimator_fits": 0,
    "new_formal_null_tests": 0,
    "new_selection": False,
    "causal_claim_allowed": False,
}
write_json(compliance, R / "phase5k_v03_design_compliance.json")

output_names = [
    "phase5k_v03_canonical_results_registry.csv",
    "phase5k_v03_claims_registry.csv",
    "phase5k_v03_methods_analysis_audit.csv",
    "phase5k_v03_limitations_registry.csv",
    "phase5k_v03_research_question_evidence_bridge.csv",
    "phase5k_v03_figure_selection.csv",
    "phase5k_v03_thesis_interpretation_guide.json",
    "phase5k_v03_summary.json",
    "phase5k_v03_design_compliance.json",
]
hash_payload = {
    "algorithm": "sha256",
    "files": [
        {
            "path": f"reports/phase5k/{name}",
            "bytes": int((R / name).stat().st_size),
            "sha256": deterministic_sha256(R / name),
        }
        for name in output_names
    ],
    "self_hash_included": False,
}
write_json(hash_payload, R / "phase5k_v03_output_hashes.json")

complete = "\n".join(
    [
        "PASS — Phase 5K v0.3 reporting closeout / thesis-integration bridge complete.",
        f"Source freeze: phase5k-v0.2 @ {frozen_commit}",
        f"Canonical result rows: {len(registry)}",
        f"Claims rows: {len(claims)}",
        f"Limitations rows: {len(limitations)}",
        f"Supplementary RQ/evidence rows: {len(rq)}",
        f"Figures accounted for: {len(figsel)}",
        "New reception comparisons performed: 0",
        "Estimator/model fits performed: 0",
        "Formal null-hypothesis tests performed: 0",
        "Phase 5K v0.2 results modified: NO",
        "Phase 4A results modified: NO",
        "Causal Oscar-effect claim allowed: NO",
        "",
    ]
)
(R / "phase5k_v03_reports_complete.txt").write_text(complete, encoding="utf-8")
print(complete, end="")
