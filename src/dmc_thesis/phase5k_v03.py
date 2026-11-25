from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

PRIMARY_OUTCOMES = (
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_score_gap",
)

def ci_spans_zero(low: float, high: float) -> bool:
    return float(low) <= 0.0 <= float(high)

def deterministic_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")

def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

def figure_role_from_row(row: pd.Series) -> tuple[str, str]:
    blob = " ".join(str(x) for x in row.tolist()).casefold()
    if "matched" in blob and "category" not in blob:
        return (
            "main_text",
            "Primary visualization of the frozen same-year/category matched comparison.",
        )
    if "winner" in blob and ("prepost" in blob or "pre_post" in blob or "pre-post" in blob):
        return (
            "main_text",
            "Shows the descriptive within-winner PRE/POST pattern interpreted alongside the matched comparison.",
        )
    if "category" in blob:
        return (
            "appendix",
            "Category-specific heterogeneity is exploratory and should not be promoted to a principal result.",
        )
    return (
        "appendix",
        "Supplementary Phase 5K v0.2 figure retained for transparent reporting.",
    )

def build_claims(
    matched: pd.DataFrame,
    winner: pd.DataFrame,
    dependence: pd.DataFrame,
) -> pd.DataFrame:
    m = matched[
        matched["control_set_aggregation"].astype(str).eq("median_control_change")
    ].copy()

    rows: list[dict[str, Any]] = []
    labels = {
        "critic_score": "critic reception",
        "audience_score": "audience reception",
        "score_gap": "signed audience-minus-critic reception gap",
        "absolute_score_gap": "absolute critic-audience disagreement",
    }

    for outcome in PRIMARY_OUTCOMES:
        r = m[m["outcome"].astype(str).eq(outcome)].iloc[0]
        rows.append(
            {
                "claim_id": f"P_{outcome}",
                "claim_tier": "principal",
                "claim": (
                    f"First-time acting Oscar winners did not show a distinct overall post-award shift in "
                    f"{labels[outcome]} relative to eligible non-winning nominees from the same award year "
                    f"and acting category under the frozen matched design."
                ),
                "n": int(r["n"]),
                "point_estimate": float(r["mean"]),
                "ci_low": float(r["mean_bootstrap_ci_low"]),
                "ci_high": float(r["mean_bootstrap_ci_high"]),
                "ci_spans_zero": ci_spans_zero(
                    float(r["mean_bootstrap_ci_low"]),
                    float(r["mean_bootstrap_ci_high"]),
                ),
                "causal_language_allowed": False,
                "source_report": "reports/phase5k/phase5k_v02_matched_results_summary.csv",
            }
        )

    aud = winner[winner["outcome"].astype(str).eq("audience_score")].iloc[0]
    rows.append(
        {
            "claim_id": "S_winner_audience_decline",
            "claim_tier": "secondary_descriptive",
            "claim": (
                "Within support-eligible winners, the typical post-award audience score declined, "
                "but the corresponding winner-minus-control contrast was approximately null; therefore "
                "the decline should not be described as winner-specific."
            ),
            "n": int(aud["n"]),
            "point_estimate": float(aud["median"]),
            "ci_low": float(aud["median_bootstrap_ci_low"]),
            "ci_high": float(aud["median_bootstrap_ci_high"]),
            "ci_spans_zero": ci_spans_zero(
                float(aud["median_bootstrap_ci_low"]),
                float(aud["median_bootstrap_ci_high"]),
            ),
            "causal_language_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_winner_prepost_results.csv",
        }
    )

    dep_median = dependence[
        dependence["control_set_aggregation"].astype(str).eq("median_control_change")
    ]
    all_dep_span = all(
        ci_spans_zero(
            float(r.multiplier_mean_interval_low),
            float(r.multiplier_mean_interval_high),
        )
        for r in dep_median.itertuples(index=False)
    )
    rows.append(
        {
            "claim_id": "R_repeated_controls",
            "claim_tier": "robustness",
            "claim": (
                "Accounting for repeated control performers across matched events does not materially alter "
                "the overall Phase 5K v0.2 conclusion."
            ),
            "n": int(dep_median["matched_events"].iloc[0]),
            "point_estimate": "",
            "ci_low": "",
            "ci_high": "",
            "ci_spans_zero": bool(all_dep_span),
            "causal_language_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_person_linked_multiplier_bootstrap.csv",
        }
    )

    rows.append(
        {
            "claim_id": "X_category_results",
            "claim_tier": "exploratory_only",
            "claim": (
                "Category-specific differences may be described as exploratory heterogeneity only; "
                "they are not principal findings and were not supported by formal multiplicity-controlled testing."
            ),
            "n": "",
            "point_estimate": "",
            "ci_low": "",
            "ci_high": "",
            "ci_spans_zero": "",
            "causal_language_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_category_results.csv",
        }
    )

    rows.append(
        {
            "claim_id": "P_no_causal_effect",
            "claim_tier": "prohibited_claim_boundary",
            "claim": "Phase 5K does not identify a causal effect of winning an acting Oscar on later reception.",
            "n": "",
            "point_estimate": "",
            "ci_low": "",
            "ci_high": "",
            "ci_spans_zero": "",
            "causal_language_allowed": False,
            "source_report": "reports/phase5k/phase5k_v02_design_compliance.json",
        }
    )
    return pd.DataFrame(rows)
