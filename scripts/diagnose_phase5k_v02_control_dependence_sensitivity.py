from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
REPORT_DIR = ROOT / "reports" / "phase5k"

SUMMARY_PATH = REPORT_DIR / "phase5k_v02_person_prepost_summary.csv"
PRIMARY_RESULTS_PATH = REPORT_DIR / "phase5k_v02_matched_results_summary.csv"

OUT_RECURRENCE = REPORT_DIR / "phase5k_v02_control_recurrence_diagnostic.csv"
OUT_LOO = REPORT_DIR / "phase5k_v02_repeated_control_leave_one_person_out.csv"
OUT_MULTIPLIER = REPORT_DIR / "phase5k_v02_person_linked_multiplier_bootstrap.csv"
OUT_SUMMARY = REPORT_DIR / "phase5k_v02_control_dependence_sensitivity_summary.json"

OUTCOMES = (
    "critic_score",
    "audience_score",
    "score_gap",
    "absolute_score_gap",
)
REPS = 5000
BASE_SEED = 20260908


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def stable_seed(label: str) -> int:
    h = sha256(f"{BASE_SEED}|{label}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    return float(np.average(values[ok], weights=weights[ok]))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[ok]
    weights = weights[ok]
    if len(values) == 0:
        return np.nan
    order = np.argsort(values, kind="stable")
    values = values[order]
    weights = weights[order]
    cutoff = 0.5 * weights.sum()
    idx = int(np.searchsorted(np.cumsum(weights), cutoff, side="left"))
    return float(values[min(idx, len(values) - 1)])


def event_contrasts(summary: pd.DataFrame, drop_control_person: str | None = None) -> pd.DataFrame:
    d = summary[summary["primary_matched_analysis_eligible"]].copy()
    if drop_control_person is not None:
        d = d[
            ~(
                d["unit_type"].eq("control")
                & d["imdb_person_id"].astype(str).eq(str(drop_control_person))
            )
        ].copy()

    rows = []
    for event_id, g in d.groupby("event_id", sort=True):
        w = g[g["unit_type"].eq("winner")]
        c = g[g["unit_type"].eq("control")]
        if len(w) != 1 or len(c) < 1:
            continue
        wr = w.iloc[0]
        for outcome in OUTCOMES:
            col = f"delta_{outcome}_median"
            winner_change = float(wr[col])
            rows.append(
                {
                    "event_id": event_id,
                    "outcome": outcome,
                    "control_count": int(len(c)),
                    "winner_minus_control_median_change": winner_change - float(c[col].median()),
                    "winner_minus_control_mean_change": winner_change - float(c[col].mean()),
                }
            )
    return pd.DataFrame(rows)


def aggregate_contrasts(contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in OUTCOMES:
        g = contrasts[contrasts["outcome"].eq(outcome)]
        for col, agg in (
            ("winner_minus_control_median_change", "median_control_change"),
            ("winner_minus_control_mean_change", "mean_control_change"),
        ):
            a = g[col].to_numpy(float)
            rows.append(
                {
                    "outcome": outcome,
                    "control_set_aggregation": agg,
                    "n_events": int(len(a)),
                    "mean_contrast": float(np.mean(a)),
                    "median_contrast": float(np.median(a)),
                }
            )
    return pd.DataFrame(rows)


if not SUMMARY_PATH.is_file():
    raise FileNotFoundError(SUMMARY_PATH)
if not PRIMARY_RESULTS_PATH.is_file():
    raise FileNotFoundError(PRIMARY_RESULTS_PATH)

summary = pd.read_csv(SUMMARY_PATH, low_memory=False)
summary["primary_matched_analysis_eligible"] = as_bool(
    summary["primary_matched_analysis_eligible"]
)

matched = summary[summary["primary_matched_analysis_eligible"]].copy()
controls = matched[matched["unit_type"].eq("control")].copy()
winners = matched[matched["unit_type"].eq("winner")].copy()

if winners["event_id"].nunique() != 62:
    raise ValueError(
        f"Expected 62 matched winner events from frozen v0.2 build; "
        f"observed {winners['event_id'].nunique()}"
    )
if len(controls) != 112:
    raise ValueError(f"Expected 112 matched control rows; observed {len(controls)}")

# -------------------------------------------------------------------
# 1. Recurrence audit
# -------------------------------------------------------------------
grouped = controls.groupby("imdb_person_id", sort=True)
rec_rows = []
for pid, g in grouped:
    rec_rows.append(
        {
            "imdb_person_id": pid,
            "person_name": "; ".join(sorted(set(g["person_name"].astype(str)))),
            "matched_event_rows": int(len(g)),
            "unique_events": int(g["event_id"].nunique()),
            "award_years": ", ".join(
                str(x) for x in sorted(set(pd.to_numeric(g["academy_award_year"]).astype(int)))
            ),
            "repeated_control_person": bool(len(g) > 1),
        }
    )
recurrence = pd.DataFrame(rec_rows).sort_values(
    ["matched_event_rows", "imdb_person_id"], ascending=[False, True], kind="stable"
)
recurrence.to_csv(OUT_RECURRENCE, index=False)

repeated_ids = recurrence.loc[
    recurrence["repeated_control_person"], "imdb_person_id"
].astype(str).tolist()

# -------------------------------------------------------------------
# 2. Leave-one-repeated-control-person-out influence sensitivity
# -------------------------------------------------------------------
full_contrasts = event_contrasts(summary)
full_agg = aggregate_contrasts(full_contrasts).rename(
    columns={
        "n_events": "full_n_events",
        "mean_contrast": "full_mean_contrast",
        "median_contrast": "full_median_contrast",
    }
)

loo_rows = []
for pid in repeated_ids:
    rec = recurrence[recurrence["imdb_person_id"].astype(str).eq(pid)].iloc[0]
    dropped = event_contrasts(summary, drop_control_person=pid)
    agg = aggregate_contrasts(dropped)
    merged = agg.merge(
        full_agg,
        on=["outcome", "control_set_aggregation"],
        validate="one_to_one",
    )
    for r in merged.itertuples(index=False):
        loo_rows.append(
            {
                "dropped_imdb_person_id": pid,
                "dropped_person_name": rec["person_name"],
                "dropped_control_event_rows": int(rec["matched_event_rows"]),
                "outcome": r.outcome,
                "control_set_aggregation": r.control_set_aggregation,
                "full_n_events": int(r.full_n_events),
                "loo_n_events": int(r.n_events),
                "events_lost_because_no_control_remained": int(r.full_n_events - r.n_events),
                "full_mean_contrast": float(r.full_mean_contrast),
                "loo_mean_contrast": float(r.mean_contrast),
                "mean_shift": float(r.mean_contrast - r.full_mean_contrast),
                "full_median_contrast": float(r.full_median_contrast),
                "loo_median_contrast": float(r.median_contrast),
                "median_shift": float(r.median_contrast - r.full_median_contrast),
            }
        )

loo = pd.DataFrame(loo_rows)
loo.to_csv(OUT_LOO, index=False)

# -------------------------------------------------------------------
# 3. Two-level multiplier-bootstrap sensitivity
#
# Same positive random weight is assigned to a recurring control person
# everywhere that person appears. A separate positive weight is assigned
# to each winner event. This preserves the event matching structure while
# propagating dependence caused by control-person reuse.
# -------------------------------------------------------------------
event_ids = sorted(winners["event_id"].astype(str).unique())
control_person_ids = sorted(controls["imdb_person_id"].astype(str).unique())

event_to_idx = {e: i for i, e in enumerate(event_ids)}
person_to_idx = {p: i for i, p in enumerate(control_person_ids)}

matched_by_event = {
    e: matched[matched["event_id"].astype(str).eq(e)].copy()
    for e in event_ids
}

boot_rows = []

for outcome in OUTCOMES:
    col = f"delta_{outcome}_median"

    for control_agg in ("median_control_change", "mean_control_change"):
        rng = np.random.default_rng(stable_seed(f"{outcome}|{control_agg}"))
        boot_mean = np.empty(REPS, dtype=float)
        boot_median = np.empty(REPS, dtype=float)

        for b in range(REPS):
            # Bayesian/multiplier bootstrap weights are always positive, so
            # every frozen matched set remains represented.
            event_w = rng.exponential(scale=1.0, size=len(event_ids))
            person_w = rng.exponential(scale=1.0, size=len(control_person_ids))

            event_contrast_values = np.empty(len(event_ids), dtype=float)

            for j, event_id in enumerate(event_ids):
                g = matched_by_event[event_id]
                wr = g[g["unit_type"].eq("winner")]
                cr = g[g["unit_type"].eq("control")]
                if len(wr) != 1 or len(cr) < 1:
                    raise ValueError(f"Malformed matched set during sensitivity: {event_id}")

                winner_change = float(wr.iloc[0][col])
                cvals = cr[col].to_numpy(float)
                cweights = np.asarray(
                    [person_w[person_to_idx[str(pid)]] for pid in cr["imdb_person_id"]],
                    dtype=float,
                )

                if control_agg == "median_control_change":
                    cchange = weighted_median(cvals, cweights)
                else:
                    cchange = weighted_mean(cvals, cweights)

                event_contrast_values[j] = winner_change - cchange

            boot_mean[b] = weighted_mean(event_contrast_values, event_w)
            boot_median[b] = weighted_median(event_contrast_values, event_w)

        primary = full_agg[
            (full_agg["outcome"].eq(outcome))
            & (full_agg["control_set_aggregation"].eq(control_agg))
        ].iloc[0]

        mean_q = np.quantile(boot_mean, [0.025, 0.975])
        med_q = np.quantile(boot_median, [0.025, 0.975])

        boot_rows.append(
            {
                "analysis": "person_linked_event_multiplier_bootstrap_sensitivity",
                "outcome": outcome,
                "control_set_aggregation": control_agg,
                "matched_events": len(event_ids),
                "matched_control_rows": len(controls),
                "unique_control_people": len(control_person_ids),
                "repeated_control_people": len(repeated_ids),
                "bootstrap_reps": REPS,
                "primary_mean_contrast": float(primary["full_mean_contrast"]),
                "multiplier_mean_interval_low": float(mean_q[0]),
                "multiplier_mean_interval_high": float(mean_q[1]),
                "primary_median_contrast": float(primary["full_median_contrast"]),
                "multiplier_median_interval_low": float(med_q[0]),
                "multiplier_median_interval_high": float(med_q[1]),
            }
        )

multiplier = pd.DataFrame(boot_rows)
multiplier.to_csv(OUT_MULTIPLIER, index=False)

# -------------------------------------------------------------------
# 4. Compact diagnostic summary
# -------------------------------------------------------------------
loo_max = (
    loo.assign(abs_mean_shift=loo["mean_shift"].abs(), abs_median_shift=loo["median_shift"].abs())
    .groupby(["outcome", "control_set_aggregation"], as_index=False)
    .agg(
        max_abs_loo_mean_shift=("abs_mean_shift", "max"),
        max_abs_loo_median_shift=("abs_median_shift", "max"),
        min_loo_n_events=("loo_n_events", "min"),
        max_events_lost=("events_lost_because_no_control_remained", "max"),
    )
)

payload = {
    "version": "phase5k_v0.2_control_dependence_sensitivity_diagnostic",
    "matched_control_rows": int(len(controls)),
    "unique_matched_control_people": int(len(control_person_ids)),
    "repeated_control_people": int(len(repeated_ids)),
    "duplicate_control_event_rows_beyond_unique_people": int(
        len(controls) - len(control_person_ids)
    ),
    "matched_winner_events": int(len(event_ids)),
    "bootstrap_reps": REPS,
    "formal_null_hypothesis_tests_performed": 0,
    "estimator_model_fits_performed": 0,
    "causal_claim_allowed": False,
    "outputs": [
        OUT_RECURRENCE.relative_to(ROOT).as_posix(),
        OUT_LOO.relative_to(ROOT).as_posix(),
        OUT_MULTIPLIER.relative_to(ROOT).as_posix(),
    ],
}
OUT_SUMMARY.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

print("PASS — Phase 5K v0.2 repeated-control dependence sensitivity complete.")
print(f"Matched control rows: {len(controls)}")
print(f"Unique matched control people: {len(control_person_ids)}")
print(f"Repeated control people: {len(repeated_ids)}")
print(
    "Duplicate control-event rows beyond unique people:",
    len(controls) - len(control_person_ids),
)
print()
print("MAXIMUM LEAVE-ONE-REPEATED-CONTROL-PERSON SHIFTS")
print("=" * 78)
print(loo_max.to_string(index=False))
print()
print("PERSON-LINKED MULTIPLIER-BOOTSTRAP SENSITIVITY")
print("=" * 78)
print(
    multiplier[
        [
            "outcome",
            "control_set_aggregation",
            "primary_mean_contrast",
            "multiplier_mean_interval_low",
            "multiplier_mean_interval_high",
            "primary_median_contrast",
            "multiplier_median_interval_low",
            "multiplier_median_interval_high",
        ]
    ].to_string(index=False)
)
print()
print("NO PHASE 5K CONFIGURATION, PRIMARY RESULTS, OR FROZEN v0.1.3 FILE WAS MODIFIED.")
print("Outputs:")
print(" -", OUT_RECURRENCE)
print(" -", OUT_LOO)
print(" -", OUT_MULTIPLIER)
print(" -", OUT_SUMMARY)
