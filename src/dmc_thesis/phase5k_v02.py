from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

import numpy as np
import pandas as pd

PHASE5K_V02_VERSION = "oscar_acting_event_study_reception_analysis_v0.2"
OUTCOMES = ("critic_score", "audience_score", "score_gap", "absolute_score_gap")
EXPECTED_FILM_ROWS = 13180
EXPECTED_WINNER_UNITS = 76
EXPECTED_ELIGIBLE_CONTROL_ROWS = 174
EXPECTED_MATCHED_WINNER_EVENTS = 62
EXPECTED_MATCHED_CONTROL_ROWS = 112
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 20260907


def _require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5K v0.2 {label} missing columns: {sorted(missing)}")


def _as_bool(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return s.astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y"})


def build_analysis_unit_registry_v02(
    events: pd.DataFrame,
    controls: pd.DataFrame,
    crosswalk: pd.DataFrame,
) -> pd.DataFrame:
    """Create the outcome-analysis roster from frozen Phase 5K v0.1.3 flags only."""
    _require_columns(
        events,
        {
            "event_id", "academy_record_id", "academy_award_year", "award_category",
            "academy_nominee_name", "academy_film_title", "imdb_person_id", "film_id",
            "imdb_event_film_id", "pre_start_year", "pre_end_year", "washout_year",
            "post_start_year", "post_end_year", "pre_acting_film_count",
            "post_acting_film_count", "primary_support_eligible",
        },
        "first-win event registry",
    )
    _require_columns(
        controls,
        {
            "event_id", "academy_award_year", "award_category", "control_academy_record_id",
            "control_nominee_name", "control_nominated_film", "control_imdb_person_id",
            "control_film_id", "pre_acting_film_count", "post_acting_film_count",
            "prior_competitive_acting_win", "subsequent_win_through_focal_post_horizon",
            "support_eligible", "control_eligible",
        },
        "control registry",
    )
    _require_columns(
        crosswalk,
        {"academy_record_id", "imdb_event_film_id", "identity_resolution_status"},
        "identity crosswalk",
    )

    e = events.copy()
    c = controls.copy()
    e["primary_support_eligible"] = _as_bool(e["primary_support_eligible"])
    c["control_eligible"] = _as_bool(c["control_eligible"])
    c["support_eligible"] = _as_bool(c["support_eligible"])
    c["prior_competitive_acting_win"] = _as_bool(c["prior_competitive_acting_win"])
    c["subsequent_win_through_focal_post_horizon"] = _as_bool(c["subsequent_win_through_focal_post_horizon"])

    winners = e[e["primary_support_eligible"]].copy()
    eligible_controls = c[c["control_eligible"]].copy()

    eligible_winner_ids = set(winners["event_id"].astype(str))
    matched_control_event_ids = set(
        eligible_controls.loc[
            eligible_controls["event_id"].astype(str).isin(eligible_winner_ids), "event_id"
        ].astype(str)
    )

    rows: list[dict] = []
    for r in winners.itertuples(index=False):
        event_id = str(r.event_id)
        rows.append({
            "unit_id": f"{event_id}__winner",
            "event_id": event_id,
            "unit_type": "winner",
            "academy_record_id": str(r.academy_record_id),
            "academy_award_year": int(r.academy_award_year),
            "award_category": str(r.award_category),
            "person_name": str(r.academy_nominee_name),
            "imdb_person_id": str(r.imdb_person_id),
            "nominated_film_title": str(r.academy_film_title),
            "event_film_id": "" if pd.isna(r.film_id) else str(r.film_id),
            "imdb_event_film_id": "" if pd.isna(r.imdb_event_film_id) else str(r.imdb_event_film_id),
            "pre_start_year": int(r.pre_start_year),
            "pre_end_year": int(r.pre_end_year),
            "washout_year": int(r.washout_year),
            "post_start_year": int(r.post_start_year),
            "post_end_year": int(r.post_end_year),
            "frozen_pre_film_count": int(r.pre_acting_film_count),
            "frozen_post_film_count": int(r.post_acting_film_count),
            "primary_winner_analysis_eligible": True,
            "primary_matched_analysis_eligible": event_id in matched_control_event_ids,
            "control_prior_winner": False,
            "control_subsequent_winner_through_post": False,
        })

    cw = crosswalk[["academy_record_id", "imdb_event_film_id", "identity_resolution_status"]].copy()
    cw["academy_record_id"] = cw["academy_record_id"].astype(str)
    cw = cw.drop_duplicates("academy_record_id")
    c2 = eligible_controls.merge(
        cw,
        left_on="control_academy_record_id",
        right_on="academy_record_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_cw"),
    )
    if c2["imdb_event_film_id"].isna().any():
        raise ValueError("Phase 5K v0.2 eligible control missing frozen crosswalk event-film identity")

    event_windows = e.set_index(e["event_id"].astype(str))
    for r in c2.itertuples(index=False):
        event_id = str(r.event_id)
        ev = event_windows.loc[event_id]
        rid = str(r.control_academy_record_id)
        rows.append({
            "unit_id": f"{event_id}__control__{rid}",
            "event_id": event_id,
            "unit_type": "control",
            "academy_record_id": rid,
            "academy_award_year": int(r.academy_award_year),
            "award_category": str(r.award_category),
            "person_name": str(r.control_nominee_name),
            "imdb_person_id": str(r.control_imdb_person_id),
            "nominated_film_title": str(r.control_nominated_film),
            "event_film_id": "" if pd.isna(r.control_film_id) else str(r.control_film_id),
            "imdb_event_film_id": str(r.imdb_event_film_id),
            "pre_start_year": int(ev["pre_start_year"]),
            "pre_end_year": int(ev["pre_end_year"]),
            "washout_year": int(ev["washout_year"]),
            "post_start_year": int(ev["post_start_year"]),
            "post_end_year": int(ev["post_end_year"]),
            "frozen_pre_film_count": int(r.pre_acting_film_count),
            "frozen_post_film_count": int(r.post_acting_film_count),
            "primary_winner_analysis_eligible": False,
            "primary_matched_analysis_eligible": event_id in eligible_winner_ids,
            "control_prior_winner": bool(r.prior_competitive_acting_win),
            "control_subsequent_winner_through_post": bool(r.subsequent_win_through_focal_post_horizon),
        })

    out = pd.DataFrame(rows)
    if out["unit_id"].duplicated().any():
        raise ValueError("Phase 5K v0.2 analysis unit IDs are not unique")
    if (out.loc[out["unit_type"].eq("control"), ["control_prior_winner", "control_subsequent_winner_through_post"]].any(axis=1)).any():
        raise ValueError("Phase 5K v0.2 contaminated control leaked into eligible analysis units")
    return out.sort_values(
        ["academy_award_year", "award_category", "event_id", "unit_type", "person_name"],
        kind="stable",
    ).reset_index(drop=True)


def _validate_film_universe(
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    expected_film_rows: int = EXPECTED_FILM_ROWS,
) -> pd.DataFrame:
    _require_columns(metadata, {"film_id", "release_year", "title"}, "metadata")
    _require_columns(outcomes, {"film_id", "critic_score", "audience_score", "score_gap"}, "outcomes")
    for label, df in (("metadata", metadata), ("outcomes", outcomes)):
        if len(df) != expected_film_rows:
            raise ValueError(f"Phase 5K v0.2 {label} requires exactly {expected_film_rows:,} frozen film rows")
        if df["film_id"].isna().any() or df["film_id"].astype(str).duplicated().any():
            raise ValueError(f"Phase 5K v0.2 {label} requires unique non-null film_id")
    m = metadata[["film_id", "title", "release_year"]].copy()
    o = outcomes[["film_id", "critic_score", "audience_score", "score_gap"]].copy()
    m["film_id"] = m["film_id"].astype(str)
    o["film_id"] = o["film_id"].astype(str)
    if set(m["film_id"]) != set(o["film_id"]):
        raise ValueError("Phase 5K v0.2 metadata/outcomes film universes differ")
    f = m.merge(o, on="film_id", validate="one_to_one")
    for col in ("release_year", "critic_score", "audience_score", "score_gap"):
        f[col] = pd.to_numeric(f[col], errors="coerce")
    if f[["release_year", "critic_score", "audience_score", "score_gap"]].isna().any().any():
        raise ValueError("Phase 5K v0.2 requires complete release years and reception outcomes")
    if not np.allclose(f["audience_score"] - f["critic_score"], f["score_gap"], atol=1e-9):
        raise ValueError("Phase 5K v0.2 score_gap is inconsistent with audience minus critic")
    f["absolute_score_gap"] = f["score_gap"].abs()
    return f


def build_person_film_panel_v02(
    units: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    expected_film_rows: int = EXPECTED_FILM_ROWS,
) -> pd.DataFrame:
    _require_columns(person_links, {"film_id", "person_id", "credit_role", "credit_category"}, "person links")
    films = _validate_film_universe(metadata, outcomes, expected_film_rows=expected_film_rows)

    links = person_links.copy()
    links = links[
        links["credit_role"].astype(str).eq("principal_cast")
        & links["credit_category"].astype(str).str.casefold().isin({"actor", "actress"})
    ][["person_id", "film_id"]].drop_duplicates()
    links["person_id"] = links["person_id"].astype(str)
    links["film_id"] = links["film_id"].astype(str)
    pf = links.merge(films, on="film_id", how="inner", validate="many_to_one")

    rows = []
    for u in units.itertuples(index=False):
        g = pf[pf["person_id"].eq(str(u.imdb_person_id))].copy()
        if str(u.event_film_id):
            g = g[~g["film_id"].eq(str(u.event_film_id))]
        pre = g[g["release_year"].between(int(u.pre_start_year), int(u.pre_end_year))].copy()
        post = g[g["release_year"].between(int(u.post_start_year), int(u.post_end_year))].copy()
        if pre["film_id"].nunique() != int(u.frozen_pre_film_count):
            raise ValueError(f"Phase 5K v0.2 PRE support drift for {u.unit_id}")
        if post["film_id"].nunique() != int(u.frozen_post_film_count):
            raise ValueError(f"Phase 5K v0.2 POST support drift for {u.unit_id}")
        for period, part in (("pre", pre), ("post", post)):
            for r in part.itertuples(index=False):
                rows.append({
                    "unit_id": u.unit_id,
                    "event_id": u.event_id,
                    "unit_type": u.unit_type,
                    "academy_award_year": int(u.academy_award_year),
                    "award_category": u.award_category,
                    "person_name": u.person_name,
                    "imdb_person_id": u.imdb_person_id,
                    "period": period,
                    "film_id": r.film_id,
                    "title": r.title,
                    "release_year": int(r.release_year),
                    "relative_year": int(r.release_year) - int(u.academy_award_year),
                    "critic_score": float(r.critic_score),
                    "audience_score": float(r.audience_score),
                    "score_gap": float(r.score_gap),
                    "absolute_score_gap": float(r.absolute_score_gap),
                    "primary_matched_analysis_eligible": bool(u.primary_matched_analysis_eligible),
                })
    panel = pd.DataFrame(rows)
    if panel.duplicated(["unit_id", "film_id"]).any():
        raise ValueError("Phase 5K v0.2 duplicate unit-film rows")
    if panel["relative_year"].eq(1).any():
        raise ValueError("Phase 5K v0.2 washout-year film leaked into analysis panel")
    return panel.sort_values(["event_id", "unit_type", "person_name", "release_year", "film_id"], kind="stable").reset_index(drop=True)


def summarize_person_prepost_v02(units: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = panel.groupby(["unit_id", "period"], sort=False)
    for u in units.itertuples(index=False):
        row = {
            "unit_id": u.unit_id,
            "event_id": u.event_id,
            "unit_type": u.unit_type,
            "academy_award_year": int(u.academy_award_year),
            "award_category": u.award_category,
            "person_name": u.person_name,
            "imdb_person_id": u.imdb_person_id,
            "primary_matched_analysis_eligible": bool(u.primary_matched_analysis_eligible),
        }
        for period in ("pre", "post"):
            try:
                g = grouped.get_group((u.unit_id, period))
            except KeyError as exc:
                raise ValueError(f"Phase 5K v0.2 missing {period} panel for {u.unit_id}") from exc
            row[f"{period}_film_count"] = int(g["film_id"].nunique())
            for outcome in OUTCOMES:
                row[f"{period}_{outcome}_median"] = float(g[outcome].median())
                row[f"{period}_{outcome}_mean"] = float(g[outcome].mean())
        for outcome in OUTCOMES:
            row[f"delta_{outcome}_median"] = row[f"post_{outcome}_median"] - row[f"pre_{outcome}_median"]
            row[f"delta_{outcome}_mean"] = row[f"post_{outcome}_mean"] - row[f"pre_{outcome}_mean"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["event_id", "unit_type", "person_name"], kind="stable").reset_index(drop=True)


def _stable_seed(label: str, base_seed: int = BOOTSTRAP_SEED) -> int:
    digest = sha256(f"{base_seed}|{label}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def bootstrap_interval_v02(values: Iterable[float], *, statistic: str, label: str, reps: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan, np.nan
    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be mean or median")
    rng = np.random.default_rng(_stable_seed(label))
    samples = rng.choice(a, size=(int(reps), len(a)), replace=True)
    stats = np.mean(samples, axis=1) if statistic == "mean" else np.median(samples, axis=1)
    q = np.quantile(stats, [0.025, 0.975])
    return float(q[0]), float(q[1])


def summarize_change_distribution_v02(values: Iterable[float], *, label: str, reps: int = BOOTSTRAP_REPS) -> dict:
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    mean_lo, mean_hi = bootstrap_interval_v02(a, statistic="mean", label=label + "|mean", reps=reps)
    med_lo, med_hi = bootstrap_interval_v02(a, statistic="median", label=label + "|median", reps=reps)
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "mean_bootstrap_ci_low": mean_lo,
        "mean_bootstrap_ci_high": mean_hi,
        "median": float(np.median(a)),
        "median_bootstrap_ci_low": med_lo,
        "median_bootstrap_ci_high": med_hi,
        "q1": float(np.quantile(a, 0.25)),
        "q3": float(np.quantile(a, 0.75)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def winner_prepost_results_v02(summary: pd.DataFrame, *, reps: int = BOOTSTRAP_REPS) -> pd.DataFrame:
    winners = summary[summary["unit_type"].eq("winner")].copy()
    rows = []
    for outcome in OUTCOMES:
        col = f"delta_{outcome}_median"
        stats = summarize_change_distribution_v02(winners[col], label=f"winner|{outcome}", reps=reps)
        rows.append({"analysis": "winner_within_person_prepost", "outcome": outcome, **stats})
    return pd.DataFrame(rows)


def matched_event_contrasts_v02(summary: pd.DataFrame) -> pd.DataFrame:
    d = summary[summary["primary_matched_analysis_eligible"]].copy()
    rows = []
    for event_id, g in d.groupby("event_id", sort=True):
        w = g[g["unit_type"].eq("winner")]
        c = g[g["unit_type"].eq("control")]
        if len(w) != 1 or len(c) < 1:
            raise ValueError(f"Phase 5K v0.2 malformed matched set {event_id}")
        wr = w.iloc[0]
        for outcome in OUTCOMES:
            col = f"delta_{outcome}_median"
            control_median = float(c[col].median())
            control_mean = float(c[col].mean())
            winner_change = float(wr[col])
            rows.append({
                "event_id": event_id,
                "academy_award_year": int(wr["academy_award_year"]),
                "award_category": wr["award_category"],
                "winner_name": wr["person_name"],
                "control_count": int(len(c)),
                "outcome": outcome,
                "winner_prepost_change": winner_change,
                "control_set_median_prepost_change": control_median,
                "control_set_mean_prepost_change": control_mean,
                "winner_minus_control_median_change": winner_change - control_median,
                "winner_minus_control_mean_change": winner_change - control_mean,
            })
    return pd.DataFrame(rows).sort_values(["academy_award_year", "award_category", "outcome"], kind="stable").reset_index(drop=True)


def matched_results_summary_v02(contrasts: pd.DataFrame, *, reps: int = BOOTSTRAP_REPS) -> pd.DataFrame:
    rows = []
    for outcome in OUTCOMES:
        g = contrasts[contrasts["outcome"].eq(outcome)]
        for estimator_col, control_aggregation in (
            ("winner_minus_control_median_change", "median_control_change"),
            ("winner_minus_control_mean_change", "mean_control_change"),
        ):
            stats = summarize_change_distribution_v02(
                g[estimator_col], label=f"matched|{outcome}|{control_aggregation}", reps=reps
            )
            rows.append({
                "analysis": "matched_same_year_category_change_contrast",
                "outcome": outcome,
                "control_set_aggregation": control_aggregation,
                **stats,
            })
    return pd.DataFrame(rows)


def category_results_v02(summary: pd.DataFrame, contrasts: pd.DataFrame, *, reps: int = BOOTSTRAP_REPS) -> pd.DataFrame:
    rows = []
    winners = summary[summary["unit_type"].eq("winner")]
    for category, g in winners.groupby("award_category", sort=True):
        for outcome in OUTCOMES:
            stats = summarize_change_distribution_v02(
                g[f"delta_{outcome}_median"], label=f"category_winner|{category}|{outcome}", reps=reps
            )
            rows.append({
                "analysis": "winner_within_person_prepost_by_category",
                "award_category": category,
                "outcome": outcome,
                "control_set_aggregation": "not_applicable",
                **stats,
            })
    for (category, outcome), g in contrasts.groupby(["award_category", "outcome"], sort=True):
        stats = summarize_change_distribution_v02(
            g["winner_minus_control_median_change"],
            label=f"category_matched|{category}|{outcome}", reps=reps,
        )
        rows.append({
            "analysis": "matched_change_contrast_by_category",
            "award_category": category,
            "outcome": outcome,
            "control_set_aggregation": "median_control_change",
            **stats,
        })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Phase5KV02Audit:
    winner_units: int
    eligible_control_rows: int
    matched_winner_events: int
    matched_control_rows: int
    unmatched_winner_events: int
    unused_eligible_control_rows: int
    person_film_rows: int


def audit_v02(units: pd.DataFrame, panel: pd.DataFrame) -> Phase5KV02Audit:
    winners = units[units["unit_type"].eq("winner")]
    controls = units[units["unit_type"].eq("control")]
    matched_w = winners[winners["primary_matched_analysis_eligible"]]
    matched_c = controls[controls["primary_matched_analysis_eligible"]]
    return Phase5KV02Audit(
        winner_units=int(len(winners)),
        eligible_control_rows=int(len(controls)),
        matched_winner_events=int(matched_w["event_id"].nunique()),
        matched_control_rows=int(len(matched_c)),
        unmatched_winner_events=int((~winners["primary_matched_analysis_eligible"]).sum()),
        unused_eligible_control_rows=int((~controls["primary_matched_analysis_eligible"]).sum()),
        person_film_rows=int(len(panel)),
    )
