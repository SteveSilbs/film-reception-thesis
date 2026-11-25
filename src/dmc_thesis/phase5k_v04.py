from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

VERSION = "phase5k_pre_event_covariate_balance_v0.4"
EXPECTED_MATCHED_WINNER_EVENTS = 62
EXPECTED_MATCHED_CONTROL_ROWS = 112
BALANCE_COVARIATES = (
    "pre_window_acting_film_count",
    "canonical_prior_acting_film_count",
    "canonical_prior_active_year_count",
    "canonical_career_tenure_years",
    "prior_oscar_acting_nominations_1974plus",
)


def _require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5K v0.4 {label} missing columns: {sorted(missing)}")


def _as_bool(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    return s.astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y"})


def _weighted_mean(x: pd.Series, w: pd.Series) -> float:
    a = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    ww = pd.to_numeric(w, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(ww) & (ww >= 0)
    if not ok.any() or ww[ok].sum() <= 0:
        return float("nan")
    return float(np.sum(a[ok] * ww[ok]) / np.sum(ww[ok]))


def _weighted_var_population(x: pd.Series, w: pd.Series) -> float:
    a = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    ww = pd.to_numeric(w, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(a) & np.isfinite(ww) & (ww >= 0)
    if not ok.any() or ww[ok].sum() <= 0:
        return float("nan")
    mu = float(np.sum(a[ok] * ww[ok]) / np.sum(ww[ok]))
    return float(np.sum(ww[ok] * (a[ok] - mu) ** 2) / np.sum(ww[ok]))


def standardized_mean_difference(
    winner_values: pd.Series,
    winner_weights: pd.Series,
    control_values: pd.Series,
    control_weights: pd.Series,
) -> tuple[float, float, float]:
    mw = _weighted_mean(winner_values, winner_weights)
    mc = _weighted_mean(control_values, control_weights)
    vw = _weighted_var_population(winner_values, winner_weights)
    vc = _weighted_var_population(control_values, control_weights)
    denom = float(np.sqrt((vw + vc) / 2.0))
    if not np.isfinite(denom):
        smd = float("nan")
    elif denom == 0:
        smd = 0.0 if np.isclose(mw, mc) else float("nan")
    else:
        smd = float((mw - mc) / denom)
    return mw, mc, smd


def build_balance_covariates(
    units: pd.DataFrame,
    person_links: pd.DataFrame,
    metadata: pd.DataFrame,
    academy_registry: pd.DataFrame,
    identity_crosswalk: pd.DataFrame,
) -> pd.DataFrame:
    """Construct outcome-blind pre-event covariates for the frozen matched roster."""
    _require_columns(
        units,
        {
            "unit_id", "event_id", "unit_type", "academy_record_id",
            "academy_award_year", "award_category", "person_name",
            "imdb_person_id", "event_film_id", "pre_start_year", "pre_end_year",
            "frozen_pre_film_count", "primary_matched_analysis_eligible",
        },
        "analysis units",
    )
    _require_columns(person_links, {"film_id", "person_id", "credit_role", "credit_category"}, "Phase 1A person links")
    _require_columns(metadata, {"film_id", "release_year"}, "Phase 1A metadata")
    _require_columns(academy_registry, {"academy_record_id", "academy_award_year", "award_category"}, "Academy acting registry")
    _require_columns(identity_crosswalk, {"academy_record_id", "imdb_person_id", "identity_resolution_status"}, "Academy identity crosswalk")

    d = units.copy()
    d["primary_matched_analysis_eligible"] = _as_bool(d["primary_matched_analysis_eligible"])
    d = d[d["primary_matched_analysis_eligible"]].copy()
    winners = d[d["unit_type"].astype(str).eq("winner")]
    controls = d[d["unit_type"].astype(str).eq("control")]
    if len(winners) != EXPECTED_MATCHED_WINNER_EVENTS or winners["event_id"].nunique() != EXPECTED_MATCHED_WINNER_EVENTS:
        raise ValueError("Phase 5K v0.4 requires exactly 62 matched winner rows/events")
    if len(controls) != EXPECTED_MATCHED_CONTROL_ROWS:
        raise ValueError("Phase 5K v0.4 requires exactly 112 matched control-event rows")

    set_sizes = controls.groupby("event_id", sort=False).size().rename("control_count").to_dict()

    links = person_links.copy()
    links = links[
        links["credit_role"].astype(str).eq("principal_cast")
        & links["credit_category"].astype(str).str.casefold().isin({"actor", "actress"})
    ][["person_id", "film_id"]].drop_duplicates()
    links["person_id"] = links["person_id"].astype(str)
    links["film_id"] = links["film_id"].astype(str)

    meta = metadata[["film_id", "release_year"]].copy()
    meta["film_id"] = meta["film_id"].astype(str)
    meta["release_year"] = pd.to_numeric(meta["release_year"], errors="coerce")
    if meta["film_id"].duplicated().any() or meta["release_year"].isna().any():
        raise ValueError("Phase 5K v0.4 metadata requires unique film IDs and complete release years")
    meta["release_year"] = meta["release_year"].astype(int)
    pf = links.merge(meta, on="film_id", how="inner", validate="many_to_one")

    ar = academy_registry[["academy_record_id", "academy_award_year", "award_category"]].copy()
    ar["academy_record_id"] = ar["academy_record_id"].astype(str)
    ar["academy_award_year"] = pd.to_numeric(ar["academy_award_year"], errors="coerce")
    if ar["academy_record_id"].duplicated().any() or ar["academy_award_year"].isna().any():
        raise ValueError("Phase 5K v0.4 Academy registry requires unique record IDs and award years")
    ar["academy_award_year"] = ar["academy_award_year"].astype(int)

    cw = identity_crosswalk[["academy_record_id", "imdb_person_id", "identity_resolution_status"]].copy()
    cw["academy_record_id"] = cw["academy_record_id"].astype(str)
    cw["imdb_person_id"] = cw["imdb_person_id"].fillna("").astype(str)
    cw["identity_resolution_status"] = cw["identity_resolution_status"].fillna("").astype(str)
    if cw["academy_record_id"].duplicated().any():
        raise ValueError("Phase 5K v0.4 identity crosswalk must be unique by Academy record")

    nominations = ar.merge(cw, on="academy_record_id", how="left", validate="one_to_one")
    nominations = nominations[
        nominations["imdb_person_id"].ne("")
        & ~nominations["identity_resolution_status"].str.casefold().isin({"unresolved", ""})
    ].copy()

    rows: list[dict] = []
    for u in d.itertuples(index=False):
        person_id = str(u.imdb_person_id)
        award_year = int(u.academy_award_year)
        event_film = "" if pd.isna(u.event_film_id) else str(u.event_film_id)
        g = pf[pf["person_id"].eq(person_id) & pf["release_year"].le(award_year)].copy()
        if event_film:
            g = g[~g["film_id"].eq(event_film)].copy()

        pre = g[g["release_year"].between(int(u.pre_start_year), int(u.pre_end_year))]
        pre_count = int(pre["film_id"].nunique())
        if pre_count != int(u.frozen_pre_film_count):
            raise ValueError(f"Phase 5K v0.4 frozen PRE support drift for {u.unit_id}")
        prior_film_count = int(g["film_id"].nunique())
        active_year_count = int(g["release_year"].nunique())
        if prior_film_count < 1:
            raise ValueError(f"Phase 5K v0.4 no pre-event canonical acting films for {u.unit_id}")
        first_year = int(g["release_year"].min())
        tenure = int(award_year - first_year)

        prior_noms = int(
            nominations[
                nominations["imdb_person_id"].eq(person_id)
                & nominations["academy_award_year"].lt(award_year)
            ]["academy_record_id"].nunique()
        )

        control_count = int(set_sizes[str(u.event_id)])
        unit_type = str(u.unit_type)
        weight = 1.0 if unit_type == "winner" else 1.0 / float(control_count)
        rows.append({
            "unit_id": str(u.unit_id),
            "event_id": str(u.event_id),
            "unit_type": unit_type,
            "academy_record_id": str(u.academy_record_id),
            "academy_award_year": award_year,
            "award_category": str(u.award_category),
            "person_name": str(u.person_name),
            "imdb_person_id": person_id,
            "control_count_in_event": control_count,
            "balance_weight": weight,
            "pre_window_acting_film_count": pre_count,
            "canonical_prior_acting_film_count": prior_film_count,
            "canonical_prior_active_year_count": active_year_count,
            "canonical_career_tenure_years": tenure,
            "prior_oscar_acting_nominations_1974plus": prior_noms,
        })

    out = pd.DataFrame(rows).sort_values(
        ["academy_award_year", "award_category", "event_id", "unit_type", "person_name"],
        kind="stable",
    ).reset_index(drop=True)
    if not np.isclose(out.loc[out["unit_type"].eq("winner"), "balance_weight"].sum(), 62.0):
        raise ValueError("Phase 5K v0.4 winner weight total is not 62")
    if not np.isclose(out.loc[out["unit_type"].eq("control"), "balance_weight"].sum(), 62.0):
        raise ValueError("Phase 5K v0.4 control weight total is not 62")
    control_event_sums = out[out["unit_type"].eq("control")].groupby("event_id")["balance_weight"].sum().to_numpy(dtype=float)
    if not np.allclose(control_event_sums, 1.0):
        raise ValueError("Phase 5K v0.4 control weights do not sum to 1 within every event")
    return out


def summarize_balance(covariates: pd.DataFrame) -> pd.DataFrame:
    _require_columns(covariates, {"unit_type", "balance_weight", *BALANCE_COVARIATES}, "balance covariates")
    w = covariates[covariates["unit_type"].eq("winner")].copy()
    c = covariates[covariates["unit_type"].eq("control")].copy()
    labels = {
        "pre_window_acting_film_count": "PRE-window acting-film count",
        "canonical_prior_acting_film_count": "Canonical prior acting-film count",
        "canonical_prior_active_year_count": "Canonical prior active-year count",
        "canonical_career_tenure_years": "Canonical career tenure (years)",
        "prior_oscar_acting_nominations_1974plus": "Prior acting-Oscar nominations (1974+ horizon)",
    }
    rows = []
    for cov in BALANCE_COVARIATES:
        mw, mc, smd = standardized_mean_difference(w[cov], w["balance_weight"], c[cov], c["balance_weight"])
        abs_smd = abs(smd) if np.isfinite(smd) else float("nan")
        band = "undefined" if not np.isfinite(abs_smd) else ("below_0.10" if abs_smd < 0.10 else ("0.10_to_below_0.20" if abs_smd < 0.20 else "0.20_or_higher"))
        rows.append({
            "covariate": cov,
            "display_label": labels[cov],
            "winner_event_weighted_mean": mw,
            "control_event_weighted_mean": mc,
            "standardized_mean_difference": smd,
            "absolute_standardized_mean_difference": abs_smd,
            "abs_smd_ge_0_10_flag": bool(np.isfinite(abs_smd) and abs_smd >= 0.10),
            "diagnostic_band": band,
            "winner_rows": int(len(w)),
            "control_event_rows": int(len(c)),
            "winner_weight_total": float(w["balance_weight"].sum()),
            "control_weight_total": float(c["balance_weight"].sum()),
        })
    return pd.DataFrame(rows).sort_values(["absolute_standardized_mean_difference", "covariate"], ascending=[False, True], kind="stable").reset_index(drop=True)


def event_level_balance_differences(covariates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for event_id, g in covariates.groupby("event_id", sort=True):
        w = g[g["unit_type"].eq("winner")]
        c = g[g["unit_type"].eq("control")]
        if len(w) != 1 or len(c) < 1:
            raise ValueError(f"Phase 5K v0.4 malformed matched set: {event_id}")
        wr = w.iloc[0]
        for cov in BALANCE_COVARIATES:
            cm = _weighted_mean(c[cov], c["balance_weight"])
            rows.append({
                "event_id": event_id,
                "academy_award_year": int(wr["academy_award_year"]),
                "award_category": wr["award_category"],
                "winner_name": wr["person_name"],
                "control_count": int(len(c)),
                "covariate": cov,
                "winner_value": float(wr[cov]),
                "control_set_mean": float(cm),
                "winner_minus_control_set_mean": float(wr[cov]) - float(cm),
            })
    return pd.DataFrame(rows).sort_values(["academy_award_year", "award_category", "covariate"], kind="stable").reset_index(drop=True)
