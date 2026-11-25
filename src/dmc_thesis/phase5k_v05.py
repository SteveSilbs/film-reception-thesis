from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, linprog, minimize

VERSION = "phase5k_outcome_blind_bounded_calibration_weight_freeze_v0.5"

BALANCE_COVARIATES = (
    "pre_window_acting_film_count",
    "canonical_prior_acting_film_count",
    "canonical_prior_active_year_count",
    "canonical_career_tenure_years",
    "prior_oscar_acting_nominations_1974plus",
)

EXPECTED_EVENTS = 62
EXPECTED_CONTROLS = 112

BALANCE_TOLERANCE = 0.10
MIN_ESS_RATIO = 0.60
MAX_MULTI_CONTROL_WEIGHT = 0.80
MIN_BASE_WEIGHT_MULTIPLIER = 0.20
OPT_TOL = 1e-11
MAX_ITER = 3000


def _require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5K v0.5 {label} missing columns: {sorted(missing)}")


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(x * w) / np.sum(w))


def _weighted_var_population(x: np.ndarray, w: np.ndarray) -> float:
    mu = _weighted_mean(x, w)
    return float(np.sum(w * (x - mu) ** 2) / np.sum(w))


def _smd(
    winner_values: np.ndarray,
    winner_weights: np.ndarray,
    control_values: np.ndarray,
    control_weights: np.ndarray,
) -> float:
    mw = _weighted_mean(winner_values, winner_weights)
    mc = _weighted_mean(control_values, control_weights)
    vw = _weighted_var_population(winner_values, winner_weights)
    vc = _weighted_var_population(control_values, control_weights)
    denom = float(np.sqrt((vw + vc) / 2.0))
    if not np.isfinite(denom) or denom <= 0:
        return 0.0 if np.isclose(mw, mc) else float("nan")
    return float((mw - mc) / denom)


def effective_sample_size(weights: Iterable[float]) -> float:
    w = np.asarray(list(weights), dtype=float)
    if len(w) == 0 or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Phase 5K v0.5 ESS requires finite nonnegative weights")
    denom = float(np.sum(w ** 2))
    if denom <= 0:
        raise ValueError("Phase 5K v0.5 ESS denominator must be positive")
    return float(np.sum(w) ** 2 / denom)


@dataclass(frozen=True)
class BoundedCalibrationResult:
    weights: np.ndarray
    feasible: bool
    optimizer_success: bool
    optimizer_status: int
    optimizer_message: str
    iterations: int
    entropy_objective: float
    maximum_frozen_scale_standardized_moment_residual: float
    maximum_event_sum_error: float
    maximum_bound_violation: float


def _prepare(
    covariates: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[float, float]],
]:
    _require_columns(
        covariates,
        {
            "unit_id", "event_id", "unit_type", "balance_weight",
            "control_count_in_event", *BALANCE_COVARIATES,
        },
        "v0.4 balance covariates",
    )

    d = covariates.copy()
    winners = d[d["unit_type"].astype(str).eq("winner")].copy()
    controls = d[d["unit_type"].astype(str).eq("control")].copy()

    if len(winners) != EXPECTED_EVENTS or winners["event_id"].nunique() != EXPECTED_EVENTS:
        raise ValueError("Phase 5K v0.5 requires exactly 62 winner events")
    if len(controls) != EXPECTED_CONTROLS or controls["event_id"].nunique() != EXPECTED_EVENTS:
        raise ValueError("Phase 5K v0.5 requires exactly 112 control-event rows")

    winners = winners.sort_values(["event_id", "unit_id"], kind="stable").reset_index(drop=True)
    controls = controls.sort_values(["event_id", "unit_id"], kind="stable").reset_index(drop=True)

    base = pd.to_numeric(controls["balance_weight"], errors="raise").to_numpy(dtype=float)
    if not np.isclose(base.sum(), EXPECTED_EVENTS):
        raise ValueError("Phase 5K v0.5 base control weights do not sum to 62")
    if not np.allclose(
        controls.assign(_w=base).groupby("event_id")["_w"].sum().to_numpy(dtype=float),
        1.0,
    ):
        raise ValueError("Phase 5K v0.5 base control weights do not sum to 1 within events")

    xw = winners.loc[:, BALANCE_COVARIATES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    xc = controls.loc[:, BALANCE_COVARIATES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(xw).all() or not np.isfinite(xc).all():
        raise ValueError("Phase 5K v0.5 requires finite balance covariates")

    winner_mean = xw.mean(axis=0)

    scales = np.zeros(len(BALANCE_COVARIATES), dtype=float)
    winner_weights = np.ones(len(winners), dtype=float)
    for j in range(len(BALANCE_COVARIATES)):
        vw = _weighted_var_population(xw[:, j], winner_weights)
        vc = _weighted_var_population(xc[:, j], base)
        scales[j] = float(np.sqrt((vw + vc) / 2.0))
        if not np.isfinite(scales[j]) or scales[j] <= 0:
            raise ValueError(
                f"Phase 5K v0.5 invalid frozen pooled SD for {BALANCE_COVARIATES[j]}"
            )

    event_ids = list(dict.fromkeys(controls["event_id"].astype(str).tolist()))
    aeq = np.zeros((len(event_ids), len(controls)), dtype=float)
    event_to_row = {e: i for i, e in enumerate(event_ids)}
    for i, e in enumerate(controls["event_id"].astype(str)):
        aeq[event_to_row[e], i] = 1.0

    bounds: list[tuple[float, float]] = []
    for r in controls.itertuples(index=False):
        m = int(r.control_count_in_event)
        b = float(r.balance_weight)
        if m == 1:
            bounds.append((1.0, 1.0))
        else:
            bounds.append((MIN_BASE_WEIGHT_MULTIPLIER * b, MAX_MULTI_CONTROL_WEIGHT))

    return winners, controls, xw, xc, base, winner_mean, scales, aeq, bounds


def _balance_linear_system(
    xc: np.ndarray,
    winner_mean: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = xc.T / float(EXPECTED_EVENTS)
    lower = winner_mean - BALANCE_TOLERANCE * scales
    upper = winner_mean + BALANCE_TOLERANCE * scales
    return a, lower, upper


def _constraint_diagnostics(
    weights: np.ndarray,
    aeq: np.ndarray,
    balance_a: np.ndarray,
    winner_mean: np.ndarray,
    scales: np.ndarray,
    bounds: list[tuple[float, float]],
) -> tuple[float, float, float]:
    event_error = float(np.max(np.abs(aeq @ weights - 1.0)))
    control_mean = balance_a @ weights
    standardized = np.abs(control_mean - winner_mean) / scales
    max_std_resid = float(np.max(standardized))

    bv = 0.0
    for wi, (lo, hi) in zip(weights, bounds):
        bv = max(bv, lo - wi, wi - hi, 0.0)
    return max_std_resid, event_error, float(bv)


def calibrate_bounded_entropy_weights(
    covariates: pd.DataFrame,
) -> tuple[
    BoundedCalibrationResult,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Minimize relative entropy from equal-event base weights subject to:
      * sum_j w_ej = 1 in every matched event;
      * singleton weights fixed at 1;
      * multi-control weights in [0.20 * base_weight, 0.80];
      * each frozen-scale standardized covariate mean discrepancy <= 0.10.
    """
    (
        winners, controls, xw, xc, base, winner_mean, scales, aeq, bounds
    ) = _prepare(covariates)

    balance_a, lower, upper = _balance_linear_system(xc, winner_mean, scales)
    aub = np.vstack([balance_a, -balance_a])
    bub = np.concatenate([upper, -lower])

    lp = linprog(
        c=np.zeros(len(controls), dtype=float),
        A_ub=aub,
        b_ub=bub,
        A_eq=aeq,
        b_eq=np.ones(aeq.shape[0], dtype=float),
        bounds=bounds,
        method="highs",
    )

    if not lp.success:
        weights = base.copy()
        max_std, event_err, bound_v = _constraint_diagnostics(
            weights, aeq, balance_a, winner_mean, scales, bounds
        )
        result = BoundedCalibrationResult(
            weights=weights,
            feasible=False,
            optimizer_success=False,
            optimizer_status=int(lp.status),
            optimizer_message=f"FEASIBILITY_FAILED: {lp.message}",
            iterations=0,
            entropy_objective=float("nan"),
            maximum_frozen_scale_standardized_moment_residual=max_std,
            maximum_event_sum_error=event_err,
            maximum_bound_violation=bound_v,
        )
        return result, winners, controls, winner_mean, scales, base

    x0 = np.asarray(lp.x, dtype=float)

    def objective(w: np.ndarray) -> float:
        return float(np.sum(w * np.log(w / base) - w + base))

    def gradient(w: np.ndarray) -> np.ndarray:
        return np.log(w / base)

    event_constraint = LinearConstraint(
        aeq,
        np.ones(aeq.shape[0], dtype=float),
        np.ones(aeq.shape[0], dtype=float),
    )
    balance_constraint = LinearConstraint(balance_a, lower, upper)

    opt = minimize(
        objective,
        x0=x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[event_constraint, balance_constraint],
        options={"ftol": OPT_TOL, "maxiter": MAX_ITER, "disp": False},
    )

    weights = np.asarray(opt.x, dtype=float)
    max_std, event_err, bound_v = _constraint_diagnostics(
        weights, aeq, balance_a, winner_mean, scales, bounds
    )

    optimizer_success = bool(
        opt.success
        and event_err <= 1e-8
        and bound_v <= 1e-8
        and max_std <= BALANCE_TOLERANCE + 1e-8
    )

    result = BoundedCalibrationResult(
        weights=weights,
        feasible=True,
        optimizer_success=optimizer_success,
        optimizer_status=int(opt.status),
        optimizer_message=str(opt.message),
        iterations=int(getattr(opt, "nit", 0)),
        entropy_objective=float(objective(weights)),
        maximum_frozen_scale_standardized_moment_residual=max_std,
        maximum_event_sum_error=event_err,
        maximum_bound_violation=bound_v,
    )
    return result, winners, controls, winner_mean, scales, base


def build_weight_registry(
    result: BoundedCalibrationResult,
    controls: pd.DataFrame,
    base: np.ndarray,
) -> pd.DataFrame:
    out = controls.copy()
    out["base_event_normalized_weight"] = base
    out["calibration_weight"] = result.weights
    out["weight_multiplier_vs_base"] = (
        out["calibration_weight"] / out["base_event_normalized_weight"]
    )
    out["multi_control_event"] = out["control_count_in_event"].astype(int).gt(1)

    keep = [
        "unit_id", "event_id", "academy_record_id", "academy_award_year",
        "award_category", "person_name", "imdb_person_id",
        "control_count_in_event", "multi_control_event",
        "base_event_normalized_weight", "calibration_weight",
        "weight_multiplier_vs_base", *BALANCE_COVARIATES,
    ]
    return out[keep].sort_values(
        ["academy_award_year", "award_category", "event_id", "person_name"],
        kind="stable",
    ).reset_index(drop=True)


def build_prepost_balance_summary(
    winners: pd.DataFrame,
    controls: pd.DataFrame,
    base: np.ndarray,
    calibrated: np.ndarray,
    scales: np.ndarray,
) -> pd.DataFrame:
    winner_w = np.ones(len(winners), dtype=float)
    labels = {
        "pre_window_acting_film_count": "PRE-window acting-film count",
        "canonical_prior_acting_film_count": "Canonical prior acting-film count",
        "canonical_prior_active_year_count": "Canonical prior active-year count",
        "canonical_career_tenure_years": "Canonical career tenure (years)",
        "prior_oscar_acting_nominations_1974plus": "Prior acting-Oscar nominations (1974+ horizon)",
    }

    rows = []
    for j, col in enumerate(BALANCE_COVARIATES):
        xw = pd.to_numeric(winners[col], errors="raise").to_numpy(dtype=float)
        xc = pd.to_numeric(controls[col], errors="raise").to_numpy(dtype=float)
        winner_mean = _weighted_mean(xw, winner_w)
        base_mean = _weighted_mean(xc, base)
        final_mean = _weighted_mean(xc, calibrated)

        pre_smd = _smd(xw, winner_w, xc, base)
        post_smd = _smd(xw, winner_w, xc, calibrated)
        frozen_scale_std_resid = float((winner_mean - final_mean) / scales[j])

        rows.append(
            {
                "covariate": col,
                "display_label": labels[col],
                "winner_mean": winner_mean,
                "control_base_mean": base_mean,
                "control_calibrated_mean": final_mean,
                "pre_weight_standardized_mean_difference": pre_smd,
                "pre_weight_absolute_smd": abs(pre_smd),
                "post_weight_standardized_mean_difference": post_smd,
                "post_weight_absolute_smd": abs(post_smd),
                "frozen_v04_scale_standardized_mean_residual": frozen_scale_std_resid,
                "absolute_smd_reduction": abs(pre_smd) - abs(post_smd),
                "post_abs_smd_le_0_10": bool(abs(post_smd) <= BALANCE_TOLERANCE + 1e-10),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["post_weight_absolute_smd", "covariate"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)


def build_weight_diagnostics(
    weights: pd.DataFrame,
    balance: pd.DataFrame,
    result: BoundedCalibrationResult,
) -> dict:
    base = weights["base_event_normalized_weight"].to_numpy(dtype=float)
    final = weights["calibration_weight"].to_numpy(dtype=float)

    base_ess = effective_sample_size(base)
    calibrated_ess = effective_sample_size(final)
    ess_ratio = calibrated_ess / base_ess

    multi = weights[weights["multi_control_event"].astype(bool)].copy()
    max_multi_weight = float(multi["calibration_weight"].max())
    min_multi_multiplier = float(multi["weight_multiplier_vs_base"].min())
    max_multi_multiplier = float(multi["weight_multiplier_vs_base"].max())

    event_diag = (
        weights.groupby("event_id", sort=False)
        .agg(
            control_count=("calibration_weight", "size"),
            max_weight=("calibration_weight", "max"),
            min_weight=("calibration_weight", "min"),
        )
        .reset_index()
    )
    multi_event_diag = event_diag[event_diag["control_count"].gt(1)]
    multi_events_ge_095 = int((multi_event_diag["max_weight"] >= 0.95 - 1e-12).sum())

    max_post_smd = float(balance["post_weight_absolute_smd"].max())

    gates = {
        "linear_balance_problem_feasible": bool(result.feasible),
        "entropy_optimizer_success": bool(result.optimizer_success),
        "post_weight_balance_all_abs_smd_le_0_10": bool(
            max_post_smd <= BALANCE_TOLERANCE + 1e-10
        ),
        "ess_ratio_ge_0_60": bool(ess_ratio >= MIN_ESS_RATIO),
        "multi_control_max_weight_le_0_80": bool(
            max_multi_weight <= MAX_MULTI_CONTROL_WEIGHT + 1e-10
        ),
        "multi_control_min_multiplier_ge_0_20": bool(
            min_multi_multiplier >= MIN_BASE_WEIGHT_MULTIPLIER - 1e-10
        ),
    }
    authorized = bool(all(gates.values()))

    return {
        "calibration_method": "bounded_event_normalized_approximate_entropy_balancing",
        "events": EXPECTED_EVENTS,
        "control_event_rows": EXPECTED_CONTROLS,
        "singleton_control_events": int((event_diag["control_count"] == 1).sum()),
        "multi_control_events": int((event_diag["control_count"] > 1).sum()),
        "linear_balance_problem_feasible": bool(result.feasible),
        "optimizer_success": bool(result.optimizer_success),
        "optimizer_status": int(result.optimizer_status),
        "optimizer_message": result.optimizer_message,
        "iterations": int(result.iterations),
        "entropy_objective": (
            None
            if not np.isfinite(result.entropy_objective)
            else float(result.entropy_objective)
        ),
        "maximum_frozen_scale_standardized_moment_residual": float(
            result.maximum_frozen_scale_standardized_moment_residual
        ),
        "maximum_event_sum_error": float(result.maximum_event_sum_error),
        "maximum_bound_violation": float(result.maximum_bound_violation),
        "base_control_ess": float(base_ess),
        "calibrated_control_ess": float(calibrated_ess),
        "calibrated_to_base_ess_ratio": float(ess_ratio),
        "minimum_control_weight_all_events": float(final.min()),
        "maximum_control_weight_all_events": float(final.max()),
        "maximum_multi_control_weight": max_multi_weight,
        "minimum_multi_control_weight_multiplier_vs_base": min_multi_multiplier,
        "maximum_multi_control_weight_multiplier_vs_base": max_multi_multiplier,
        "multi_control_events_with_max_weight_ge_0_95": multi_events_ge_095,
        "maximum_post_weight_absolute_smd": max_post_smd,
        "acceptance_thresholds": {
            "balance_tolerance_absolute_smd": BALANCE_TOLERANCE,
            "minimum_calibrated_to_base_ess_ratio": MIN_ESS_RATIO,
            "maximum_multi_control_weight": MAX_MULTI_CONTROL_WEIGHT,
            "minimum_multi_control_base_weight_multiplier": MIN_BASE_WEIGHT_MULTIPLIER,
            "singleton_control_weight": 1.0,
        },
        "acceptance_gates": gates,
        "adjusted_reception_sensitivity_authorized": authorized,
        "authorization_status": (
            "AUTHORIZED_FOR_SECONDARY_RECEPTION_SENSITIVITY"
            if authorized
            else "NOT_AUTHORIZED_WEIGHTING_DIAGNOSTICS_FAILED"
        ),
    }
