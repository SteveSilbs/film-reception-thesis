from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


AGE_BANDS = [
    "<25", "25-29", "30-34", "35-39", "40-44",
    "45-49", "50-54", "55-59", "60-64", "65-69", "70+",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash_manifest(root: Path, manifest_path: Path) -> None:
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = obj.get("files", {})
    if not files:
        raise RuntimeError(f"Hash manifest has no files mapping: {manifest_path}")
    for rel, meta in files.items():
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Upstream file missing: {rel}")
        expected = meta["sha256"] if isinstance(meta, dict) else meta
        if sha256_file(p) != expected:
            raise AssertionError(f"Upstream hash mismatch: {rel}")


def bool_from_roundtrip(s: pd.Series) -> pd.Series:
    vals = s.astype(str).str.strip().str.casefold()
    out = vals.map({"true": True, "false": False, "1": True, "0": False})
    out.loc[s.isna()] = pd.NA
    return out.astype("boolean")


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    if len(idx) == 0:
        return out
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    restored = np.empty_like(q)
    restored[order] = q
    out[idx] = restored
    return out


def category_dummies(
    s: pd.Series,
    *,
    categories: list[str],
    reference: str,
    prefix: str = "",
) -> pd.DataFrame:
    vals = s.astype(str)
    bad = sorted(set(vals.dropna().unique()) - set(categories))
    if bad:
        raise ValueError(f"Unexpected category values: {bad}")
    out = {}
    for cat in categories:
        if cat == reference:
            continue
        name = f"{prefix}{cat}" if prefix else cat
        out[name] = (vals == cat).astype(float)
    return pd.DataFrame(out, index=s.index)


def _weighted_demean_once(
    arr: np.ndarray,
    codes: np.ndarray,
    n_groups: int,
    weights: np.ndarray,
) -> np.ndarray:
    out = arr.copy()
    denom = np.bincount(codes, weights=weights, minlength=n_groups).astype(float)
    denom[denom == 0] = np.nan
    for j in range(arr.shape[1]):
        numer = np.bincount(
            codes,
            weights=weights * arr[:, j],
            minlength=n_groups,
        )
        means = numer / denom
        out[:, j] -= means[codes]
    return out


def weighted_two_way_demean(
    arr,
    group1,
    group2,
    *,
    weights=None,
    tol=1e-10,
    max_iter=10000,
):
    x = np.asarray(arr, dtype=float).copy()
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if weights is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    if len(w) != n or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("Weights must be finite, positive, and match row count.")

    g1, _ = pd.factorize(group1, sort=True)
    g2, _ = pd.factorize(group2, sort=True)
    if (g1 < 0).any() or (g2 < 0).any():
        raise ValueError("Fixed-effect groups contain missing values.")

    last = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _weighted_demean_once(x, g1, int(g1.max()) + 1, w)
        x = _weighted_demean_once(x, g2, int(g2.max()) + 1, w)
        last = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last < tol:
            return x, it, last
    raise RuntimeError(
        f"Weighted two-way demeaning failed after {max_iter} iterations; last={last:.3e}"
    )


def fit_fe_lpm_with_predictions(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    group1: str,
    group2: str,
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """
    Fit an in-sample fixed-effect LPM by FWL and recover fitted values including
    the two additive FE components. Used only for frozen propensity weights.
    """
    use = df[[outcome, group1, group2]].copy().join(design)
    use = use.dropna()
    cols = list(design.columns)
    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Selection outcome must be binary.")
    X = use[cols].astype(float).to_numpy()

    resid, iters, delta = weighted_two_way_demean(
        np.column_stack([y, X]),
        use[group1].astype(str),
        use[group2].astype(str),
        weights=None,
        tol=tol,
        max_iter=max_iter,
    )
    yr, Xr = resid[:, 0], resid[:, 1:]

    var = np.var(Xr, axis=0)
    keep = var > 1e-14
    kept = [c for c, k in zip(cols, keep) if k]
    dropped = [c for c, k in zip(cols, keep) if not k]
    Xk = X[:, keep]
    Xrk = Xr[:, keep]

    rank = int(np.linalg.matrix_rank(Xrk))
    beta, _, _, _ = np.linalg.lstsq(Xrk, yr, rcond=None)

    # Recover the additive FE fitted component from y - X beta.
    structural_resid = y - Xk @ beta
    fe_resid, fe_iters, fe_delta = weighted_two_way_demean(
        structural_resid[:, None],
        use[group1].astype(str),
        use[group2].astype(str),
        weights=None,
        tol=tol,
        max_iter=max_iter,
    )
    fitted = y - fe_resid[:, 0]

    coef = pd.DataFrame({
        "term": kept,
        "coefficient": beta.astype(float),
    })
    diag = {
        "n_rows": int(len(use)),
        "events": int(y.sum()),
        "nonevents": int(len(y) - y.sum()),
        "event_rate": float(y.mean()),
        "n_creator_groups": int(use[group1].nunique()),
        "n_year_groups": int(use[group2].nunique()),
        "design_columns_before_absorption": int(len(cols)),
        "design_columns_retained": int(len(kept)),
        "within_design_rank": rank,
        "dropped_fully_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
        "fe_recovery_iterations": int(fe_iters),
        "fe_recovery_last_max_change": float(fe_delta),
        "prediction_min_before_clip": float(np.min(fitted)),
        "prediction_max_before_clip": float(np.max(fitted)),
    }
    # Preserve index correspondence to the original df; caller requires no dropped rows.
    if len(use) != len(df):
        raise RuntimeError("Selection model unexpectedly dropped rows.")
    return coef, fitted, diag


def fit_weighted_absorbed_reception(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    weights: Iterable[float],
    target_terms: list[str],
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict]:
    import statsmodels.api as sm

    required = [outcome, "person_id", "release_year", "film_key"]
    use = df[required].copy().join(design)
    use["_weight"] = np.asarray(list(weights), dtype=float)
    use = use.dropna()
    if len(use) != len(df):
        raise RuntimeError("Weighted reception model unexpectedly dropped rows.")

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    X = use[list(design.columns)].astype(float).to_numpy()
    w = use["_weight"].to_numpy(float)
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("Invalid trajectory weights.")

    resid, iters, delta = weighted_two_way_demean(
        np.column_stack([y, X]),
        use["person_id"].astype(str),
        use["release_year"].astype(str),
        weights=w,
        tol=tol,
        max_iter=max_iter,
    )
    yr, Xr = resid[:, 0], resid[:, 1:]

    cols = list(design.columns)
    # Weighted residual variance determines whether a term has any identifying variation.
    mean = np.average(Xr, axis=0, weights=w)
    var = np.average((Xr - mean) ** 2, axis=0, weights=w)
    keep = var > 1e-14
    kept = [c for c, k in zip(cols, keep) if k]
    dropped = [c for c, k in zip(cols, keep) if not k]
    Xr = Xr[:, keep]

    missing_targets = [t for t in target_terms if t not in kept]
    if missing_targets:
        raise RuntimeError(f"Weighted focal terms absorbed/missing: {missing_targets}")

    rank = int(np.linalg.matrix_rank(np.sqrt(w)[:, None] * Xr))
    if rank != Xr.shape[1]:
        raise RuntimeError(
            f"Weighted residualized design rank deficient: {rank} < {Xr.shape[1]}"
        )

    creator_codes, creators = pd.factorize(use["person_id"].astype(str), sort=True)
    film_codes, films = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.WLS(yr, Xr, weights=w, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": groups,
            "use_correction": True,
            "df_correction": True,
        },
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))

    rows = []
    ysd = float(np.std(y, ddof=1))
    for i, term in enumerate(kept):
        rows.append({
            "term": term,
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i, 0]),
            "ci95_high": float(ci[i, 1]),
            "effect_sd_units": float(fit.params[i] / ysd) if ysd > 0 else np.nan,
        })

    diag = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creators)),
        "n_film_clusters": int(len(films)),
        "n_release_years": int(use["release_year"].nunique()),
        "weight_mean": float(np.mean(w)),
        "weight_min": float(np.min(w)),
        "weight_max": float(np.max(w)),
        "weight_ess": float((w.sum() ** 2) / np.sum(w ** 2)),
        "weight_ess_fraction": float(((w.sum() ** 2) / np.sum(w ** 2)) / len(w)),
        "design_columns_before_absorption": int(len(cols)),
        "design_columns_retained": int(len(kept)),
        "design_rank": rank,
        "dropped_fully_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
    }
    return pd.DataFrame(rows), diag
