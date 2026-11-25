from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash_manifest(root: Path, manifest_path: Path) -> None:
    import json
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


def _group_demean_once(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = arr.copy()
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = np.nan
    for j in range(arr.shape[1]):
        sums = np.bincount(codes, weights=arr[:, j], minlength=n_groups)
        means = sums / counts
        out[:, j] -= means[codes]
    return out


def two_way_demean(
    arr: np.ndarray,
    group1: np.ndarray,
    group2: np.ndarray,
    *,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> tuple[np.ndarray, int, float]:
    """Alternating projections onto the complement of two fixed-effect spaces."""
    x = np.asarray(arr, dtype=float).copy()
    if x.ndim == 1:
        x = x[:, None]
    g1, _ = pd.factorize(group1, sort=True)
    g2, _ = pd.factorize(group2, sort=True)
    if (g1 < 0).any() or (g2 < 0).any():
        raise ValueError("Fixed-effect groups contain missing values.")

    last_delta = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _group_demean_once(x, g1, int(g1.max()) + 1)
        x = _group_demean_once(x, g2, int(g2.max()) + 1)
        last_delta = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last_delta < tol:
            return x, it, last_delta
    raise RuntimeError(
        f"Two-way fixed-effect demeaning failed to converge after {max_iter} iterations; "
        f"last max change={last_delta:.3e}"
    )


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if len(pv) == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    restore = np.empty_like(q)
    restore[order] = q
    out[np.where(valid)[0]] = restore
    return out


def holm_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    pv = p[valid_idx]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    adj = np.minimum(adj, 1.0)
    restored = np.empty_like(adj)
    restored[order] = adj
    out[valid_idx] = restored
    return out


def stage_from_age_band(age_band: object) -> str | None:
    if age_band is None or pd.isna(age_band):
        return None
    b = str(age_band)
    if b in {"<25", "25-29", "30-34"}:
        return "young"
    if b in {"35-39", "40-44", "45-49", "50-54"}:
        return "midlife"
    if b in {"55-59", "60-64", "65-69", "70+"}:
        return "older"
    return None


def build_dummy_matrix(values: pd.Series, categories: list[str], reference: str) -> tuple[np.ndarray, list[str]]:
    if reference not in categories:
        raise ValueError(f"Reference category {reference!r} not in categories.")
    cols = []
    names = []
    text = values.astype(str)
    for cat in categories:
        if cat == reference:
            continue
        cols.append((text == cat).astype(float).to_numpy())
        names.append(cat)
    return np.column_stack(cols), names


def fit_two_way_fe(
    df: pd.DataFrame,
    *,
    outcome: str,
    category_col: str,
    categories: list[str],
    reference: str,
    creator_col: str = "person_id",
    year_col: str = "release_year",
    film_col: str = "film_key",
    tol: float = 1e-10,
    max_iter: int = 500,
) -> tuple[pd.DataFrame, dict]:
    """
    Fit y ~ category indicators + creator FE + release-year FE by FWL residualization.
    Two-way cluster-robust covariance is delegated to statsmodels on the residualized
    regression, clustered by creator and film.
    """
    try:
        import statsmodels.api as sm
    except Exception as exc:
        raise RuntimeError(
            "Phase 5L v0.3 requires statsmodels for two-way clustered covariance."
        ) from exc

    use = df[[outcome, category_col, creator_col, year_col, film_col]].dropna().copy()
    if len(use) == 0:
        raise RuntimeError(f"No complete rows for {outcome} / {category_col}.")

    unknown = sorted(set(use[category_col].astype(str)) - set(categories))
    if unknown:
        raise ValueError(f"Unexpected {category_col} values: {unknown}")

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(dtype=float)
    X, names = build_dummy_matrix(use[category_col], categories, reference)
    joined = np.column_stack([y, X])
    resid, iterations, delta = two_way_demean(
        joined,
        use[creator_col].astype(str).to_numpy(),
        use[year_col].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr = resid[:, 0]
    Xr = resid[:, 1:]

    variances = np.var(Xr, axis=0)
    keep = variances > 1e-14
    dropped = [names[i] for i in range(len(names)) if not keep[i]]
    if not keep.any():
        raise RuntimeError(f"All {category_col} indicators are absorbed by fixed effects.")
    Xr = Xr[:, keep]
    kept_names = [names[i] for i in range(len(names)) if keep[i]]

    creator_codes, creator_levels = pd.factorize(use[creator_col].astype(str), sort=True)
    film_codes, film_levels = pd.factorize(use[film_col].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    model = sm.OLS(yr, Xr, hasconst=False)
    fit = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True, "df_correction": True},
    )

    ci = np.asarray(fit.conf_int(alpha=0.05))
    rows = []
    for i, name in enumerate(kept_names):
        rows.append({
            "term": name,
            "reference": reference,
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i, 0]),
            "ci95_high": float(ci[i, 1]),
        })

    k = len(kept_names)
    R = np.eye(k)
    try:
        wt = fit.wald_test(R, scalar=True)
        omnibus_stat = float(np.asarray(wt.statistic).squeeze())
        omnibus_p = float(np.asarray(wt.pvalue).squeeze())
    except TypeError:
        wt = fit.wald_test(R)
        omnibus_stat = float(np.asarray(wt.statistic).squeeze())
        omnibus_p = float(np.asarray(wt.pvalue).squeeze())

    diagnostics = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creator_levels)),
        "n_film_clusters": int(len(film_levels)),
        "n_release_years": int(use[year_col].nunique()),
        "n_parameters": int(k),
        "dropped_absorbed_terms": dropped,
        "demean_iterations": int(iterations),
        "demean_last_max_change": float(delta),
        "outcome_mean": float(y.mean()),
        "outcome_sd": float(y.std(ddof=1)),
        "residualized_outcome_sd": float(yr.std(ddof=1)),
        "r_squared_residualized": float(fit.rsquared),
        "omnibus_statistic": omnibus_stat,
        "omnibus_p_value": omnibus_p,
    }
    return pd.DataFrame(rows), diagnostics
