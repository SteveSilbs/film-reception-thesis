from __future__ import annotations

import hashlib
import json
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


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold().eq("true")


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    pv = p[idx]
    if len(pv) == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    restored = np.empty_like(q)
    restored[order] = q
    out[idx] = restored
    return out


def holm_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    pv = p[idx]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    adj = np.minimum(adj, 1.0)
    restored = np.empty_like(adj)
    restored[order] = adj
    out[idx] = restored
    return out


def _demean_once(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = arr.copy()
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = np.nan
    for j in range(arr.shape[1]):
        sums = np.bincount(codes, weights=arr[:, j], minlength=n_groups)
        means = sums / counts
        out[:, j] -= means[codes]
    return out


def two_way_demean(arr, group1, group2, *, tol=1e-10, max_iter=500):
    x = np.asarray(arr, dtype=float).copy()
    if x.ndim == 1:
        x = x[:, None]
    g1, _ = pd.factorize(group1, sort=True)
    g2, _ = pd.factorize(group2, sort=True)
    if (g1 < 0).any() or (g2 < 0).any():
        raise ValueError("Fixed-effect group contains missing values.")
    last = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _demean_once(x, g1, int(g1.max()) + 1)
        x = _demean_once(x, g2, int(g2.max()) + 1)
        last = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last < tol:
            return x, it, last
    raise RuntimeError(
        f"Two-way demeaning failed to converge after {max_iter} iterations; last={last:.3e}"
    )


def fit_fe_design(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    import statsmodels.api as sm

    required = [outcome, "person_id", "release_year", "film_key"]
    use = df[required].copy()
    use = use.join(design)
    use = use.dropna(subset=required)
    design_cols = list(design.columns)
    if not design_cols:
        raise ValueError("Empty design matrix.")

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    X = use[design_cols].astype(float).to_numpy()

    resid, iters, delta = two_way_demean(
        np.column_stack([y, X]),
        use["person_id"].astype(str).to_numpy(),
        use["release_year"].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr = resid[:, 0]
    Xr = resid[:, 1:]
    keep = np.var(Xr, axis=0) > 1e-14
    kept = [c for c, k in zip(design_cols, keep) if k]
    dropped = [c for c, k in zip(design_cols, keep) if not k]
    Xr = Xr[:, keep]
    if Xr.shape[1] == 0:
        raise RuntimeError("All design terms were absorbed by fixed effects.")

    creator_codes, creators = pd.factorize(use["person_id"].astype(str), sort=True)
    film_codes, films = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(yr, Xr, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True, "df_correction": True},
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))

    rows = []
    for i, term in enumerate(kept):
        rows.append({
            "term": term,
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i, 0]),
            "ci95_high": float(ci[i, 1]),
            "effect_sd_units": float(fit.params[i] / np.std(y, ddof=1)),
        })

    wt = fit.wald_test(np.eye(len(kept)), scalar=True)
    diag = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creators)),
        "n_film_clusters": int(len(films)),
        "n_release_years": int(use["release_year"].nunique()),
        "n_parameters": int(len(kept)),
        "dropped_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
        "outcome_mean": float(y.mean()),
        "outcome_sd": float(np.std(y, ddof=1)),
        "omnibus_statistic": float(np.asarray(wt.statistic).squeeze()),
        "omnibus_p_value": float(np.asarray(wt.pvalue).squeeze()),
    }
    return pd.DataFrame(rows), diag, np.asarray(fit.cov_params())


def stage_design(stage: pd.Series) -> pd.DataFrame:
    s = stage.astype(str)
    return pd.DataFrame({
        "early": (s == "early").astype(float),
        "late": (s == "late").astype(float),
    }, index=stage.index)


def interaction_design(stage: pd.Series, late_starter: pd.Series) -> pd.DataFrame:
    s = stage.astype(str)
    late = late_starter.astype(bool).astype(float)
    early = (s == "early").astype(float)
    late_stage = (s == "late").astype(float)
    return pd.DataFrame({
        "early": early,
        "late": late_stage,
        "early_x_late_starter": early * late,
        "late_x_late_starter": late_stage * late,
    }, index=stage.index)
