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
    restore = np.empty_like(q)
    restore[order] = q
    out[idx] = restore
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
    restore = np.empty_like(adj)
    restore[order] = adj
    out[idx] = restore
    return out


def chronological_stage(age_band: object) -> str | None:
    if age_band is None or pd.isna(age_band):
        return None
    b = str(age_band)
    if b in {"<25","25-29","30-34"}:
        return "young"
    if b in {"35-39","40-44","45-49","50-54"}:
        return "midlife"
    if b in {"55-59","60-64","65-69","70+"}:
        return "older"
    return None


def career_stage(career_age: object) -> str | None:
    if career_age is None or pd.isna(career_age):
        return None
    x = float(career_age)
    if x < 0:
        return None
    if x <= 9:
        return "early"
    if x <= 19:
        return "middle"
    return "late"


def _group_demean_once(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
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
    last = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _group_demean_once(x, g1, int(g1.max()) + 1)
        x = _group_demean_once(x, g2, int(g2.max()) + 1)
        last = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last < tol:
            return x, it, last
    raise RuntimeError(f"Two-way demeaning failed to converge after {max_iter} iterations; last={last:.3e}")


def fit_two_way_fe_stage(
    df: pd.DataFrame,
    *,
    outcome: str,
    stage_col: str,
    categories: list[str],
    reference: str,
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict]:
    import statsmodels.api as sm

    use = df[[outcome, stage_col, "person_id", "release_year", "film_key"]].dropna().copy()
    text = use[stage_col].astype(str)
    unknown = sorted(set(text) - set(categories))
    if unknown:
        raise ValueError(f"Unexpected {stage_col}: {unknown}")

    names = [c for c in categories if c != reference]
    X = np.column_stack([(text == c).astype(float).to_numpy() for c in names])
    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)

    resid, iters, delta = two_way_demean(
        np.column_stack([y, X]),
        use["person_id"].astype(str).to_numpy(),
        use["release_year"].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr, Xr = resid[:,0], resid[:,1:]

    keep = np.var(Xr, axis=0) > 1e-14
    kept_names = [n for n,k in zip(names, keep) if k]
    dropped = [n for n,k in zip(names, keep) if not k]
    Xr = Xr[:, keep]
    if Xr.shape[1] == 0:
        raise RuntimeError("All stage indicators absorbed by fixed effects.")

    creator_codes, creator_levels = pd.factorize(use["person_id"].astype(str), sort=True)
    film_codes, film_levels = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(yr, Xr, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True, "df_correction": True},
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))

    rows = []
    for i, term in enumerate(kept_names):
        rows.append({
            "term": term,
            "reference": reference,
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i,0]),
            "ci95_high": float(ci[i,1]),
            "effect_sd_units": float(fit.params[i] / np.std(y, ddof=1)),
        })

    R = np.eye(len(kept_names))
    wt = fit.wald_test(R, scalar=True)
    diag = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creator_levels)),
        "n_film_clusters": int(len(film_levels)),
        "n_release_years": int(use["release_year"].nunique()),
        "n_parameters": int(len(kept_names)),
        "dropped_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
        "omnibus_statistic": float(np.asarray(wt.statistic).squeeze()),
        "omnibus_p_value": float(np.asarray(wt.pvalue).squeeze()),
    }
    return pd.DataFrame(rows), diag
