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


def _demean_once(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = arr.copy()
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = np.nan
    for j in range(arr.shape[1]):
        sums = np.bincount(codes, weights=arr[:, j], minlength=n_groups)
        out[:, j] -= (sums / counts)[codes]
    return out


def two_way_demean(
    arr,
    group1,
    group2,
    *,
    tol: float = 1e-10,
    max_iter: int = 10000,
):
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
        f"Two-way demeaning failed after {max_iter} iterations; last={last:.3e}"
    )


def fit_reception_fe(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    target_terms: list[str],
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict]:
    import statsmodels.api as sm

    required = [outcome, "person_id", "release_year", "film_key"]
    use = df[required].copy().join(design)
    use = use.dropna()
    if len(use) != len(df):
        raise RuntimeError(
            f"{outcome}: model unexpectedly dropped {len(df) - len(use)} rows."
        )

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    X = use[list(design.columns)].astype(float).to_numpy()
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise ValueError("Non-finite outcome or design value.")

    resid, iters, delta = two_way_demean(
        np.column_stack([y, X]),
        use["person_id"].astype(str).to_numpy(),
        use["release_year"].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr = resid[:, 0]
    Xr = resid[:, 1:]
    cols = list(design.columns)

    var = np.var(Xr, axis=0)
    keep = var > 1e-14
    kept = [c for c, k in zip(cols, keep) if k]
    dropped = [c for c, k in zip(cols, keep) if not k]
    Xr = Xr[:, keep]

    missing_targets = [t for t in target_terms if t not in kept]
    if missing_targets:
        raise RuntimeError(f"Focal terms absorbed/missing: {missing_targets}")

    rank = int(np.linalg.matrix_rank(Xr))
    if rank != Xr.shape[1]:
        raise RuntimeError(
            f"Residualized design rank deficient: {rank} < {Xr.shape[1]}"
        )

    creator_codes, creators = pd.factorize(
        use["person_id"].astype(str), sort=True
    )
    film_codes, films = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(yr, Xr, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": groups,
            "use_correction": True,
            "df_correction": True,
        },
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))
    ysd = float(np.std(y, ddof=1))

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
            "effect_sd_units": (
                float(fit.params[i] / ysd) if ysd > 0 else np.nan
            ),
        })

    diagnostics = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creators)),
        "n_film_clusters": int(len(films)),
        "n_release_years": int(use["release_year"].nunique()),
        "outcome_mean": float(np.mean(y)),
        "outcome_sd": ysd,
        "design_columns_before_absorption": int(len(cols)),
        "design_columns_retained": int(len(kept)),
        "design_rank": rank,
        "dropped_fully_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
    }
    return pd.DataFrame(rows), diagnostics
