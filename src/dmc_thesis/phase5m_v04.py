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


def two_way_demean(arr, group1, group2, *, tol=1e-10, max_iter=1000):
    x = np.asarray(arr, dtype=float).copy()
    if x.ndim == 1:
        x = x[:, None]
    g1, _ = pd.factorize(group1, sort=True)
    g2, _ = pd.factorize(group2, sort=True)
    if (g1 < 0).any() or (g2 < 0).any():
        raise ValueError("Absorbed fixed-effect group contains missing values.")

    last = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _demean_once(x, g1, int(g1.max()) + 1)
        x = _demean_once(x, g2, int(g2.max()) + 1)
        last = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last < tol:
            return x, it, last

    raise RuntimeError(
        f"Two-way demeaning failed after {max_iter} iterations; last max change={last:.3e}"
    )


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


def age_band_dummies(s: pd.Series, *, reference: str = "40-44") -> pd.DataFrame:
    return category_dummies(
        s,
        categories=AGE_BANDS,
        reference=reference,
        prefix="ageband__",
    )


def fit_absorbed_model(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    absorb_group1: pd.Series,
    absorb_group2: pd.Series,
    target_terms: list[str],
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict]:
    import statsmodels.api as sm

    required = [outcome, "person_id", "film_key", "release_year"]
    use = df[required].copy().join(design)
    use["_absorb1"] = absorb_group1
    use["_absorb2"] = absorb_group2
    design_cols = list(design.columns)

    use = use.dropna(subset=required + ["_absorb1", "_absorb2"])
    if len(use) == 0:
        raise RuntimeError("No model rows after required-value filtering.")

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    X = use[design_cols].astype(float).to_numpy()

    resid, iters, delta = two_way_demean(
        np.column_stack([y, X]),
        use["_absorb1"].astype(str).to_numpy(),
        use["_absorb2"].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr = resid[:, 0]
    Xr = resid[:, 1:]

    # Drop only terms that are fully absorbed (near-zero residual variance).
    var = np.var(Xr, axis=0)
    keep = var > 1e-14
    kept = [c for c, k in zip(design_cols, keep) if k]
    dropped = [c for c, k in zip(design_cols, keep) if not k]
    Xr = Xr[:, keep]

    missing_targets = [t for t in target_terms if t not in kept]
    if missing_targets:
        raise RuntimeError(f"Focal terms absorbed or missing: {missing_targets}")

    # Do not silently proceed through non-absorbed multicollinearity.
    rank = int(np.linalg.matrix_rank(Xr))
    if rank != Xr.shape[1]:
        raise RuntimeError(
            f"Residualized design is rank deficient ({rank} < {Xr.shape[1]}). "
            "Failing closed rather than dropping non-absorbed terms post hoc."
        )

    creator_codes, creators = pd.factorize(use["person_id"].astype(str), sort=True)
    film_codes, films = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(yr, Xr, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True, "df_correction": True},
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))

    rows = []
    ysd = float(np.std(y, ddof=1))
    for i, term in enumerate(kept):
        rows.append({
            "term": term,
            "term_type": (
                "age_band_control" if term.startswith("ageband__")
                else "experience" if term in {"novice", "veteran"}
                else "true_career" if term.startswith("career__")
                else "other"
            ),
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i, 0]),
            "ci95_high": float(ci[i, 1]),
            "effect_sd_units": float(fit.params[i] / ysd) if ysd > 0 else np.nan,
        })

    # Omnibus only over substantively targeted terms passed by caller.
    indices = [kept.index(t) for t in target_terms]
    R = np.zeros((len(indices), len(kept)))
    for r, idx in enumerate(indices):
        R[r, idx] = 1.0
    wt = fit.wald_test(R, scalar=True)

    diag = {
        "n_rows": int(len(use)),
        "n_creator_clusters": int(len(creators)),
        "n_film_clusters": int(len(films)),
        "n_release_years": int(use["release_year"].nunique()),
        "n_absorb_group1": int(use["_absorb1"].nunique()),
        "n_absorb_group2": int(use["_absorb2"].nunique()),
        "design_columns_before_absorption": int(len(design_cols)),
        "design_columns_retained": int(len(kept)),
        "design_rank": rank,
        "dropped_fully_absorbed_terms": "|".join(dropped),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
        "outcome_mean": float(y.mean()),
        "outcome_sd": ysd,
        "target_terms": "|".join(target_terms),
        "target_omnibus_statistic": float(np.asarray(wt.statistic).squeeze()),
        "target_omnibus_p_value": float(np.asarray(wt.pvalue).squeeze()),
    }
    return pd.DataFrame(rows), diag
