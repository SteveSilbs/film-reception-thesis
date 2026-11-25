from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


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
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out.loc[vals.isin(["true", "1"])] = True
    out.loc[vals.isin(["false", "0"])] = False
    return out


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


def one_hot_sparse(values: Iterable, categories: list) -> sparse.csr_matrix:
    vals = pd.Series(list(values)).astype(str)
    mapping = {str(cat): i for i, cat in enumerate(categories)}
    codes = vals.map(mapping)
    if codes.isna().any():
        bad = sorted(vals[codes.isna()].unique().tolist())
        raise ValueError(f"Unexpected one-hot category values: {bad[:10]}")
    rows = np.arange(len(vals), dtype=int)
    cols = codes.to_numpy(int)
    data = np.ones(len(vals), dtype=float)
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(vals), len(categories)),
        dtype=float,
    )


def sorted_string_categories(values: Iterable) -> list[str]:
    return sorted(pd.Series(list(values)).astype(str).unique().tolist())


def build_sparse_propensity_matrix(
    df: pd.DataFrame,
    *,
    reception_col: str | None,
    experience_categories: list[str],
    age_categories: list[str],
    career_categories: list[str],
):
    """
    Symmetric full one-hot nuisance representation. Ridge regularization makes the
    redundant intercept/full-dummy parameterization finite; coefficients are nuisance
    prediction devices and receive no inferential interpretation.
    """
    n = len(df)
    mats = []
    feature_blocks = []

    if reception_col is not None:
        r = pd.to_numeric(df[reception_col], errors="raise").to_numpy(float)
        if not np.all(np.isfinite(r)):
            raise ValueError("Non-finite lagged reception.")
        mats.append(sparse.csr_matrix(r.reshape(-1, 1)))
        feature_blocks.append(("lagged_reception", 1))

    exp = one_hot_sparse(df["prior_experience_stage"], experience_categories)
    age = one_hot_sparse(df["prior_age_band"], age_categories)
    career = one_hot_sparse(df["prior_true_career_stage"], career_categories)

    creator_categories = sorted_string_categories(df["person_id"])
    year_categories = sorted_string_categories(df["prior_release_year"])
    creator = one_hot_sparse(df["person_id"], creator_categories)
    year = one_hot_sparse(df["prior_release_year"], year_categories)

    mats.extend([exp, age, career, creator, year])
    feature_blocks.extend([
        ("experience", exp.shape[1]),
        ("age_band", age.shape[1]),
        ("true_career_stage", career.shape[1]),
        ("creator", creator.shape[1]),
        ("prior_release_year", year.shape[1]),
    ])
    X = sparse.hstack(mats, format="csr")
    if X.shape[0] != n:
        raise AssertionError("Sparse propensity matrix row mismatch.")

    meta = {
        "n_features": int(X.shape[1]),
        "feature_blocks": {k: int(v) for k, v in feature_blocks},
        "n_creator_levels": int(len(creator_categories)),
        "n_year_levels": int(len(year_categories)),
    }
    return X, meta


def fit_sparse_logistic(
    X,
    y,
    *,
    C: float,
    solver: str,
    max_iter: int,
    tol: float,
    fit_intercept: bool,
    random_state: int,
):
    y = np.asarray(y, dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Logistic outcome must contain both 0 and 1.")

    model = LogisticRegression(
        penalty="l2",
        C=float(C),
        solver=solver,
        max_iter=int(max_iter),
        tol=float(tol),
        fit_intercept=bool(fit_intercept),
        random_state=int(random_state),
        n_jobs=-1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)

    convergence_warnings = [
        w for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    p = model.predict_proba(X)[:, 1]
    if not np.all(np.isfinite(p)):
        raise RuntimeError("Non-finite logistic probabilities.")
    if not np.all((p > 0) & (p < 1)):
        raise RuntimeError("Logistic probabilities not strictly in (0,1).")

    diag = {
        "converged_without_warning": len(convergence_warnings) == 0,
        "n_iter": int(np.max(model.n_iter_)),
        "max_iter": int(max_iter),
        "coefficient_l2_norm": float(np.linalg.norm(model.coef_)),
        "intercept": float(model.intercept_[0]),
        "prediction_min": float(np.min(p)),
        "prediction_max": float(np.max(p)),
    }
    return model, p, diag


def weight_summary(weights: Iterable[float]) -> dict:
    w = np.asarray(list(weights), dtype=float)
    if len(w) == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("Weights must be positive and finite.")
    q = np.quantile(w, [0.01, 0.50, 0.99])
    ess = float((w.sum() ** 2) / np.sum(w ** 2))
    return {
        "min": float(np.min(w)),
        "p01": float(q[0]),
        "p50": float(q[1]),
        "p99": float(q[2]),
        "max": float(np.max(w)),
        "ess": ess,
        "ess_fraction": float(ess / len(w)),
    }
