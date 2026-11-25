from __future__ import annotations

import hashlib
import json
import math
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
        actual = sha256_file(p)
        if actual != expected:
            raise AssertionError(f"Upstream hash mismatch: {rel}")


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


def basis_values(values: Iterable[float], spec: dict) -> np.ndarray:
    x = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Basis input contains non-finite values.")
    xc = np.clip(x, float(spec["lower_clip"]), float(spec["upper_clip"]))
    z = (xc - float(spec["center"])) / float(spec["scale_iqr"])
    knots_z = [
        (float(k) - float(spec["center"])) / float(spec["scale_iqr"])
        for k in spec["knots"]
    ]
    cols = [z]
    cols.extend([np.maximum(z - k, 0.0) for k in knots_z])
    return np.column_stack(cols)


def within_creator_transform(
    y: np.ndarray,
    X: np.ndarray,
    creator_ids: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    creators = pd.Series(list(creator_ids), dtype=str)
    if len(y) != len(X) or len(y) != len(creators):
        raise ValueError("Length mismatch in within_creator_transform.")
    codes, uniques = pd.factorize(creators, sort=True)
    counts = np.bincount(codes).astype(float)

    ysum = np.bincount(codes, weights=y)
    ymean = ysum / counts
    yr = y - ymean[codes]

    Xr = X.copy()
    for j in range(X.shape[1]):
        xsum = np.bincount(codes, weights=X[:, j])
        xmean = xsum / counts
        Xr[:, j] -= xmean[codes]
    return yr, Xr


def fit_clock_training_model(
    train: pd.DataFrame,
    *,
    outcome: str,
    predictor: str,
    basis_spec: dict,
    rank_tolerance: float,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    y = pd.to_numeric(train[outcome], errors="raise").to_numpy(float)
    X = basis_values(train[predictor], basis_spec)
    yr, Xr = within_creator_transform(y, X, train["person_id"].astype(str))

    rank = int(np.linalg.matrix_rank(Xr, tol=rank_tolerance))
    if rank != Xr.shape[1]:
        raise RuntimeError(
            f"Within-creator clock basis rank deficient: {rank} < {Xr.shape[1]}"
        )

    beta, _, _, _ = np.linalg.lstsq(Xr, yr, rcond=None)

    tmp = train[["person_id"]].copy()
    tmp["_residual_for_intercept"] = y - X @ beta
    intercepts = (
        tmp.groupby("person_id", as_index=False)["_residual_for_intercept"]
        .mean()
        .rename(columns={"_residual_for_intercept": "creator_intercept"})
    )

    fitted = intercepts.set_index("person_id")["creator_intercept"].reindex(
        train["person_id"]
    ).to_numpy(float) + X @ beta
    resid = y - fitted

    diagnostics = {
        "n_train_rows": int(len(train)),
        "n_train_creators": int(train["person_id"].nunique()),
        "n_train_films": int(train["film_key"].nunique()),
        "basis_columns": int(X.shape[1]),
        "within_basis_rank": rank,
        "training_rmse": float(np.sqrt(np.mean(resid ** 2))),
        "training_mae": float(np.mean(np.abs(resid))),
    }
    return beta, intercepts, diagnostics


def predict_clock(
    test: pd.DataFrame,
    *,
    predictor: str,
    basis_spec: dict,
    beta: np.ndarray,
    intercepts: pd.DataFrame,
) -> np.ndarray:
    inter = intercepts.set_index("person_id")["creator_intercept"]
    mapped = test["person_id"].map(inter)
    if mapped.isna().any():
        unseen = test.loc[mapped.isna(), "person_id"].astype(str).unique()[:10]
        raise RuntimeError(f"Unseen creators in test fold: {list(unseen)}")
    X = basis_values(test[predictor], basis_spec)
    return mapped.to_numpy(float) + X @ beta


def predict_creator_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    outcome: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    means = (
        train.groupby("person_id", as_index=False)[outcome]
        .mean()
        .rename(columns={outcome: "creator_intercept"})
    )
    inter = means.set_index("person_id")["creator_intercept"]
    pred = test["person_id"].map(inter)
    if pred.isna().any():
        unseen = test.loc[pred.isna(), "person_id"].astype(str).unique()[:10]
        raise RuntimeError(f"Baseline unseen test creators: {list(unseen)}")
    return pred.to_numpy(float), means


def metrics(y: Iterable[float], pred: Iterable[float], *, r2_reference_mean: float) -> dict:
    y = np.asarray(list(y), dtype=float)
    pred = np.asarray(list(pred), dtype=float)
    err = y - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum((y - float(r2_reference_mean)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else np.nan
    return {"mae": mae, "rmse": rmse, "r2": r2}


def two_way_clustered_mean_test(
    values: Iterable[float],
    creators: Iterable[str],
    films: Iterable[str],
) -> dict:
    import statsmodels.api as sm

    y = np.asarray(list(values), dtype=float)
    creators = pd.Series(list(creators), dtype=str)
    films = pd.Series(list(films), dtype=str)
    ok = np.isfinite(y)
    y = y[ok]
    creators = creators[ok].reset_index(drop=True)
    films = films[ok].reset_index(drop=True)

    if len(y) < 2:
        raise RuntimeError("Too few rows for clustered mean test.")
    creator_codes, creator_levels = pd.factorize(creators, sort=True)
    film_codes, film_levels = pd.factorize(films, sort=True)
    if len(creator_levels) < 2 or len(film_levels) < 2:
        raise RuntimeError("Need >=2 creator and film clusters.")

    X = np.ones((len(y), 1), dtype=float)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(y, X).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": groups,
            "use_correction": True,
            "df_correction": True,
        },
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))[0]
    return {
        "n_rows": int(len(y)),
        "n_creator_clusters": int(len(creator_levels)),
        "n_film_clusters": int(len(film_levels)),
        "mean_loss_difference": float(fit.params[0]),
        "std_error": float(fit.bse[0]),
        "t_value": float(fit.tvalues[0]),
        "p_value": float(fit.pvalues[0]),
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
    }
