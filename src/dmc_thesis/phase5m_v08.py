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


def two_way_clustered_mean_test(values, creators, films) -> dict:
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

    fit = sm.OLS(y, np.ones((len(y), 1))).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": np.column_stack([creator_codes, film_codes]),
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


def metric_block(g: pd.DataFrame, models: list[str]) -> list[dict]:
    rows = []
    for model in models:
        ae = pd.to_numeric(g[f"abs_error__{model}"], errors="coerce")
        se = pd.to_numeric(g[f"sq_error__{model}"], errors="coerce")
        rows.append({
            "model": model,
            "n_rows": int(ae.notna().sum()),
            "mae": float(ae.mean()),
            "rmse": float(np.sqrt(se.mean())),
        })
    return rows
