from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import norm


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


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    pv = p[valid_idx]
    if len(pv) == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    restore = np.empty_like(q)
    restore[order] = q
    out[valid_idx] = restore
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
    restore = np.empty_like(adj)
    restore[order] = adj
    out[valid_idx] = restore
    return out


def tied_best_fractional_registry(
    group: pd.DataFrame,
    *,
    outcome: str,
) -> dict:
    """
    One creator-role-outcome summary. Tied maximum-score films share total best-work
    weight equally. Under the randomization null, the m tied maxima occupy a uniformly
    random subset of m of the n observed film slots.
    """
    g = group[[outcome, "age_at_release", "age_band", "age_stage", "film_key", "release_year"]].dropna(
        subset=[outcome, "age_at_release", "age_band", "age_stage", "film_key"]
    ).copy()
    g[outcome] = pd.to_numeric(g[outcome], errors="coerce")
    g["age_at_release"] = pd.to_numeric(g["age_at_release"], errors="coerce")
    g = g.dropna(subset=[outcome, "age_at_release"])
    n = len(g)
    if n == 0:
        raise ValueError("Empty creator group.")

    max_score = float(g[outcome].max())
    top = g[g[outcome] == max_score].copy()
    m = len(top)

    ages = g["age_at_release"].to_numpy(float)
    top_ages = top["age_at_release"].to_numpy(float)
    mean_age = float(ages.mean())
    best_mean_age = float(top_ages.mean())
    age_shift = best_mean_age - mean_age

    # Finite-population variance of the mean of m sampled slots without replacement.
    # Population variance here uses denominator n (ddof=0).
    pop_var = float(np.var(ages, ddof=0))
    if n > 1 and m < n and m > 0:
        var_best_mean_age = ((n - m) / (n - 1)) * pop_var / m
    else:
        var_best_mean_age = 0.0

    row = {
        "n_films": int(n),
        "n_tied_best_films": int(m),
        "max_score": max_score,
        "mean_observed_age": mean_age,
        "best_fractional_mean_age": best_mean_age,
        "best_mean_age_shift_vs_opportunity": age_shift,
        "null_variance_best_mean_age": var_best_mean_age,
        "min_age": float(ages.min()),
        "max_age": float(ages.max()),
        "n_age_bands": int(g["age_band"].nunique()),
    }

    for stage in ("young", "midlife", "older"):
        k = int((g["age_stage"] == stage).sum())
        x = int((top["age_stage"] == stage).sum())
        observed_share = x / m
        expected_share = k / n
        # X ~ Hypergeometric(N=n, K=k, draws=m); variance of X/m.
        if n > 1 and m > 0:
            var_x = m * (k / n) * (1 - k / n) * ((n - m) / (n - 1))
            var_share = var_x / (m * m)
        else:
            var_share = 0.0
        row[f"{stage}_film_share"] = expected_share
        row[f"{stage}_best_share"] = observed_share
        row[f"{stage}_best_share_excess"] = observed_share - expected_share
        row[f"{stage}_null_variance_best_share"] = var_share
    return row


def aggregate_randomization_test(
    registry: pd.DataFrame,
    *,
    value_col: str,
    variance_col: str,
) -> dict:
    d = registry[[value_col, variance_col]].dropna().copy()
    n = len(d)
    if n == 0:
        raise ValueError("No rows for aggregate randomization test.")
    obs = float(d[value_col].mean())
    # Independent within-creator randomizations -> variance of equal-weighted mean.
    null_var = float(d[variance_col].sum() / (n * n))
    se = float(np.sqrt(null_var))
    if se == 0:
        z = 0.0 if abs(obs) < 1e-15 else np.sign(obs) * np.inf
        p = 1.0 if abs(obs) < 1e-15 else 0.0
    else:
        z = obs / se
        p = float(2 * norm.sf(abs(z)))
    return {
        "n_creators": int(n),
        "observed_mean_excess": obs,
        "null_standard_error": se,
        "z_value": float(z),
        "p_value": p,
        "ci95_low": float(obs - 1.96 * se),
        "ci95_high": float(obs + 1.96 * se),
    }
