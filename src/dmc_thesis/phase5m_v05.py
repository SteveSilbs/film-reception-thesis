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


def normal_two_sided_p(z: float) -> float:
    if not np.isfinite(z):
        return float("nan")
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def fractional_tail_weights(scores: Iterable[float], *, k: int, upper: bool) -> np.ndarray:
    """
    Return weights in [0,1] summing to k.

    All observations strictly beyond the cutoff receive weight 1. Ties at the
    cutoff split the remaining tail mass equally, so the total weight is
    exactly k and no arbitrary within-tie ordering occurs.
    """
    x = np.asarray(list(scores), dtype=float)
    n = len(x)
    if n == 0:
        return np.array([], dtype=float)
    if not (1 <= int(k) <= n):
        raise ValueError(f"k must be in [1,n], got k={k}, n={n}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Scores must be finite.")

    order = np.unique(x)
    order = np.sort(order)
    if upper:
        order = order[::-1]

    w = np.zeros(n, dtype=float)
    remaining = float(k)
    for value in order:
        idx = np.where(x == value)[0]
        if remaining <= 0:
            break
        if len(idx) <= remaining + 1e-12:
            w[idx] = 1.0
            remaining -= len(idx)
        else:
            frac = remaining / len(idx)
            w[idx] = frac
            remaining = 0.0
            break

    if not np.isclose(w.sum(), float(k), atol=1e-10):
        raise AssertionError(f"Tail weights sum {w.sum()} != k={k}")
    if (w < -1e-12).any() or (w > 1 + 1e-12).any():
        raise AssertionError("Invalid fractional tail weight.")
    return w


def permutation_variance_stage_share(stage_mask: Iterable[bool], weights: Iterable[float]) -> float:
    """
    Exact finite-population randomization variance of a normalized weighted
    stage share under exchangeability of the fixed weight vector over the
    observed stage slots.
    """
    z = np.asarray(list(stage_mask), dtype=bool)
    w = np.asarray(list(weights), dtype=float)
    n = len(z)
    if n != len(w):
        raise ValueError("stage_mask and weights length differ")
    if n <= 1:
        return 0.0
    total = float(w.sum())
    if total <= 0:
        raise ValueError("weights must have positive total")
    m = int(z.sum())
    if m == 0 or m == n:
        return 0.0
    wn = w / total
    pop_var = float(np.mean((wn - wn.mean()) ** 2))
    return float(m * (n - m) / (n - 1) * pop_var)


def permutation_variance_stage_contrast(
    stage_mask: Iterable[bool],
    upper_weights: Iterable[float],
    lower_weights: Iterable[float],
) -> float:
    """
    Exact within-creator randomization variance for:
        upper normalized stage share - lower normalized stage share.
    """
    z = np.asarray(list(stage_mask), dtype=bool)
    u = np.asarray(list(upper_weights), dtype=float)
    l = np.asarray(list(lower_weights), dtype=float)
    if not (len(z) == len(u) == len(l)):
        raise ValueError("Inputs differ in length")
    n = len(z)
    if n <= 1:
        return 0.0
    if u.sum() <= 0 or l.sum() <= 0:
        raise ValueError("Tail weights must have positive sums.")
    d = u / u.sum() - l / l.sum()
    m = int(z.sum())
    if m == 0 or m == n:
        return 0.0
    # sum(d)==0, so expected contrast is exactly zero under permutation.
    if not np.isclose(d.sum(), 0.0, atol=1e-10):
        raise AssertionError("Normalized upper-lower weights should sum to zero.")
    pop_var = float(np.mean((d - d.mean()) ** 2))
    return float(m * (n - m) / (n - 1) * pop_var)


def gini_mean_difference(values: Iterable[float]) -> float:
    """
    Mean absolute difference over all unordered observation pairs.
    O(n log n) using sorted-order coefficients.
    """
    x = np.sort(np.asarray(list(values), dtype=float))
    n = len(x)
    if n < 2:
        return float("nan")
    if not np.all(np.isfinite(x)):
        raise ValueError("GMD values must be finite.")
    i = np.arange(1, n + 1, dtype=float)
    pair_sum = float(np.sum((2 * i - n - 1) * x))
    return float(2.0 * pair_sum / (n * (n - 1)))


def aggregate_randomization_effect(
    effects: Iterable[float],
    variances: Iterable[float],
) -> dict:
    e = np.asarray(list(effects), dtype=float)
    v = np.asarray(list(variances), dtype=float)
    ok = np.isfinite(e) & np.isfinite(v)
    e = e[ok]
    v = v[ok]
    n = len(e)
    if n == 0:
        return {
            "n_creators": 0,
            "mean_effect": np.nan,
            "null_se": np.nan,
            "z": np.nan,
            "p_value": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
        }
    mean = float(np.mean(e))
    var_mean = float(np.sum(v) / (n * n))
    se = math.sqrt(max(var_mean, 0.0))
    if se == 0:
        z = np.nan if np.isclose(mean, 0) else math.copysign(np.inf, mean)
    else:
        z = mean / se
    p = 0.0 if np.isinf(z) else normal_two_sided_p(z)
    return {
        "n_creators": int(n),
        "mean_effect": mean,
        "null_se": float(se),
        "z": float(z),
        "p_value": float(p),
        "ci95_low": float(mean - 1.959963984540054 * se),
        "ci95_high": float(mean + 1.959963984540054 * se),
    }
