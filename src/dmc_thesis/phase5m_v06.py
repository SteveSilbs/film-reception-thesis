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


def film_fold(film_key: str, *, salt: str, n_folds: int) -> int:
    token = f"{salt}|{film_key}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big", signed=False)
    return int(value % int(n_folds))


def role_clock_spec(
    values: Iterable[float],
    *,
    lower_q: float,
    upper_q: float,
    knot_qs: list[float],
) -> dict:
    x = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(float)
    if len(x) == 0:
        raise ValueError("No valid predictor values.")
    qlo = float(np.quantile(x, lower_q))
    qhi = float(np.quantile(x, upper_q))
    if not qhi > qlo:
        raise ValueError("Clock predictor has no usable spread.")
    clipped = np.clip(x, qlo, qhi)
    knots = [float(np.quantile(clipped, q)) for q in knot_qs]
    if len(set(round(v, 12) for v in knots)) < len(knots):
        raise ValueError(
            f"Clock quantile knots collapse under ties: {knots}. "
            "Failing closed rather than changing basis complexity."
        )
    center = float(np.median(clipped))
    iqr = float(np.quantile(clipped, 0.75) - np.quantile(clipped, 0.25))
    if not iqr > 0:
        raise ValueError("Clock predictor IQR is zero.")
    return {
        "lower_clip": qlo,
        "upper_clip": qhi,
        "knots": knots,
        "center": center,
        "scale_iqr": iqr,
        "n_values": int(len(x)),
    }


def basis_values(values: Iterable[float], spec: dict) -> np.ndarray:
    x = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(x)):
        raise ValueError("Basis values must be finite.")
    xc = np.clip(x, spec["lower_clip"], spec["upper_clip"])
    z = (xc - spec["center"]) / spec["scale_iqr"]
    knots_z = [
        (float(k) - spec["center"]) / spec["scale_iqr"]
        for k in spec["knots"]
    ]
    cols = [z]
    cols.extend([np.maximum(z - k, 0.0) for k in knots_z])
    return np.column_stack(cols)
