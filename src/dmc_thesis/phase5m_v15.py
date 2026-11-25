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


def assert_reception_blind_columns(
    columns: Iterable[str],
    forbidden_fragments: Iterable[str],
) -> None:
    bad = [
        str(c) for c in columns
        if any(f.casefold() in str(c).casefold() for f in forbidden_fragments)
    ]
    if bad:
        raise AssertionError(f"Outcome-blind violation: {bad}")


def derive_debut_year(
    release_year: pd.Series,
    true_career_age_years: pd.Series,
    *,
    integer_tolerance: float,
) -> pd.Series:
    ry = pd.to_numeric(release_year, errors="coerce")
    ca = pd.to_numeric(true_career_age_years, errors="coerce")
    raw = ry - ca
    rounded = np.rint(raw)
    bad = raw.notna() & (np.abs(raw - rounded) > float(integer_tolerance))
    if bad.any():
        raise RuntimeError(
            f"Derived debut year is non-integer beyond tolerance on {int(bad.sum())} rows."
        )
    out = pd.Series(pd.NA, index=release_year.index, dtype="Int64")
    ok = raw.notna()
    out.loc[ok] = rounded.loc[ok].astype(int)
    return out


def require_constant_debut_within_person_role(
    df: pd.DataFrame,
    *,
    debut_col: str,
) -> pd.DataFrame:
    g = (
        df.groupby(["person_id", "role"], as_index=False)
        .agg(
            debut_year_min=(debut_col, "min"),
            debut_year_max=(debut_col, "max"),
            distinct_derived_debut_years=(debut_col, "nunique"),
            rows=("film_key", "size"),
        )
    )
    g["debut_year_invariant_ok"] = (
        g["distinct_derived_debut_years"].eq(1)
        & g["debut_year_min"].eq(g["debut_year_max"])
    )
    if not g["debut_year_invariant_ok"].all():
        bad = g[~g["debut_year_invariant_ok"]].head(10)
        raise RuntimeError(
            "Derived debut year is not constant within person-role; examples: "
            + bad.to_json(orient="records")
        )
    return g


def assign_debut_cohort(year: int, cohorts: list[dict]) -> str | None:
    if pd.isna(year):
        return None
    y = int(year)
    for c in cohorts:
        if int(c["min"]) <= y <= int(c["max"]):
            return str(c["label"])
    return None
