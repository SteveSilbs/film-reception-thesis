from __future__ import annotations

import bisect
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


def assert_reception_blind_columns(columns: Iterable[str], forbidden_fragments: Iterable[str]) -> None:
    bad = [
        str(c) for c in columns
        if any(f.casefold() in str(c).casefold() for f in forbidden_fragments)
    ]
    if bad:
        raise AssertionError(f"Reception-blind violation: {bad}")


def build_credit_year_lookup(credit_year_counts: pd.DataFrame):
    """
    role/person -> sorted years in which at least one qualifying movie credit occurs.
    """
    required = {"role", "person_id", "credit_year", "n_unique_movie_credits"}
    missing = required - set(credit_year_counts.columns)
    if missing:
        raise KeyError(f"Credit-year table missing: {sorted(missing)}")

    lookup = {}
    for (role, pid), g in credit_year_counts.groupby(["role", "person_id"], sort=True):
        x = g[pd.to_numeric(g["n_unique_movie_credits"], errors="coerce") > 0].copy()
        years = sorted(pd.to_numeric(x["credit_year"], errors="raise").astype(int).unique())
        lookup[(str(role), str(pid))] = years
    return lookup


def next_credit_after_year(
    lookup,
    *,
    role: str,
    person_id: str,
    index_year: int,
):
    years = lookup.get((str(role), str(person_id)))
    if not years:
        return None
    j = bisect.bisect_right(years, int(index_year))
    if j >= len(years):
        return None
    return int(years[j])


def continuation_within_horizon(
    next_credit_year,
    *,
    index_year: int,
    horizon_years: int,
):
    if next_credit_year is None or pd.isna(next_credit_year):
        return False
    gap = int(next_credit_year) - int(index_year)
    return bool(1 <= gap <= int(horizon_years))


def support_switcher_count(
    df: pd.DataFrame,
    *,
    creator_col: str,
    outcome_col: str,
) -> int:
    """
    Number of creators with both 0 and 1 observed in a binary continuation outcome.
    """
    d = df[[creator_col, outcome_col]].dropna().copy()
    if d.empty:
        return 0
    g = d.groupby(creator_col)[outcome_col].nunique()
    return int((g >= 2).sum())
