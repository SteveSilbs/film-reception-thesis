from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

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
        raise AssertionError(f"Reception-blind violation: {bad}")


def bool_from_roundtrip(s: pd.Series) -> pd.Series:
    vals = s.astype(str).str.strip().str.casefold()
    out = vals.map({"true": True, "false": False, "1": True, "0": False})
    out[s.isna()] = pd.NA
    return out.astype("boolean")


def build_creator_role_year_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse structural metadata to one creator-role-calendar-year selection event.

    All columns below should be constant within person x role x release_year because
    the Phase 5M clocks deliberately use information strictly prior to the release
    year. Fail closed if that invariant is violated.
    """
    required = [
        "person_id", "role", "release_year",
        "experience_stage", "age_band", "true_career_stage",
        "continue_within_5y",
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")

    x = df[required].copy()
    x["release_year"] = pd.to_numeric(x["release_year"], errors="raise").astype(int)
    x["continue_within_5y"] = bool_from_roundtrip(x["continue_within_5y"])

    keys = ["person_id", "role", "release_year"]
    for col in [
        "experience_stage", "age_band", "true_career_stage", "continue_within_5y"
    ]:
        nunique = x.groupby(keys, dropna=False)[col].nunique(dropna=False)
        if (nunique > 1).any():
            bad = nunique[nunique > 1].head(10)
            raise RuntimeError(
                f"{col} varies within creator-role-year; examples: {bad.to_dict()}"
            )

    out = (
        x.groupby(keys, as_index=False, dropna=False)
        .agg(
            experience_stage=("experience_stage", "first"),
            age_band=("age_band", "first"),
            true_career_stage=("true_career_stage", "first"),
            continue_within_5y=("continue_within_5y", "first"),
            n_dmc_films_in_year=("release_year", "size"),
        )
    )
    return out


def add_previous_distinct_dmc_year(year_table: pd.DataFrame) -> pd.DataFrame:
    x = year_table.sort_values(
        ["person_id", "role", "release_year"], kind="stable"
    ).copy()
    x["previous_DMC_release_year"] = (
        x.groupby(["person_id", "role"])["release_year"].shift(1)
    )
    return x
