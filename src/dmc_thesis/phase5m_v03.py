from __future__ import annotations

import bisect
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


def locate_unique_source(root: Path, candidates: Iterable[str], exact_name: str) -> Path:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p
    data_root = root / "data"
    found = sorted(
        p for p in data_root.rglob("*")
        if p.is_file()
        and p.name.casefold() in {
            exact_name.casefold(),
            exact_name.replace(".gz", "").casefold(),
        }
    )
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(f"Could not locate {exact_name}.")
    raise RuntimeError(
        f"Multiple candidates for {exact_name}; configure explicitly: "
        + "; ".join(str(p.relative_to(root)) for p in found[:20])
    )


def assert_outcome_blind_columns(columns: Iterable[str], forbidden_fragments: Iterable[str]) -> None:
    bad = [
        str(c) for c in columns
        if any(f.casefold() in str(c).casefold() for f in forbidden_fragments)
    ]
    if bad:
        raise AssertionError(f"Outcome-blind violation: {bad}")


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold().eq("true")


def experience_stage(prior_credits: object) -> str | None:
    if prior_credits is None or pd.isna(prior_credits):
        return None
    x = int(prior_credits)
    if x < 0:
        return None
    if x <= 4:
        return "novice"
    if x <= 14:
        return "established"
    return "veteran"


def add_credit_count(
    store: dict[tuple[str, str, int], int],
    *,
    role: str,
    person_id: str,
    year: int,
    count: int,
) -> None:
    key = (str(role), str(person_id), int(year))
    store[key] = store.get(key, 0) + int(count)


def build_credit_lookup(credit_year_counts: pd.DataFrame):
    """
    Return role/person -> (sorted years, cumulative unique-credit counts, same-year map).
    """
    lookup = {}
    if credit_year_counts.empty:
        return lookup
    for (role, pid), g in credit_year_counts.groupby(["role", "person_id"], sort=True):
        g = g.sort_values("credit_year")
        years = g["credit_year"].astype(int).tolist()
        counts = g["n_unique_movie_credits"].astype(int).tolist()
        cumulative = []
        total = 0
        same = {}
        for y, c in zip(years, counts):
            total += c
            cumulative.append(total)
            same[y] = c
        lookup[(str(role), str(pid))] = (years, cumulative, same)
    return lookup


def counts_before_and_same_year(lookup, role: str, person_id: str, release_year: int):
    key = (str(role), str(person_id))
    if key not in lookup:
        return None, None
    years, cumulative, same = lookup[key]
    y = int(release_year)
    idx = bisect.bisect_left(years, y)
    prior = cumulative[idx - 1] if idx > 0 else 0
    return int(prior), int(same.get(y, 0))
