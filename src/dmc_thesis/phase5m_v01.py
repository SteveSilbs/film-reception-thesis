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


def locate_unique_source(root: Path, candidates: Iterable[str], exact_name: str) -> Path:
    for rel in candidates:
        p = root / rel
        if p.exists():
            return p

    data_root = root / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"Repository has no data directory; cannot locate {exact_name}")

    found = sorted(
        p for p in data_root.rglob("*")
        if p.is_file() and p.name.casefold() in {
            exact_name.casefold(),
            exact_name.replace(".gz", "").casefold(),
        }
    )
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError(
            f"Could not locate {exact_name}. Add its local path to the Phase 5M config."
        )
    raise RuntimeError(
        f"Multiple unconfigured candidates found for {exact_name}; fail-closed rather than guessing: "
        + "; ".join(str(p.relative_to(root)) for p in found[:20])
    )


def assert_outcome_blind_columns(columns: Iterable[str], forbidden_fragments: Iterable[str]) -> None:
    bad = []
    for col in columns:
        low = str(col).casefold()
        if any(f.casefold() in low for f in forbidden_fragments):
            bad.append(str(col))
    if bad:
        raise AssertionError(f"Outcome-blind violation: forbidden columns present: {bad}")


def career_stage(true_career_age_years: object) -> str | None:
    if true_career_age_years is None or pd.isna(true_career_age_years):
        return None
    x = float(true_career_age_years)
    if x < 0:
        return None
    if x <= 9:
        return "early"
    if x <= 19:
        return "middle"
    return "late"


def observed_career_stage(observed_career_age_years: object) -> str | None:
    return career_stage(observed_career_age_years)


def debut_group(
    debut_age: object,
    *,
    early_max: int = 25,
    typical_min: int = 26,
    typical_max: int = 34,
    late_min: int = 35,
) -> str | None:
    if debut_age is None or pd.isna(debut_age):
        return None
    a = float(debut_age)
    if a < 0 or a > 100:
        return None
    if a <= early_max:
        return "early_entrant"
    if typical_min <= a <= typical_max:
        return "typical_entrant"
    if a >= late_min:
        return "late_starter"
    return None


def update_min_and_count(
    mins: dict[str, int],
    counts: dict[str, int],
    rows: pd.DataFrame,
    *,
    person_col: str,
    year_col: str,
) -> None:
    if rows.empty:
        return
    g = rows.groupby(person_col)[year_col].agg(["min", "count"])
    for pid, r in g.iterrows():
        y = int(r["min"])
        c = int(r["count"])
        if pid not in mins or y < mins[pid]:
            mins[pid] = y
        counts[pid] = counts.get(pid, 0) + c
