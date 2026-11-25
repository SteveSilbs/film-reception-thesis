from __future__ import annotations

import hashlib
import json
import re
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


def assert_outcome_blind_columns(
    columns: Iterable[str],
    forbidden_fragments: Iterable[str],
) -> None:
    bad = [
        str(c) for c in columns
        if any(f.casefold() in str(c).casefold() for f in forbidden_fragments)
    ]
    if bad:
        raise AssertionError(f"Outcome-blind violation: {bad}")


def normalize_title(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).casefold().strip()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_film_mapping(
    bridge: pd.DataFrame,
    master: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One mapping row per unique film_key. Prefer exact film_key == imdb_id.
    Fallback to unique normalized title + release_year only.
    """
    b = (
        bridge[["film_key", "film_title", "release_year"]]
        .drop_duplicates()
        .copy()
    )
    if b.groupby("film_key")["release_year"].nunique().gt(1).any():
        raise RuntimeError("A film_key has multiple release years in the bridge.")

    m = master[["imdb_id", "title", "release_year"]].drop_duplicates().copy()
    if m["imdb_id"].duplicated().any():
        raise RuntimeError("Canonical master has duplicate imdb_id rows.")

    b["film_key_str"] = b["film_key"].astype(str).str.strip()
    m["imdb_id_str"] = m["imdb_id"].astype(str).str.strip()

    direct_ids = set(m["imdb_id_str"])
    b["mapped_imdb_id"] = b["film_key_str"].where(
        b["film_key_str"].isin(direct_ids)
    )
    b["mapping_method"] = np.where(
        b["mapped_imdb_id"].notna(), "direct_film_key_equals_imdb_id", ""
    )

    b["title_norm"] = b["film_title"].map(normalize_title)
    b["release_year_int"] = pd.to_numeric(
        b["release_year"], errors="coerce"
    ).astype("Int64")
    m["title_norm"] = m["title"].map(normalize_title)
    m["release_year_int"] = pd.to_numeric(
        m["release_year"], errors="coerce"
    ).astype("Int64")

    # Only unique master title-year keys are eligible fallbacks.
    key_counts = (
        m.groupby(["title_norm", "release_year_int"], dropna=False)
        ["imdb_id_str"].nunique()
    )
    unique_keys = key_counts[key_counts.eq(1)].reset_index()[
        ["title_norm", "release_year_int"]
    ]
    mu = m.merge(
        unique_keys,
        on=["title_norm", "release_year_int"],
        how="inner",
    )[["title_norm", "release_year_int", "imdb_id_str"]].drop_duplicates()

    missing = b["mapped_imdb_id"].isna()
    if missing.any():
        fb = b.loc[
            missing, ["film_key", "title_norm", "release_year_int"]
        ].merge(
            mu,
            on=["title_norm", "release_year_int"],
            how="left",
            validate="many_to_one",
        )
        fmap = fb.set_index("film_key")["imdb_id_str"]
        b.loc[missing, "mapped_imdb_id"] = b.loc[
            missing, "film_key"
        ].map(fmap)
        b.loc[
            missing & b["mapped_imdb_id"].notna(), "mapping_method"
        ] = "unique_normalized_title_year_fallback"

    b["mapped"] = b["mapped_imdb_id"].notna()
    if (
        b.loc[b["mapped"]]
        .groupby("film_key")["mapped_imdb_id"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise RuntimeError("A film_key maps to multiple imdb_ids.")

    audit = b[
        [
            "film_key", "film_title", "release_year",
            "mapped_imdb_id", "mapping_method", "mapped",
        ]
    ].copy()
    return audit, m


def freeze_top_distributors(
    film_rows: pd.DataFrame,
    *,
    distributor_col: str,
    top_n: int,
    missing_level: str,
) -> list[str]:
    d = film_rows[["mapped_imdb_id", distributor_col]].drop_duplicates().copy()
    d[distributor_col] = d[distributor_col].astype("string")
    nonmissing = d[d[distributor_col].notna()].copy()
    counts = (
        nonmissing.groupby(distributor_col)["mapped_imdb_id"]
        .nunique()
        .sort_values(ascending=False)
    )
    return [str(v) for v in counts.head(int(top_n)).index.tolist()]


def complete_case_flag(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df[cols].notna().all(axis=1)


def creator_novice_established_overlap(
    df: pd.DataFrame,
    *,
    flag_col: str,
) -> pd.DataFrame:
    g = df[df[flag_col]].copy()
    counts = (
        g.groupby(["person_id", "role", "experience_stage"])
        ["film_key"].nunique()
        .unstack(fill_value=0)
        .reset_index()
    )
    for c in ["novice", "established", "veteran"]:
        if c not in counts.columns:
            counts[c] = 0
    counts["has_novice_and_established"] = (
        counts["novice"].gt(0) & counts["established"].gt(0)
    )
    return counts
