from __future__ import annotations

import hashlib
import json
from pathlib import Path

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


def trigger_rows(weight_diagnostics: pd.DataFrame, threshold: float) -> pd.DataFrame:
    x = weight_diagnostics.copy()
    x["den_prediction_clip_share"] = pd.to_numeric(
        x["den_prediction_clip_share"], errors="raise"
    )
    x["triggered_bounded_model_sensitivity"] = (
        x["den_prediction_clip_share"] > float(threshold)
    )
    return x


def matched_target_support(target: pd.DataFrame) -> pd.DataFrame:
    flag = target["v12_primary_target_row"].astype(str).str.casefold().eq("true")
    rows = []
    for role in ["actor", "director", "writer"]:
        g = target[(target["role"] == role) & flag].copy()
        rows.append({
            "role": role,
            "target_rows": int(len(g)),
            "target_creators": int(g["person_id"].nunique()),
            "target_unique_films": int(g["film_key"].nunique()),
            "novice_rows": int((g["experience_stage"] == "novice").sum()),
            "established_rows": int((g["experience_stage"] == "established").sum()),
            "veteran_rows": int((g["experience_stage"] == "veteran").sum()),
        })
    return pd.DataFrame(rows)
