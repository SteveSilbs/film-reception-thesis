from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_hash_manifest(root: Path, manifest_path: Path) -> None:
    obj=json.loads(manifest_path.read_text(encoding="utf-8"))
    files=obj.get("files",{})
    if not files:
        raise RuntimeError(f"Empty hash manifest: {manifest_path}")
    for rel,meta in files.items():
        p=root/rel
        if not p.exists():
            raise FileNotFoundError(rel)
        expected=meta["sha256"] if isinstance(meta,dict) else meta
        if sha256_file(p)!=expected:
            raise AssertionError(f"Hash mismatch: {rel}")

def first_row(df: pd.DataFrame, **filters):
    g=df.copy()
    for k,v in filters.items():
        g=g[g[k]==v]
    if len(g)!=1:
        raise RuntimeError(f"Expected exactly one row for {filters}; found {len(g)}")
    return g.iloc[0]

def coef_row(df: pd.DataFrame, role: str, outcome: str, term: str):
    g=df[(df["role"]==role)&(df["outcome"]==outcome)&(df["term"]==term)]
    if len(g)!=1:
        raise RuntimeError(f"Expected one coefficient row for {role}/{outcome}/{term}; found {len(g)}")
    return g.iloc[0]

def effect_magnitude(sd: float, threshold: float=0.10) -> str:
    a=abs(float(sd))
    if a < threshold:
        return "small"
    if a < 0.20:
        return "modest"
    return "larger"

def sig_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().casefold() == "true"
