from __future__ import annotations
import hashlib, json
from pathlib import Path

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_manifest(root: Path, manifest: Path):
    obj=json.loads(manifest.read_text(encoding="utf-8"))
    rows=[]
    for rel, meta in obj["files"].items():
        p=root/rel
        if not p.exists():
            raise FileNotFoundError(rel)
        exp=meta["sha256"] if isinstance(meta,dict) else meta
        act=sha256_file(p)
        if act!=exp:
            raise AssertionError(f"Hash mismatch: {rel}")
        rows.append((rel,act,p.stat().st_size))
    return rows
