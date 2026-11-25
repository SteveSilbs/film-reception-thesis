from __future__ import annotations

import gzip
import hashlib
import io
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Iterable

import pandas as pd


class SourceHashMismatch(ValueError):
    """Raised when a pinned source file does not match its configured SHA-256."""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_sha256(path: str | Path, expected_sha256: str) -> str:
    """Compute and enforce a configured SHA-256 source pin."""
    if not expected_sha256 or len(expected_sha256) != 64:
        raise ValueError("A 64-character expected SHA-256 is required.")
    actual = sha256_file(path)
    if actual.casefold() != expected_sha256.casefold():
        raise SourceHashMismatch(
            f"SHA-256 mismatch for {Path(path)}: expected {expected_sha256}, observed {actual}"
        )
    return actual


def write_json_deterministic(payload, path: str | Path) -> Path:
    """Write stable UTF-8 JSON with sorted keys and a final newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def write_csv_deterministic(
    df: pd.DataFrame,
    path: str | Path,
    *,
    index: bool = False,
    float_format: str | None = "%.12g",
) -> Path:
    """Write stable plain CSV using Unix newlines and a locked pandas version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=index,
        lineterminator="\n",
        float_format=float_format,
        date_format="%Y-%m-%dT%H:%M:%S",
    )
    return path


def write_gzip_csv_deterministic(
    df: pd.DataFrame,
    path: str | Path,
    *,
    index: bool = False,
    float_format: str | None = "%.12g",
    compresslevel: int = 9,
) -> Path:
    """
    Write deterministic gzip CSV.

    The gzip mtime is forced to zero and the embedded original filename is blank,
    removing the two common sources of byte-level gzip drift across reruns.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_handle:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=compresslevel,
            mtime=0,
            fileobj=raw_handle,
        ) as gzip_handle:
            with io.TextIOWrapper(gzip_handle, encoding="utf-8", newline="") as text_handle:
                df.to_csv(
                    text_handle,
                    index=index,
                    lineterminator="\n",
                    float_format=float_format,
                    date_format="%Y-%m-%dT%H:%M:%S",
                )
    return path


def require_pyarrow(expected_version: str | None = None):
    """Import the required Parquet engine and optionally enforce its locked version."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Phase 0 requires pyarrow for its canonical Parquet artifact. "
            "Install the exact environment from requirements-lock.txt."
        ) from exc

    if expected_version and pa.__version__ != expected_version:
        raise RuntimeError(
            f"pyarrow version mismatch: expected {expected_version}, observed {pa.__version__}"
        )
    return pa, pq


def write_parquet_deterministic(
    df: pd.DataFrame,
    path: str | Path,
    *,
    pyarrow_version: str | None = None,
) -> Path:
    """Write the canonical typed Parquet artifact using fixed writer parameters."""
    pa, pq = require_pyarrow(pyarrow_version)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        path,
        compression="NONE",
        use_dictionary=False,
        write_statistics=True,
        version="2.6",
        data_page_version="1.0",
        row_group_size=10_000,
        # Parquet 2.6 natively supports nanosecond timestamps. Do not coerce
        # to microseconds; preserving pandas datetime64[ns] makes round-trips
        # type-stable across the locked environment.
        coerce_timestamps=None,
        allow_truncated_timestamps=False,
        use_deprecated_int96_timestamps=False,
    )
    return path


def build_file_hash_records(
    paths: Iterable[str | Path],
    *,
    relative_to: str | Path | None = None,
) -> list[dict]:
    """Return stable SHA-256/size records for existing files, sorted by path."""
    root = Path(relative_to).resolve() if relative_to is not None else None
    records = []
    for item in sorted((Path(p).resolve() for p in paths), key=lambda p: p.as_posix()):
        if not item.is_file():
            raise FileNotFoundError(item)
        display_path = item.relative_to(root).as_posix() if root and item.is_relative_to(root) else item.name
        records.append(
            {
                "path": display_path,
                "bytes": item.stat().st_size,
                "sha256": sha256_file(item),
            }
        )
    return records


def write_output_hash_manifest(
    paths: Iterable[str | Path],
    manifest_path: str | Path,
    *,
    relative_to: str | Path | None = None,
) -> Path:
    """Hash all listed outputs. The hash manifest intentionally excludes itself."""
    manifest_path = Path(manifest_path)
    resolved_manifest = manifest_path.resolve()
    cleaned = [Path(p) for p in paths if Path(p).resolve() != resolved_manifest]
    payload = {
        "algorithm": "sha256",
        "self_hash_included": False,
        "files": build_file_hash_records(cleaned, relative_to=relative_to),
    }
    return write_json_deterministic(payload, manifest_path)


def capture_environment(package_names: Iterable[str]) -> dict:
    """Capture the interpreter/platform and exact installed versions used for execution."""
    packages = {}
    for name in sorted(set(package_names)):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }


def verify_output_hash_manifest(
    manifest_path: str | Path,
    *,
    relative_to: str | Path,
) -> None:
    """Recompute every hash in a Phase 0 integrity manifest and fail on any drift."""
    manifest_path = Path(manifest_path)
    root = Path(relative_to)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("algorithm") != "sha256":
        raise ValueError("Unsupported output-hash algorithm")
    for record in payload.get("files", []):
        path = root / record["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        observed_hash = sha256_file(path)
        observed_size = path.stat().st_size
        if observed_hash != record["sha256"] or observed_size != record["bytes"]:
            raise ValueError(
                f"Output integrity mismatch for {record['path']}: "
                f"expected sha256={record['sha256']} bytes={record['bytes']}; "
                f"observed sha256={observed_hash} bytes={observed_size}"
            )


def resolved_environment_lines() -> list[str]:
    """Return a deterministic full installed-distribution freeze for archival provenance."""
    pairs = []
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        version = dist.version
        if name and version:
            pairs.append((name.casefold(), name, version))
    return [f"{name}=={version}" for _, name, version in sorted(set(pairs))]


def write_resolved_environment_freeze(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(resolved_environment_lines()) + "\n", encoding="utf-8", newline="\n")
    return path
