from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import json
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.reproducibility import sha256_file, write_json_deterministic

URL = "https://datasets.imdbws.com/title.akas.tsv.gz"


def main() -> None:
    basics = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    if not basics.is_file():
        raise FileNotFoundError(
            "Missing title.basics.tsv.gz. Keep the Phase 0B v0.1/v0.2 IMDb basics snapshot in data/raw/imdb/."
        )

    dest = ROOT / "data" / "raw" / "imdb" / "title.akas.tsv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    request = urllib.request.Request(URL, headers={"User-Agent": "DMC-Thesis-Phase0B/0.3"})
    retrieved_at = datetime.now(timezone.utc).isoformat()
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
        headers = dict(response.headers.items())
    tmp.replace(dest)

    last_modified = headers.get("Last-Modified")
    if last_modified:
        try:
            last_modified = parsedate_to_datetime(last_modified).astimezone(timezone.utc).isoformat()
        except Exception:
            pass

    basics_manifest_path = ROOT / "reports" / "phase0b" / "imdb_title_basics_source_manifest.json"
    basics_manifest = None
    if basics_manifest_path.is_file():
        try:
            basics_manifest = json.loads(basics_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            basics_manifest = None

    manifest = {
        "source": "IMDb Non-Commercial Datasets",
        "url": URL,
        "retrieved_at_utc": retrieved_at,
        "http_last_modified": last_modified,
        "http_etag": headers.get("ETag"),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "paired_title_basics_sha256": sha256_file(basics),
        "paired_title_basics_retrieved_at_utc": (
            basics_manifest.get("retrieved_at_utc") if isinstance(basics_manifest, dict) else None
        ),
        "license_note": "IMDb non-commercial dataset; retain and comply with IMDb licensing/attribution terms.",
        "snapshot_semantics": "IMDb public non-commercial datasets are refreshed daily; retained raw files and SHA-256 values define the exact Phase 0B snapshots used.",
        "important_scope_note": "AKA region=US is title-identity evidence only and is not treated as proof of a U.S. theatrical release.",
    }
    manifest_path = ROOT / "reports" / "phase0b" / "imdb_title_akas_source_manifest.json"
    write_json_deterministic(manifest, manifest_path)
    print("PASS — IMDb title.akas snapshot downloaded and hashed.")
    print(f"File: {dest}")
    print(f"SHA-256: {manifest['sha256']}")
    print("US-region AKA rows will be used for identity evidence only, not theatrical-scope decisions.")


if __name__ == "__main__":
    main()
