from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.reproducibility import sha256_file, write_json_deterministic

URL = "https://datasets.imdbws.com/title.basics.tsv.gz"


def main() -> None:
    dest = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    request = urllib.request.Request(URL, headers={"User-Agent": "DMC-Thesis-Phase0B/1.0"})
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

    manifest = {
        "source": "IMDb Non-Commercial Datasets",
        "url": URL,
        "retrieved_at_utc": retrieved_at,
        "http_last_modified": last_modified,
        "http_etag": headers.get("ETag"),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "license_note": "IMDb non-commercial dataset; retain and comply with IMDb licensing/attribution terms.",
        "snapshot_semantics": "IMDb public datasets are refreshed daily; this local file and hash define the Phase 0B snapshot used.",
    }
    manifest_path = ROOT / "reports" / "phase0b" / "imdb_title_basics_source_manifest.json"
    write_json_deterministic(manifest, manifest_path)
    print("PASS — IMDb title.basics snapshot downloaded and hashed.")
    print(f"File: {dest}")
    print(f"SHA-256: {manifest['sha256']}")


if __name__ == "__main__":
    main()
