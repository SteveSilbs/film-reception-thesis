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

URL = "https://datasets.imdbws.com/title.principals.tsv.gz"
FILENAME = "title.principals.tsv.gz"


def main() -> None:
    names = ROOT / "data" / "raw" / "imdb" / "name.basics.tsv.gz"
    crew = ROOT / "data" / "raw" / "imdb" / "title.crew.tsv.gz"
    basics = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    for path in (names, crew, basics):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Complete Phase 0B v0.4 before downloading v0.5 principals."
            )

    dest = ROOT / "data" / "raw" / "imdb" / FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "DMC-Thesis-Phase0B/0.5"})
    retrieved_at = datetime.now(timezone.utc).isoformat()
    with urllib.request.urlopen(request, timeout=180) as response, tmp.open("wb") as handle:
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
        "phase": "0B_v0.5_cast_context",
        "file": {
            "filename": FILENAME,
            "url": URL,
            "retrieved_at_utc": retrieved_at,
            "http_last_modified": last_modified,
            "http_etag": headers.get("ETag"),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        },
        "paired_name_basics_sha256": sha256_file(names),
        "paired_title_crew_sha256": sha256_file(crew),
        "paired_title_basics_sha256": sha256_file(basics),
        "license_note": "IMDb non-commercial dataset; retain and comply with IMDb licensing/attribution terms.",
        "snapshot_semantics": "IMDb public datasets are dynamic. The retained raw file and SHA-256 hash define the exact principal-credit context used by Phase 0B v0.5.",
        "method_note": "The pinned Rotten Tomatoes movie source has no cast field. IMDb principal cast is reviewer context only and is never automatic cross-source match evidence.",
    }
    reports = ROOT / "reports" / "phase0b"
    reports.mkdir(parents=True, exist_ok=True)
    write_json_deterministic(manifest, reports / "imdb_title_principals_source_manifest_v05.json")
    print("PASS — IMDb title.principals snapshot downloaded and hashed.")
    print(f"File: {dest}")
    print(f"SHA-256: {manifest['file']['sha256']}")
    print("IMDb cast/principal names will be reviewer context only; target scores used: 0.")


if __name__ == "__main__":
    main()
