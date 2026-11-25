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

FILES = {
    "title.crew.tsv.gz": "https://datasets.imdbws.com/title.crew.tsv.gz",
    "name.basics.tsv.gz": "https://datasets.imdbws.com/name.basics.tsv.gz",
}


def _download(filename: str, url: str) -> dict:
    dest = ROOT / "data" / "raw" / "imdb" / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "DMC-Thesis-Phase0B/0.4"})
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
    return {
        "filename": filename,
        "url": url,
        "retrieved_at_utc": retrieved_at,
        "http_last_modified": last_modified,
        "http_etag": headers.get("ETag"),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def main() -> None:
    basics = ROOT / "data" / "raw" / "imdb" / "title.basics.tsv.gz"
    akas = ROOT / "data" / "raw" / "imdb" / "title.akas.tsv.gz"
    for path in (basics, akas):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Complete Phase 0B v0.3 before downloading v0.4 crew/name snapshots."
            )

    manifests = {name: _download(name, url) for name, url in FILES.items()}
    manifest = {
        "source": "IMDb Non-Commercial Datasets",
        "phase": "0B_v0.4_crew_identity",
        "files": manifests,
        "paired_title_basics_sha256": sha256_file(basics),
        "paired_title_akas_sha256": sha256_file(akas),
        "license_note": "IMDb non-commercial dataset; retain and comply with IMDb licensing/attribution terms.",
        "snapshot_semantics": "IMDb public datasets are refreshed daily. Retained raw files and SHA-256 hashes define the exact crew/name evidence used by Phase 0B v0.4.",
        "method_note": "Director/writer fields are used only for external-ID identity resolution and are not outcome variables or model predictors at this stage.",
    }
    reports = ROOT / "reports" / "phase0b"
    reports.mkdir(parents=True, exist_ok=True)
    write_json_deterministic(manifest, reports / "imdb_crew_names_source_manifest.json")
    print("PASS — IMDb title.crew and name.basics snapshots downloaded and hashed.")
    for filename in FILES:
        item = manifests[filename]
        print(f"{filename}: {item['sha256']}")
    print("Crew/name evidence will be used for identity resolution only; target scores used: 0.")


if __name__ == "__main__":
    main()
