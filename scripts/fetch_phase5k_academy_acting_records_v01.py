from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.config import load_project_config
from dmc_thesis.reproducibility import sha256_file, write_csv_deterministic

BASE_URL = "https://awardsdatabase.oscars.org/search/getresults"
HOME_URL = "https://awardsdatabase.oscars.org/"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/152.0.0.0 Safari/537.36"
)


def _assert_valid_academy_results(html_text: str, *, show: int, page_kind: str, source_url: str) -> None:
    """Reject HTTP-200 fallback/error pages before they enter the source manifest."""
    low = html_text.casefold()
    if "browser unsupported" in low:
        raise RuntimeError(
            f"Academy returned Browser Unsupported for show={show}, page_kind={page_kind}: {source_url}"
        )
    if "access denied" in low or "captcha" in low:
        raise RuntimeError(
            f"Academy returned an access/challenge page for show={show}, page_kind={page_kind}: {source_url}"
        )

    # Every Academy ceremony page should identify the requested ceremony and contain acting results.
    show_re = re.compile(rf"\b\d{{4}}(?:/\d{{2,4}})?\s*\({show}(?:st|nd|rd|th)\)", re.I)
    if show_re.search(html_text) is None:
        raise RuntimeError(
            f"Academy response does not contain ceremony {show} results for page_kind={page_kind}: {source_url}"
        )

    upper = html_text.upper()
    if "ACTOR" not in upper and "ACTRESS" not in upper:
        raise RuntimeError(
            f"Academy response contains no acting-category text for show={show}, page_kind={page_kind}: {source_url}"
        )


def main() -> None:
    cfg = load_project_config(ROOT / "config" / "project.yaml")["phase5k"]["oscar_event_design_freeze_v01"]
    academy_cfg = cfg["academy_source"]
    raw_root = ROOT / academy_cfg["raw_html_dir"]
    manifest_rel = academy_cfg.get("source_page_manifest") or academy_cfg.get("source_manifest")
    if not manifest_rel:
        # Compatibility with the initial Phase 5K v0.1 package.
        manifest_rel = "reports/phase5k/phase5k_v01_academy_source_manifest.csv"
    manifest_path = ROOT / manifest_rel
    raw_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    show_min = int(academy_cfg["award_show_number_min"])
    show_max = int(academy_cfg["award_show_number_max"])
    pause = float(academy_cfg.get("request_pause_seconds", 0.20))
    timeout = float(academy_cfg.get("request_timeout_seconds", 60))

    rows = []
    session = requests.Session()
    session.headers.update({
        "User-Agent": BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": HOME_URL,
        "Upgrade-Insecure-Requests": "1",
    })

    # Establish the same basic session/cookie state as an ordinary browser visit.
    warmup = session.get(HOME_URL, timeout=timeout)
    warmup.raise_for_status()
    if "browser unsupported" in warmup.text.casefold():
        raise RuntimeError("Academy home page returned Browser Unsupported even with browser-compatible headers")

    for show in range(show_min, show_max + 1):
        for page_kind in ("all", "winners"):
            query = {
                "Sort": "3-Award Category-Chron",
                "AwardShowNumberFrom": show,
                "AwardShowNumberTo": 0,
                "Search": 30,
            }
            if page_kind == "winners":
                query["IsWinnersOnly"] = True

            query_json = json.dumps(query, separators=(",", ":"))
            response = session.get(BASE_URL, params={"query": query_json}, timeout=timeout)
            response.raise_for_status()

            # Validate content before writing/hashing it. Academy can return error/fallback HTML with HTTP 200.
            _assert_valid_academy_results(
                response.text,
                show=show,
                page_kind=page_kind,
                source_url=response.url,
            )

            filename = f"academy_show_{show:03d}_{page_kind}.html"
            path = raw_root / filename
            path.write_bytes(response.content)
            rows.append({
                "academy_show_number": show,
                "page_kind": page_kind,
                "relative_path": filename,
                "source_url": response.url,
                "http_status": int(response.status_code),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            })

            if pause > 0:
                time.sleep(pause)

    manifest = pd.DataFrame(rows).sort_values(["academy_show_number", "page_kind"], kind="stable")
    write_csv_deterministic(manifest, manifest_path)

    print("PASS — Phase 5K v0.1 official Academy source pages fetched, validated, and hash-manifested.")
    print(f"Award shows fetched: {show_min}–{show_max}")
    print(f"HTML pages: {len(manifest):,} ({show_max-show_min+1} shows × all/winners)")
    print(f"Raw HTML directory: {raw_root.relative_to(ROOT)}")
    print(f"Source-page manifest: {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
