from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5k import (
    FIRST_SHOW_NUMBER,
    LAST_SHOW_NUMBER,
    academy_url_for_show,
    parse_academy_acting_html,
    validate_academy_html,
)
from dmc_thesis.reproducibility import write_csv_deterministic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch official Academy Awards Database HTML snapshots for Phase 5K v0.1.")
    p.add_argument("--first-show", type=int, default=FIRST_SHOW_NUMBER)
    p.add_argument("--last-show", type=int, default=LAST_SHOW_NUMBER)
    p.add_argument("--force", action="store_true", help="Redownload existing raw HTML files.")
    p.add_argument("--sleep", type=float, default=0.15, help="Delay between network requests in seconds.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
    pcfg = cfg["phase5k"]["oscar_acting_event_design_freeze_v01"]
    raw_dir = ROOT / pcfg["academy_raw_html_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / pcfg["academy_source_manifest"]

    if args.first_show < FIRST_SHOW_NUMBER or args.last_show > LAST_SHOW_NUMBER or args.first_show > args.last_show:
        raise ValueError(f"Phase 5K show range must be within {FIRST_SHOW_NUMBER}..{LAST_SHOW_NUMBER}")

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; DMC-Film-Reception-Thesis/1.0; academic reproducibility fetch)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })

    records = []
    network_fetches = 0
    for show in range(args.first_show, args.last_show + 1):
        for page_kind, winners_only in (("all", False), ("winners", True)):
            path = raw_dir / f"show_{show:03d}_{page_kind}.html"
            url = academy_url_for_show(show, winners_only=winners_only)
            if path.is_file() and not args.force:
                html = path.read_text(encoding="utf-8", errors="replace")
                validate_academy_html(html)
            else:
                resp = session.get(url, timeout=60)
                resp.raise_for_status()
                html = resp.text
                validate_academy_html(html)
                # Parse immediately as an additional required-markup guard before persisting.
                parsed = parse_academy_acting_html(html, source_show_number=show, page_kind=page_kind)
                if parsed.empty:
                    raise ValueError(f"Academy show {show} {page_kind} parsed to zero acting records")
                path.write_text(html, encoding="utf-8", newline="\n")
                network_fetches += 1
                if args.sleep > 0:
                    time.sleep(args.sleep)
            raw = path.read_bytes()
            records.append({
                "show_number": show,
                "page_kind": page_kind,
                "relative_path": path.relative_to(ROOT).as_posix(),
                "source_url": url,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            })

    manifest = pd.DataFrame(records).sort_values(["show_number", "page_kind"], kind="stable").reset_index(drop=True)
    write_csv_deterministic(manifest, manifest_path)
    print("PASS — Phase 5K v0.1 official Academy acting-record source snapshot complete.")
    print(f"Award shows captured: {args.first_show}–{args.last_show}")
    print(f"HTML pages in snapshot: {len(manifest)}")
    print(f"Network pages fetched this run: {network_fetches}")
    print(f"Source manifest: {manifest_path.relative_to(ROOT).as_posix()}")
    print("RT critic/audience outcomes accessed: NO")


if __name__ == "__main__":
    main()
