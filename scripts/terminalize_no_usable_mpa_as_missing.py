#!/usr/bin/env python3
"""
Terminalize untouched DMC MPA queue rows whose automated resolution_method is
NO_USABLE_RATING_FOUND as MISSING, without claiming they were manually checked
or explicitly UNRATED.

Designed for use with review_mpa_manual_queue_LOCAL_v4.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import pandas as pd


def clean_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    d = pd.read_csv(
        args.input,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )

    required = [
        "resolution_method",
        "manual_review_status",
        "manual_final_mpa_rating_raw",
        "manual_resolution_method",
        "manual_authoritative_source",
        "manual_review_notes",
        "manual_reviewed",
        "ready_for_final_merge",
        "final_merge_block_reason",
    ]
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    status = clean_series(d["manual_review_status"])
    final = clean_series(d["manual_final_mpa_rating_raw"])

    mask = (
        d["resolution_method"].eq("NO_USABLE_RATING_FOUND")
        & status.isin(["", "pending_manual_review"])
        & final.eq("")
    )

    n = int(mask.sum())

    d.loc[mask, "manual_final_mpa_rating_raw"] = "MISSING"

    if "manual_final_mpa_rating_normalized" in d.columns:
        d.loc[mask, "manual_final_mpa_rating_normalized"] = "missing"

    if "manual_final_display_group" in d.columns:
        d.loc[mask, "manual_final_display_group"] = "Missing"

    # Critical distinction: no claim of a human official-site lookup.
    d.loc[mask, "manual_review_status"] = "unresolved_after_automated_sources"
    d.loc[mask, "manual_resolution_method"] = (
        "dual_source_exhausted_no_usable_rating"
    )
    d.loc[mask, "manual_authoritative_source"] = (
        "tmdb_omdb_no_usable_rating"
    )

    note = (
        "TMDb and OMDb returned no usable MPA/MPAA certification. "
        "Terminalized as MISSING after automated-source exhaustion; "
        "this is not evidence that the film was explicitly Unrated."
    )

    existing = clean_series(d["manual_review_notes"])
    d.loc[mask, "manual_review_notes"] = [
        (old + " | " + note) if old else note
        for old in existing[mask]
    ]

    # It is terminal, but was not manually reviewed.
    d.loc[mask, "manual_reviewed"] = "FALSE"
    d.loc[mask, "ready_for_final_merge"] = "TRUE"
    d.loc[mask, "final_merge_block_reason"] = ""

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.resolve() == args.input.resolve():
        backup = args.input.with_name(
            args.input.stem + "_BEFORE_AUTOMATED_SOURCE_CLOSEOUT.csv"
        )
        shutil.copy2(args.input, backup)
        print(f"Backup: {backup}")

    d.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("PASS — automated-source-exhausted rows terminalized.")
    print(f"Rows changed: {n:,}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
