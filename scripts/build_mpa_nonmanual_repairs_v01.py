#!/usr/bin/env python3
"""
Build a controlled override file for NONMANUAL rows in the v02 MPA-enriched
master whose final automated value is not a recognized MPA/MPAA theatrical
classification (e.g. TV-MA, TV-14, AO, 13+, APPROVED).

Policy:
1) Preserve any existing evidence-based override rows already present in the
   override CSV (for example a manually researched historical correction).
2) Exclude all IMDb IDs already handled by the 960-row manual closeout.
3) For newly discovered invalid nonmanual rows:
   - If TMDb has a unique U.S. THEATRICAL certification and that certification
     is a recognized MPA/MPAA label, use that classification.
   - Otherwise terminalize the MPA rating as MISSING. Do NOT convert a TV/content
     rating into an MPA rating, do NOT use non-theatrical TMDb certifications,
     and do NOT infer UNRATED from absence of evidence.
4) Write a QA ledger showing exactly why each override was chosen.

This script does NOT modify the frozen v02 master.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import pandas as pd


DEFAULT_MASTER = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v02_mpa_enriched.parquet"
)
DEFAULT_CLOSEOUT = Path(
    "reports/mpa_enrichment/mpa_enrichment_v01_manual_adjudications_FINAL.csv"
)
DEFAULT_OVERRIDES = Path(
    "reports/mpa_enrichment/mpa_enrichment_v03_nonmanual_overrides.csv"
)
DEFAULT_QA = Path(
    "reports/mpa_enrichment/mpa_enrichment_v03_nonmanual_override_qa.csv"
)

CLASSIFIED = {"G", "M", "M/PG", "GP", "PG", "PG-13", "R", "X", "NC-17"}
EXPLICIT_UNRATED = {"UNRATED"}
VALID_RAW = CLASSIFIED | EXPLICIT_UNRATED
TV_OR_NONMPA_EXAMPLES = {
    "TV-G", "TV-PG", "TV-Y", "TV-Y7", "TV-14", "TV-MA",
    "TVG", "TVPG", "TVY", "TVY7", "TV14", "TVMA",
    "AO", "13+", "APPROVED",
}


def clean(v) -> str:
    if v is None or pd.isna(v):
        return ""
    return str(v).strip()


def norm(v) -> str:
    s = clean(v).upper()
    aliases = {
        "PG13": "PG-13",
        "PG 13": "PG-13",
        "NC17": "NC-17",
        "NC 17": "NC-17",
        "NOT RATED": "UNRATED",
        "NOT-RATED": "UNRATED",
        "NR": "UNRATED",
    }
    return aliases.get(s, s)


def first_existing(df: pd.DataFrame, names: list[str]) -> str | None:
    for n in names:
        if n in df.columns:
            return n
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    ap.add_argument("--closeout", type=Path, default=DEFAULT_CLOSEOUT)
    ap.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    ap.add_argument("--qa", type=Path, default=DEFAULT_QA)
    args = ap.parse_args()

    if not args.master.exists():
        raise FileNotFoundError(args.master)
    if not args.closeout.exists():
        raise FileNotFoundError(args.closeout)

    m = pd.read_parquet(args.master)
    c = pd.read_csv(args.closeout, dtype=str, keep_default_na=False, low_memory=False)

    required_master = ["imdb_id", "mpa_rating_raw_enriched"]
    missing = [x for x in required_master if x not in m.columns]
    if missing:
        raise ValueError(f"v02 master missing required columns: {missing}")
    if "imdb_id" not in c.columns:
        raise ValueError("Closeout CSV missing imdb_id.")

    m["imdb_id"] = m["imdb_id"].map(clean)
    c["imdb_id"] = c["imdb_id"].map(clean)

    if len(m) != 13180:
        raise ValueError(f"Expected 13,180 master rows; found {len(m):,}.")
    if m["imdb_id"].duplicated().any():
        raise ValueError("Duplicate IMDb IDs in master.")
    if c["imdb_id"].duplicated().any():
        raise ValueError("Duplicate IMDb IDs in closeout.")

    manual_ids = set(c["imdb_id"])

    tmdb_status_col = first_existing(
        m,
        ["mpa_enrichment_tmdb_status", "tmdb_status"],
    )
    tmdb_rating_col = first_existing(
        m,
        ["mpa_enrichment_tmdb_candidate_rating", "tmdb_candidate_rating"],
    )
    omdb_status_col = first_existing(
        m,
        ["mpa_enrichment_omdb_status", "omdb_status"],
    )
    omdb_rating_col = first_existing(
        m,
        ["mpa_enrichment_omdb_candidate_rating", "omdb_candidate_rating"],
    )
    title_col = first_existing(
        m,
        ["master_title", "title", "movie_title", "name"],
    )
    year_col = first_existing(
        m,
        ["master_release_year", "release_year", "year"],
    )

    if tmdb_status_col is None or tmdb_rating_col is None:
        raise ValueError(
            "Could not find TMDb evidence columns in v02 master. Expected "
            "mpa_enrichment_tmdb_status and mpa_enrichment_tmdb_candidate_rating."
        )

    raw = m["mpa_rating_raw_enriched"].map(norm)

    # The finalizer accepts valid MPA/MPAA values or true missing.
    invalid_mask = (
        ~m["imdb_id"].isin(manual_ids)
        & raw.ne("")
        & ~raw.isin(VALID_RAW)
    )

    bad = m.loc[invalid_mask].copy()
    bad["_original_invalid_raw"] = bad["mpa_rating_raw_enriched"].map(clean)
    bad["_tmdb_status"] = bad[tmdb_status_col].map(clean)
    bad["_tmdb_candidate"] = bad[tmdb_rating_col].map(norm)
    bad["_omdb_status"] = bad[omdb_status_col].map(clean) if omdb_status_col else ""
    bad["_omdb_candidate"] = bad[omdb_rating_col].map(clean) if omdb_rating_col else ""

    # Load and preserve any explicit override rows the user has already created.
    override_cols = ["imdb_id", "final_rating_raw", "override_source", "override_notes"]
    if args.overrides.exists():
        existing = pd.read_csv(
            args.overrides,
            dtype=str,
            keep_default_na=False,
            low_memory=False,
        )
        missing = [x for x in override_cols if x not in existing.columns]
        if missing:
            raise ValueError(f"Existing override CSV missing columns: {missing}")
        existing = existing[override_cols].copy()
        existing["imdb_id"] = existing["imdb_id"].map(clean)
        if existing["imdb_id"].duplicated().any():
            raise ValueError("Existing override CSV contains duplicate IMDb IDs.")
    else:
        existing = pd.DataFrame(columns=override_cols)

    existing_ids = set(existing["imdb_id"])
    new_bad = bad.loc[~bad["imdb_id"].isin(existing_ids)].copy()

    new_rows = []
    qa_rows = []

    for _, r in new_bad.iterrows():
        imdb_id = clean(r["imdb_id"])
        original = clean(r["_original_invalid_raw"])
        t_status = clean(r["_tmdb_status"])
        t_rating = norm(r["_tmdb_candidate"])
        o_status = clean(r["_omdb_status"])
        o_rating = clean(r["_omdb_candidate"])

        safe_tmdb_theatrical = (
            t_status == "TMDB_US_THEATRICAL_UNIQUE"
            and t_rating in VALID_RAW
        )

        if safe_tmdb_theatrical:
            final = t_rating
            source = "tmdb_us_theatrical_unique_nonmanual_repair"
            decision = "USE_TMDB_US_THEATRICAL_UNIQUE"
            note = (
                f"v02 carried non-MPA value {original!r} from automated enrichment. "
                f"Exact-IMDb-linked TMDb evidence contains one unique U.S. theatrical "
                f"certification {t_rating!r}; replaced invalid value with that "
                f"historical MPA/MPAA classification."
            )
        else:
            final = "MISSING"
            source = "automated_source_exhaustion_nonmanual_repair"
            decision = "TERMINALIZE_MISSING"
            note = (
                f"v02 carried non-MPA value {original!r}. "
                f"TMDb status={t_status or '<blank>'}; "
                f"TMDb candidate={t_rating or '<blank>'}; "
                f"OMDb status={o_status or '<blank>'}; "
                f"OMDb candidate={o_rating or '<blank>'}. "
                "No unique recognized U.S. theatrical MPA/MPAA certification was "
                "available from the retained automated evidence, so the canonical "
                "MPA rating is terminalized as MISSING. This is not evidence of "
                "explicit UNRATED status."
            )

        new_rows.append(
            {
                "imdb_id": imdb_id,
                "final_rating_raw": final,
                "override_source": source,
                "override_notes": note,
            }
        )

        qa_rows.append(
            {
                "imdb_id": imdb_id,
                "title": clean(r[title_col]) if title_col else "",
                "release_year": clean(r[year_col]) if year_col else "",
                "v02_invalid_raw": original,
                "v02_final_source": clean(r.get("mpa_rating_final_source", "")),
                "v02_confidence": clean(r.get("mpa_rating_confidence", "")),
                "tmdb_status": t_status,
                "tmdb_candidate_rating": t_rating,
                "omdb_status": o_status,
                "omdb_candidate_rating": o_rating,
                "repair_decision": decision,
                "final_rating_raw": final,
                "override_source": source,
                "override_notes": note,
            }
        )

    new_df = pd.DataFrame(new_rows, columns=override_cols)
    combined = pd.concat([existing, new_df], ignore_index=True)

    if combined["imdb_id"].duplicated().any():
        dupes = combined.loc[
            combined["imdb_id"].duplicated(keep=False), "imdb_id"
        ].tolist()
        raise ValueError(f"Combined override file has duplicate IMDb IDs: {dupes[:20]}")

    # Validate output values.
    allowed_override = VALID_RAW | {"MISSING"}
    invalid_out = ~combined["final_rating_raw"].map(norm).isin(allowed_override)
    if invalid_out.any():
        raise ValueError(
            "Override output contains invalid final values:\n"
            + combined.loc[invalid_out].to_string(index=False)
        )

    args.overrides.parent.mkdir(parents=True, exist_ok=True)
    args.qa.parent.mkdir(parents=True, exist_ok=True)

    # Preserve a backup of an existing override file before replacing it.
    if args.overrides.exists():
        backup = args.overrides.with_name(
            args.overrides.stem + "_BEFORE_NONMANUAL_REPAIR.csv"
        )
        shutil.copy2(args.overrides, backup)
        print(f"Backup of prior overrides: {backup}")

    combined.to_csv(args.overrides, index=False, encoding="utf-8-sig")

    qa = pd.DataFrame(qa_rows)
    qa.to_csv(args.qa, index=False, encoding="utf-8-sig")

    print()
    print("PASS — nonmanual invalid MPA values converted to controlled overrides.")
    print(f"Invalid nonmanual rows found in v02: {len(bad):,}")
    print(f"Already covered by existing overrides: {len(bad) - len(new_bad):,}")
    print(f"New override rows added: {len(new_df):,}")
    print(f"Total override rows now: {len(combined):,}")

    if len(new_df):
        counts = new_df["final_rating_raw"].map(norm).value_counts(dropna=False)
        print()
        print("New final-rating decisions:")
        print(counts.to_string())

    if len(qa):
        decisions = qa["repair_decision"].value_counts()
        print()
        print("Repair decision counts:")
        print(decisions.to_string())

    print()
    print(f"Override file: {args.overrides}")
    print(f"QA ledger:     {args.qa}")
    print()
    print("Next: rerun finalize_mpa_enrichment_v03_1.py using this override file.")


if __name__ == "__main__":
    main()
