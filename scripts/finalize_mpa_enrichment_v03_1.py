#!/usr/bin/env python3
"""
Finalize DMC MPA/MPAA enrichment by merging the completed 960-row adjudication
closeout into the 13,180-row v02 enriched master.

Key guarantees:
- Never overwrites the v01 or v02 source files.
- Requires all 960 adjudication rows to be terminal and merge-ready.
- Preserves original and automated enrichment evidence.
- Writes unresolved cases as true missing raw ratings, not "UNRATED".
- Preserves explicit UNRATED as a distinct substantive status.
- Rejects TV ratings and other non-MPA values in the final canonical field.
- Verifies row count and IMDb-ID uniqueness.
- Writes audit, summary, and SHA-256 hash reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


VERSION = "v0.3.1-final-mpa-freeze-explicit-nonmanual-overrides"

DEFAULT_MASTER = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v02_mpa_enriched.parquet"
)
DEFAULT_CLOSEOUT = Path(
    "reports/mpa_enrichment/mpa_enrichment_v01_manual_adjudications_working_CLOSEOUT.csv"
)
DEFAULT_OUTPUT = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet"
)
DEFAULT_REPORT_DIR = Path("reports/mpa_enrichment_final")
DEFAULT_NONMANUAL_OVERRIDES = Path(
    "reports/mpa_enrichment/mpa_enrichment_v03_nonmanual_overrides.csv"
)

CLASSIFIED = {"G", "M", "M/PG", "GP", "PG", "PG-13", "R", "X", "NC-17"}
EXPLICIT_UNRATED = {"UNRATED"}
TERMINAL_MISSING = {"MISSING"}

TERMINAL_STATUSES = {
    "resolved",
    "genuinely_unrated",
    "unresolved_after_manual_review",
    "unresolved_after_automated_sources",
}

TV_VALUES = {
    "TV-G", "TV-PG", "TV-Y", "TV-Y7", "TV-14", "TV-MA",
    "TVG", "TVPG", "TVY", "TVY7", "TV14", "TVMA",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(v) -> str:
    if v is None or pd.isna(v):
        return ""
    return str(v).strip()


def norm_raw(v) -> str:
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


def harmonized(raw) -> str:
    r = norm_raw(raw)
    if r == "":
        return "missing"
    if r == "G":
        return "G"
    if r in {"M", "M/PG", "GP", "PG"}:
        return "PG_family"
    if r == "PG-13":
        return "PG-13"
    if r == "R":
        return "R"
    if r in {"X", "NC-17"}:
        return "X_NC17_family"
    if r == "UNRATED":
        return "unrated"
    return "other"


def display_group(raw) -> str:
    h = harmonized(raw)
    return {
        "G": "G",
        "PG_family": "M/GP/PG",
        "PG-13": "PG-13",
        "R": "R",
        "X_NC17_family": "X/NC-17",
        "unrated": "Unrated",
        "other": "Other",
        "missing": "Missing",
    }[h]


def boolish_true(v) -> bool:
    return clean(v).upper() in {"TRUE", "YES", "1", "Y", "T"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def validate_closeout(c: pd.DataFrame) -> None:
    required = [
        "imdb_id",
        "manual_final_mpa_rating_raw",
        "manual_review_status",
        "manual_resolution_method",
        "manual_authoritative_source",
        "manual_reviewed",
        "ready_for_final_merge",
        "final_merge_block_reason",
    ]
    require_columns(c, required, "Closeout CSV")

    if len(c) != 960:
        raise ValueError(f"Expected 960 closeout rows; found {len(c):,}.")

    ids = c["imdb_id"].map(clean)
    if ids.eq("").any():
        raise ValueError("Closeout contains blank IMDb IDs.")
    if ids.duplicated().any():
        dupes = ids[ids.duplicated(keep=False)].tolist()[:20]
        raise ValueError(f"Duplicate IMDb IDs in closeout: {dupes}")

    pending = ~c["manual_review_status"].map(clean).isin(TERMINAL_STATUSES)
    if pending.any():
        bad = c.loc[pending, ["imdb_id", "manual_review_status"]].head(20)
        raise ValueError(
            "Closeout still contains nonterminal rows:\n"
            + bad.to_string(index=False)
        )

    not_ready = ~c["ready_for_final_merge"].map(boolish_true)
    if not_ready.any():
        cols = [
            "imdb_id", "manual_final_mpa_rating_raw", "manual_review_status",
            "final_merge_block_reason"
        ]
        bad = c.loc[not_ready, cols].head(20)
        raise ValueError(
            f"{int(not_ready.sum()):,} closeout rows are not merge-ready:\n"
            + bad.to_string(index=False)
        )

    raw = c["manual_final_mpa_rating_raw"].map(norm_raw)
    status = c["manual_review_status"].map(clean)

    # No TV ratings or unknown arbitrary categories may survive.
    bad_tv = raw.isin(TV_VALUES)
    if bad_tv.any():
        bad = c.loc[bad_tv, ["imdb_id", "manual_final_mpa_rating_raw"]].head(20)
        raise ValueError(
            "TV ratings remain in manual FINAL values:\n"
            + bad.to_string(index=False)
        )

    allowed = CLASSIFIED | EXPLICIT_UNRATED | TERMINAL_MISSING
    bad_raw = ~raw.isin(allowed)
    if bad_raw.any():
        bad = c.loc[bad_raw, ["imdb_id", "manual_final_mpa_rating_raw"]].head(20)
        raise ValueError(
            "Unrecognized final rating values remain:\n"
            + bad.to_string(index=False)
        )

    # Status/value consistency.
    problems = []

    for i, r in c.iterrows():
        st = clean(r["manual_review_status"])
        rv = norm_raw(r["manual_final_mpa_rating_raw"])

        if st == "resolved" and rv not in CLASSIFIED:
            problems.append((r["imdb_id"], st, rv))

        elif st == "genuinely_unrated" and rv != "UNRATED":
            problems.append((r["imdb_id"], st, rv))

        elif st in {
            "unresolved_after_manual_review",
            "unresolved_after_automated_sources",
        } and rv != "MISSING":
            problems.append((r["imdb_id"], st, rv))

    if problems:
        raise ValueError(
            "Status/final-value inconsistencies remain; examples:\n"
            + "\n".join(map(str, problems[:20]))
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    ap.add_argument("--closeout", type=Path, default=DEFAULT_CLOSEOUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    ap.add_argument(
        "--nonmanual-overrides",
        type=Path,
        default=DEFAULT_NONMANUAL_OVERRIDES,
        help=(
            "Optional explicit override CSV for invalid/non-MPA values that "
            "escaped the automated enrichment queue. Required columns: "
            "imdb_id, final_rating_raw, override_source, override_notes."
        ),
    )
    args = ap.parse_args()

    print(f"DMC final MPA merge {VERSION}")
    print("--------------------------------")

    if not args.master.exists():
        raise FileNotFoundError(args.master)
    if not args.closeout.exists():
        raise FileNotFoundError(args.closeout)

    master = pd.read_parquet(args.master)
    closeout = pd.read_csv(
        args.closeout,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )

    if args.nonmanual_overrides.exists():
        overrides = pd.read_csv(
            args.nonmanual_overrides,
            dtype=str,
            keep_default_na=False,
            low_memory=False,
        )
        require_columns(
            overrides,
            ["imdb_id", "final_rating_raw", "override_source", "override_notes"],
            "Nonmanual override CSV",
        )
        overrides["imdb_id"] = overrides["imdb_id"].map(clean)
        if overrides["imdb_id"].eq("").any():
            raise ValueError("Nonmanual override CSV contains blank IMDb IDs.")
        if overrides["imdb_id"].duplicated().any():
            raise ValueError("Nonmanual override CSV contains duplicate IMDb IDs.")
    else:
        overrides = pd.DataFrame(
            columns=["imdb_id", "final_rating_raw", "override_source", "override_notes"]
        )

    require_columns(
        master,
        [
            "imdb_id",
            "mpa_rating_raw_enriched",
            "mpa_rating_harmonized",
            "mpa_rating_group_enriched",
            "mpa_rating_final_source",
            "mpa_rating_confidence",
            "mpa_rating_needs_manual_review",
        ],
        "v02 enriched master",
    )

    if len(master) != 13180:
        raise ValueError(
            f"Expected 13,180 rows in v02 master; found {len(master):,}."
        )

    master["imdb_id"] = master["imdb_id"].map(clean)
    if master["imdb_id"].eq("").any():
        raise ValueError("v02 master contains blank IMDb IDs.")
    if master["imdb_id"].duplicated().any():
        raise ValueError("v02 master contains duplicate IMDb IDs.")

    validate_closeout(closeout)
    closeout["imdb_id"] = closeout["imdb_id"].map(clean)

    missing_from_master = sorted(
        set(closeout["imdb_id"]) - set(master["imdb_id"])
    )
    if missing_from_master:
        raise ValueError(
            "Closeout IMDb IDs absent from v02 master; examples: "
            + ", ".join(missing_from_master[:20])
        )

    # Snapshot original final fields for a before/after audit.
    out = master.copy()

    for col in [
        "mpa_rating_raw_enriched",
        "mpa_rating_harmonized",
        "mpa_rating_group_enriched",
        "mpa_rating_final_source",
        "mpa_rating_confidence",
        "mpa_rating_needs_manual_review",
    ]:
        out[f"{col}_pre_manual_closeout"] = out[col]

    c = closeout.set_index("imdb_id")
    affected = out["imdb_id"].isin(c.index)

    # Preserve the full adjudication record in prefixed columns.
    manual_cols = [
        "manual_final_mpa_rating_raw",
        "manual_review_status",
        "manual_resolution_method",
        "manual_authoritative_source",
        "manual_review_notes",
        "manual_reviewed",
        "manual_reviewer",
        "manual_review_date",
        "manual_identity_check_status",
        "manual_identity_notes",
        "official_mpa_lookup_status",
        "official_mpa_title",
        "official_mpa_year_rated",
        "official_mpa_rating_raw",
        "official_mpa_certificate_number",
        "official_mpa_distributor",
        "official_mpa_reason",
        "official_mpa_source_reference",
        "secondary_source_name",
        "secondary_authoritative_rating_raw",
        "secondary_source_reference",
        "resolution_method",
        "tmdb_status",
        "tmdb_candidate_rating",
        "omdb_status",
        "omdb_candidate_rating",
    ]

    for col in manual_cols:
        if col in c.columns:
            out[f"mpa_closeout_{col}"] = out["imdb_id"].map(c[col])

    # Apply final decisions.
    final_status = pd.Series(pd.NA, index=out.index, dtype="object")
    final_evidence = pd.Series(pd.NA, index=out.index, dtype="object")

    for idx in out.index[affected]:
        imdb_id = out.at[idx, "imdb_id"]
        row = c.loc[imdb_id]

        raw = norm_raw(row["manual_final_mpa_rating_raw"])
        status = clean(row["manual_review_status"])
        method = clean(row.get("manual_resolution_method", ""))
        source = clean(row.get("manual_authoritative_source", ""))

        if raw in CLASSIFIED:
            out.at[idx, "mpa_rating_raw_enriched"] = raw
            out.at[idx, "mpa_rating_harmonized"] = harmonized(raw)
            out.at[idx, "mpa_rating_group_enriched"] = display_group(raw)
            out.at[idx, "mpa_rating_confidence"] = "manual_or_terminal_resolved"
            final_status.at[idx] = "CLASSIFIED_MPA_RATING"

        elif raw == "UNRATED":
            out.at[idx, "mpa_rating_raw_enriched"] = "UNRATED"
            out.at[idx, "mpa_rating_harmonized"] = "unrated"
            out.at[idx, "mpa_rating_group_enriched"] = "Unrated"
            out.at[idx, "mpa_rating_confidence"] = "explicit_unrated"
            final_status.at[idx] = "EXPLICIT_UNRATED"

        elif raw == "MISSING":
            # Important: MISSING is an adjudication outcome, not a literal
            # historical certification. Keep the raw rating truly null.
            out.at[idx, "mpa_rating_raw_enriched"] = pd.NA
            out.at[idx, "mpa_rating_harmonized"] = "missing"
            out.at[idx, "mpa_rating_group_enriched"] = "Missing"
            out.at[idx, "mpa_rating_confidence"] = "terminal_missing"
            final_status.at[idx] = "UNRESOLVED_MISSING"

        else:
            raise AssertionError((imdb_id, raw, status))

        out.at[idx, "mpa_rating_final_source"] = (
            source or method or "MPA_CLOSEOUT_ADJUDICATION"
        )
        out.at[idx, "mpa_rating_needs_manual_review"] = False

        if status == "unresolved_after_automated_sources":
            final_evidence.at[idx] = "AUTOMATED_SOURCES_EXHAUSTED"
        elif status == "unresolved_after_manual_review":
            final_evidence.at[idx] = "MANUAL_REVIEW_UNRESOLVED"
        elif status == "genuinely_unrated":
            final_evidence.at[idx] = "EXPLICIT_UNRATED_EVIDENCE"
        else:
            final_evidence.at[idx] = "CLASSIFICATION_RESOLVED"

    # Apply explicit overrides for any nonmanual rows where an automated source
    # leaked a non-MPA label (for example "APPROVED"). This preserves v02 as a
    # frozen provenance checkpoint instead of editing it in place.
    out["mpa_nonmanual_override_applied"] = False
    out["mpa_nonmanual_override_source"] = pd.NA
    out["mpa_nonmanual_override_notes"] = pd.NA
    out["mpa_nonmanual_override_original_value"] = pd.NA

    if len(overrides):
        override_ids = set(overrides["imdb_id"])
        closeout_ids = set(closeout["imdb_id"].map(clean))
        overlap = sorted(override_ids & closeout_ids)
        if overlap:
            raise ValueError(
                "Nonmanual overrides must not duplicate manual-closeout rows; examples: "
                + ", ".join(overlap[:20])
            )

        absent = sorted(override_ids - set(out["imdb_id"]))
        if absent:
            raise ValueError(
                "Nonmanual override IDs absent from v02 master; examples: "
                + ", ".join(absent[:20])
            )

        ov = overrides.set_index("imdb_id")

        for idx in out.index[out["imdb_id"].isin(override_ids)]:
            imdb_id = out.at[idx, "imdb_id"]
            row = ov.loc[imdb_id]
            raw = norm_raw(row["final_rating_raw"])
            source = clean(row["override_source"])
            notes = clean(row["override_notes"])

            allowed_override = CLASSIFIED | EXPLICIT_UNRATED | TERMINAL_MISSING
            if raw not in allowed_override:
                raise ValueError(
                    f"Invalid override final_rating_raw for {imdb_id}: {raw!r}"
                )
            if not source:
                raise ValueError(f"Override source is required for {imdb_id}.")
            if not notes:
                raise ValueError(f"Override notes are required for {imdb_id}.")

            out.at[idx, "mpa_nonmanual_override_original_value"] = (
                out.at[idx, "mpa_rating_raw_enriched"]
            )
            out.at[idx, "mpa_nonmanual_override_applied"] = True
            out.at[idx, "mpa_nonmanual_override_source"] = source
            out.at[idx, "mpa_nonmanual_override_notes"] = notes

            if raw in CLASSIFIED:
                out.at[idx, "mpa_rating_raw_enriched"] = raw
                out.at[idx, "mpa_rating_harmonized"] = harmonized(raw)
                out.at[idx, "mpa_rating_group_enriched"] = display_group(raw)
                out.at[idx, "mpa_rating_final_source"] = source
                out.at[idx, "mpa_rating_confidence"] = "explicit_nonmanual_override"
                out.at[idx, "mpa_rating_needs_manual_review"] = False

            elif raw == "UNRATED":
                out.at[idx, "mpa_rating_raw_enriched"] = "UNRATED"
                out.at[idx, "mpa_rating_harmonized"] = "unrated"
                out.at[idx, "mpa_rating_group_enriched"] = "Unrated"
                out.at[idx, "mpa_rating_final_source"] = source
                out.at[idx, "mpa_rating_confidence"] = "explicit_nonmanual_override"
                out.at[idx, "mpa_rating_needs_manual_review"] = False

            elif raw == "MISSING":
                out.at[idx, "mpa_rating_raw_enriched"] = pd.NA
                out.at[idx, "mpa_rating_harmonized"] = "missing"
                out.at[idx, "mpa_rating_group_enriched"] = "Missing"
                out.at[idx, "mpa_rating_final_source"] = source
                out.at[idx, "mpa_rating_confidence"] = "explicit_nonmanual_override_missing"
                out.at[idx, "mpa_rating_needs_manual_review"] = False

    # Preflight the nonmanual rows so all unexpected values are reported at
    # once rather than failing on the first one.
    nonmanual = out.loc[~affected].copy()
    nonmanual_raw = (
        nonmanual["mpa_rating_raw_enriched"]
        .fillna("")
        .astype(str)
        .map(norm_raw)
    )
    allowed_nonmanual = CLASSIFIED | EXPLICIT_UNRATED | {""}
    invalid_nonmanual = ~nonmanual_raw.isin(allowed_nonmanual)

    if invalid_nonmanual.any():
        bad = nonmanual.loc[
            invalid_nonmanual,
            [
                "imdb_id",
                "mpa_rating_raw_enriched",
                "mpa_rating_final_source",
                "mpa_rating_confidence",
            ],
        ].copy()
        raise ValueError(
            "Unexpected non-MPA values remain in nonmanual v02 rows after explicit "
            "overrides. Add evidence-based rows to --nonmanual-overrides rather "
            "than editing v02.\n\n"
            + bad.to_string(index=False)
        )

    # Derive status for the rows that never entered the manual queue.
    for idx in out.index[~affected]:
        raw = norm_raw(out.at[idx, "mpa_rating_raw_enriched"])

        override_applied = bool(out.at[idx, "mpa_nonmanual_override_applied"])

        if raw in CLASSIFIED:
            final_status.at[idx] = "CLASSIFIED_MPA_RATING"
            final_evidence.at[idx] = (
                "EXPLICIT_NONMANUAL_OVERRIDE"
                if override_applied
                else "ORIGINAL_OR_AUTOMATED_RESOLUTION"
            )

        elif raw == "UNRATED":
            final_status.at[idx] = "EXPLICIT_UNRATED"
            final_evidence.at[idx] = (
                "EXPLICIT_NONMANUAL_OVERRIDE"
                if override_applied
                else "ORIGINAL_OR_AUTOMATED_RESOLUTION"
            )

        elif raw == "":
            final_status.at[idx] = "UNRESOLVED_MISSING"
            final_evidence.at[idx] = (
                "EXPLICIT_NONMANUAL_OVERRIDE"
                if override_applied
                else "PREEXISTING_MISSING"
            )

        else:
            raise ValueError(
                f"Unexpected nonmanual final raw value for {out.at[idx,'imdb_id']}: "
                f"{out.at[idx,'mpa_rating_raw_enriched']!r}"
            )

    out["mpa_rating_final_status"] = final_status
    out["mpa_rating_final_evidence_class"] = final_evidence
    out["mpa_finalization_version"] = VERSION
    out["mpa_finalization_generated_at_utc"] = now_utc()

    # Final integrity tests.
    if len(out) != 13180:
        raise AssertionError("Final row count changed.")
    if out["imdb_id"].nunique() != 13180:
        raise AssertionError("Final IMDb IDs are not unique.")

    remaining_review = (
        out["mpa_rating_needs_manual_review"]
        .fillna(False)
        .astype(bool)
        .sum()
    )
    if int(remaining_review) != 0:
        raise AssertionError(
            f"{int(remaining_review):,} rows still require manual review."
        )

    raw_upper = out["mpa_rating_raw_enriched"].fillna("").astype(str).str.upper()
    if raw_upper.isin(TV_VALUES).any():
        bad = out.loc[
            raw_upper.isin(TV_VALUES),
            ["imdb_id", "mpa_rating_raw_enriched"]
        ].head(20)
        raise AssertionError(
            "TV ratings remain in final master:\n" + bad.to_string(index=False)
        )

    allowed_master_raw = CLASSIFIED | EXPLICIT_UNRATED | {""}
    invalid = ~raw_upper.isin(allowed_master_raw)
    if invalid.any():
        bad = out.loc[
            invalid,
            ["imdb_id", "mpa_rating_raw_enriched"]
        ].head(20)
        raise AssertionError(
            "Invalid values remain in final raw MPA field:\n"
            + bad.to_string(index=False)
        )

    # Output.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    out.to_parquet(args.output, index=False)

    # Compact audit table: only the 960 closeout rows.
    audit_cols = [
        "imdb_id",
        "mpa_rating_raw_original",
        "mpa_rating_raw_enriched_pre_manual_closeout",
        "mpa_rating_raw_enriched",
        "mpa_rating_harmonized",
        "mpa_rating_group_enriched",
        "mpa_rating_final_status",
        "mpa_rating_final_evidence_class",
        "mpa_rating_final_source",
        "mpa_rating_confidence",
        "mpa_rating_needs_manual_review",
    ]
    audit_cols += [
        c for c in out.columns
        if c.startswith("mpa_closeout_")
        and c not in audit_cols
    ]
    audit_cols = [c for c in audit_cols if c in out.columns]

    audit = out.loc[affected, audit_cols].copy()
    audit_path = args.report_dir / "mpa_v03_manual_closeout_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # Full rating frequency table.
    freq = (
        out.assign(
            mpa_rating_raw_final_display=out["mpa_rating_raw_enriched"]
            .fillna("<MISSING>")
        )
        .groupby(
            [
                "mpa_rating_final_status",
                "mpa_rating_raw_final_display",
                "mpa_rating_group_enriched",
            ],
            dropna=False,
        )
        .size()
        .rename("film_count")
        .reset_index()
        .sort_values(
            ["mpa_rating_final_status", "film_count"],
            ascending=[True, False],
        )
    )
    freq_path = args.report_dir / "mpa_v03_final_rating_counts.csv"
    freq.to_csv(freq_path, index=False, encoding="utf-8-sig")

    summary = {
        "version": VERSION,
        "generated_at_utc": now_utc(),
        "input_master": str(args.master),
        "input_closeout": str(args.closeout),
        "input_nonmanual_overrides": (
            str(args.nonmanual_overrides) if args.nonmanual_overrides.exists() else None
        ),
        "nonmanual_override_rows": int(len(overrides)),
        "output_master": str(args.output),
        "rows": int(len(out)),
        "unique_imdb_ids": int(out["imdb_id"].nunique()),
        "closeout_rows_merged": int(affected.sum()),
        "remaining_manual_review": int(remaining_review),
        "final_status_counts": {
            str(k): int(v)
            for k, v in out["mpa_rating_final_status"]
            .value_counts(dropna=False)
            .items()
        },
        "raw_rating_counts": {
            str(k): int(v)
            for k, v in out["mpa_rating_raw_enriched"]
            .fillna("<MISSING>")
            .value_counts(dropna=False)
            .items()
        },
        "group_counts": {
            str(k): int(v)
            for k, v in out["mpa_rating_group_enriched"]
            .fillna("<MISSING>")
            .value_counts(dropna=False)
            .items()
        },
        "closeout_review_status_counts": {
            str(k): int(v)
            for k, v in closeout["manual_review_status"]
            .value_counts(dropna=False)
            .items()
        },
    }

    summary_path = args.report_dir / "mpa_v03_final_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    hashes = {
        str(args.master): sha256(args.master),
        str(args.closeout): sha256(args.closeout),
        **(
            {str(args.nonmanual_overrides): sha256(args.nonmanual_overrides)}
            if args.nonmanual_overrides.exists()
            else {}
        ),
        str(args.output): sha256(args.output),
        str(audit_path): sha256(audit_path),
        str(freq_path): sha256(freq_path),
        str(summary_path): sha256(summary_path),
    }
    hashes_path = args.report_dir / "mpa_v03_hashes.json"
    hashes_path.write_text(
        json.dumps(hashes, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("PASS — final MPA merge and v03 freeze complete.")
    print(f"Rows: {len(out):,}")
    print(f"Unique IMDb IDs: {out['imdb_id'].nunique():,}")
    print(f"Closeout rows merged: {int(affected.sum()):,}")
    print(f"Remaining manual-review rows: {int(remaining_review):,}")
    print()
    print("Final status counts:")
    print(out["mpa_rating_final_status"].value_counts().to_string())
    print()
    print(f"Final master: {args.output}")
    print(f"Audit:        {audit_path}")
    print(f"Counts:       {freq_path}")
    print(f"Summary:      {summary_path}")
    print(f"Hashes:       {hashes_path}")


if __name__ == "__main__":
    main()
