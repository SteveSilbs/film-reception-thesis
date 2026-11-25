#!/usr/bin/env python3
"""
Local manual MPA/MPAA adjudication helper for the DMC Film Reception Thesis.

This tool DOES NOT scrape FilmRatings.com and DOES NOT make automated HTTP requests.
It only:
  1. reads your local manual-review CSV,
  2. creates FilmRatings.com title-search links,
  3. opens a search page in your normal browser when YOU click a button,
  4. records your manual findings locally,
  5. normalizes the manually-entered rating,
  6. audits whether a row is ready for later merge.

Default project files:
  input candidates:
    reports/mpa_enrichment/mpa_enrichment_v01_manual_adjudication_queue.csv
    reports/mpa_enrichment/mpa_enrichment_v01_manual_review_queue.csv

  working output:
    reports/mpa_enrichment/mpa_enrichment_v01_manual_adjudications_working.csv

Run:
  python review_mpa_manual_queue_LOCAL.py

Non-GUI preparation/audit:
  python review_mpa_manual_queue_LOCAL.py --prepare-only
  python review_mpa_manual_queue_LOCAL.py --audit

Use --input and --output to override paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.parse
import webbrowser
from datetime import date
from typing import Dict, List, Tuple

VERSION = "2026-09-24-v4.1-scrollable-top-navigation"

FILMRATINGS_SEARCH_BASE = "https://www.filmratings.com/search-results/"
ALLOWED_FINAL = [
    "G", "M", "M/PG", "GP", "PG", "PG-13", "R", "X", "NC-17",
    "UNRATED", "MISSING"
]

MANUAL_FIELDS = [
    "filmratings_search_url",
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
    "manual_final_mpa_rating_raw",
    "manual_final_mpa_rating_normalized",
    "manual_final_display_group",
    "manual_review_status",
    "manual_resolution_method",
    "manual_authoritative_source",
    "manual_review_notes",
    "manual_reviewed",
    "manual_reviewer",
    "manual_review_date",
    "ready_for_final_merge",
    "final_merge_block_reason",
]

IDENTITY_STATUSES = [
    "not_checked",
    "exact_imdb_id_linkage",
    "manual_source_record_selected",
    "exact_title_year_match",
    "exact_title_match_year_difference_explained",
    "alternate_title_match",
    "ambiguous_match",
    "no_official_match",
]

LOOKUP_STATUSES = [
    "not_checked",
    "exact_match_found",
    "alternate_title_match_found",
    "multiple_possible_matches",
    "no_result_found",
]

REVIEW_STATUSES = [
    "pending_manual_review",
    "resolved",
    "genuinely_unrated",
    "unresolved_after_manual_review",
    "unresolved_after_automated_sources",
]

def clean(v) -> str:
    if v is None:
        return ""
    return str(v).strip()

def normalize_raw_rating(v: str) -> str:
    s = clean(v).upper()
    aliases = {
        "PG13": "PG-13",
        "PG 13": "PG-13",
        "NC17": "NC-17",
        "NC 17": "NC-17",
        "NOT RATED": "UNRATED",
        "NOT-RATED": "UNRATED",
        "NR": "UNRATED",
        "UNRATED": "UNRATED",
        "NO RATING": "UNRATED",
        "MISSING": "MISSING",
        "UNKNOWN": "MISSING",
        "N/A": "MISSING",
        "NA": "MISSING",
        "NONE": "MISSING",
        "NULL": "MISSING",
        "": "",
    }
    return aliases.get(s, s)

def harmonized_rating(raw: str) -> str:
    r = normalize_raw_rating(raw)
    if not r:
        return ""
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
    if r == "MISSING":
        return "missing"
    return "other"

def display_group(raw: str) -> str:
    fam = harmonized_rating(raw)
    return {
        "G": "G",
        "PG_family": "M/GP/PG",
        "PG-13": "PG-13",
        "R": "R",
        "X_NC17_family": "X/NC-17",
        "unrated": "Unrated",
        "missing": "Missing",
        "other": "Other",
        "": "",
    }[fam]

def filmratings_search_url(title: str) -> str:
    q = urllib.parse.urlencode({"search": clean(title)})
    return f"{FILMRATINGS_SEARCH_BASE}?{q}"

def certificate_url(cert: str) -> str:
    c = clean(cert)
    if not c:
        return ""
    q = urllib.parse.urlencode({"cn": c})
    return f"{FILMRATINGS_SEARCH_BASE}?{q}"

def find_project_root(start: Path) -> Path:
    start = start.resolve()
    candidates = [start] + list(start.parents)
    for p in candidates:
        if (p / "reports" / "mpa_enrichment").exists() or (p / "data" / "processed").exists():
            return p
    return start

def choose_default_input(root: Path) -> Path:
    candidates = [
        root / "reports" / "mpa_enrichment" / "mpa_enrichment_v01_manual_adjudication_queue.csv",
        root / "reports" / "mpa_enrichment" / "mpa_enrichment_v01_manual_review_queue.csv",
        root / "mpa_enrichment_v01_manual_adjudication_queue.csv",
        root / "mpa_enrichment_v01_manual_review_queue.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find a manual-review CSV. Supply --input PATH. Tried:\n  "
        + "\n  ".join(str(p) for p in candidates)
    )

def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"No header found in {path}")
        rows = [{k: clean(v) for k, v in row.items()} for row in reader]
        return list(reader.fieldnames), rows

def atomic_write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

def ensure_manual_fields(original_fields: List[str], rows: List[Dict[str, str]]) -> List[str]:
    fields = list(original_fields)
    for col in MANUAL_FIELDS:
        if col not in fields:
            fields.append(col)

    for row in rows:
        for col in MANUAL_FIELDS:
            row.setdefault(col, "")

        row["filmratings_search_url"] = row.get("filmratings_search_url") or filmratings_search_url(
            row.get("master_title", "")
        )
        row["manual_identity_check_status"] = row.get("manual_identity_check_status") or "not_checked"
        row["official_mpa_lookup_status"] = row.get("official_mpa_lookup_status") or "not_checked"
        row["manual_review_status"] = row.get("manual_review_status") or "pending_manual_review"
        row["manual_reviewed"] = row.get("manual_reviewed") or "FALSE"
        row["ready_for_final_merge"] = row.get("ready_for_final_merge") or "FALSE"
        row["final_merge_block_reason"] = row.get("final_merge_block_reason") or "PENDING_MANUAL_REVIEW"

        # Older prepared queue may already contain these, but make sure values are coherent.
        raw = normalize_raw_rating(row.get("manual_final_mpa_rating_raw", ""))
        if raw:
            row["manual_final_mpa_rating_raw"] = raw
            row["manual_final_mpa_rating_normalized"] = harmonized_rating(raw)
            row["manual_final_display_group"] = display_group(raw)

    return fields

def review_priority_key(row: Dict[str, str]) -> Tuple[int, str, str]:
    priority = clean(row.get("review_priority", ""))
    conflict = clean(row.get("manual_conflict_type", "")) + " " + clean(row.get("resolution_method", ""))
    if "CONFLICT" in priority.upper() or "CONFLICT" in conflict.upper():
        rank = 0
    elif "NO_USABLE_RATING" in conflict.upper():
        rank = 1
    else:
        rank = 2
    return rank, clean(row.get("master_release_year", "")), clean(row.get("master_title", "")).casefold()

def evaluate_merge_readiness(row: Dict[str, str]) -> Tuple[bool, str]:
    status = clean(row.get("manual_review_status", ""))
    identity = clean(row.get("manual_identity_check_status", ""))
    lookup = clean(row.get("official_mpa_lookup_status", ""))
    raw = normalize_raw_rating(row.get("manual_final_mpa_rating_raw", ""))
    notes = clean(row.get("manual_review_notes", ""))
    source = clean(row.get("manual_authoritative_source", ""))
    source_ref = clean(row.get("official_mpa_source_reference", "")) or clean(row.get("secondary_source_reference", ""))

    if status == "pending_manual_review":
        return False, "PENDING_MANUAL_REVIEW"

    # Terminal automated-source exhaustion is intentionally distinct from
    # a human FilmRatings.com lookup. Do not require a fabricated identity
    # or official-site check for these rows.
    if status == "unresolved_after_automated_sources":
        if raw != "MISSING":
            return False, "AUTOMATED_SOURCE_EXHAUSTION_REQUIRES_MISSING_FINAL_VALUE"
        if clean(row.get("resolution_method", "")) != "NO_USABLE_RATING_FOUND":
            return False, "AUTOMATED_SOURCE_EXHAUSTION_REQUIRES_NO_USABLE_RATING_FOUND"
        return True, ""

    if identity == "not_checked":
        return False, "IDENTITY_NOT_CHECKED"

    if status == "resolved":
        if raw not in ALLOWED_FINAL or raw in {"", "MISSING", "UNRATED"}:
            return False, "RESOLVED_STATUS_REQUIRES_CLASSIFIED_RATING"
        if not source:
            return False, "AUTHORITATIVE_SOURCE_NOT_RECORDED"
        if not source_ref:
            return False, "SOURCE_REFERENCE_NOT_RECORDED"
        return True, ""

    if status == "genuinely_unrated":
        if raw != "UNRATED":
            return False, "GENUINELY_UNRATED_REQUIRES_UNRATED_FINAL_VALUE"
        # No result at FilmRatings.com alone is not proof of being genuinely unrated.
        if lookup == "no_result_found" and not clean(row.get("secondary_authoritative_rating_raw", "")):
            return False, "NO_MPA_RESULT_ALONE_DOES_NOT_PROVE_UNRATED"
        if not source or not source_ref:
            return False, "UNRATED_REQUIRES_EXPLICIT_SOURCE_AND_REFERENCE"
        return True, ""

    if status == "unresolved_after_manual_review":
        if raw != "MISSING":
            return False, "UNRESOLVED_STATUS_REQUIRES_MISSING_FINAL_VALUE"
        if lookup == "not_checked":
            return False, "OFFICIAL_MPA_LOOKUP_NOT_COMPLETED"
        if not notes:
            return False, "UNRESOLVED_CASE_REQUIRES_NOTES"
        return True, ""

    return False, "UNKNOWN_REVIEW_STATUS"

def update_derived_fields(row: Dict[str, str]) -> None:
    raw = normalize_raw_rating(row.get("manual_final_mpa_rating_raw", ""))
    row["manual_final_mpa_rating_raw"] = raw
    row["manual_final_mpa_rating_normalized"] = harmonized_rating(raw)
    row["manual_final_display_group"] = display_group(raw)

    cert = clean(row.get("official_mpa_certificate_number", ""))
    if cert:
        row["official_mpa_source_reference"] = certificate_url(cert)
    elif not clean(row.get("official_mpa_source_reference", "")):
        row["official_mpa_source_reference"] = row.get("filmratings_search_url", "")

    ready, reason = evaluate_merge_readiness(row)
    row["ready_for_final_merge"] = "TRUE" if ready else "FALSE"
    row["final_merge_block_reason"] = reason
    if clean(row.get("manual_review_status", "")) != "pending_manual_review":
        row["manual_reviewed"] = "TRUE"
        if not clean(row.get("manual_review_date", "")):
            row["manual_review_date"] = date.today().isoformat()

def prepare_working_file(input_path: Path, output_path: Path, sort_for_review: bool = True) -> Tuple[List[str], List[Dict[str, str]]]:
    original_fields, rows = read_csv(input_path)
    fields = ensure_manual_fields(original_fields, rows)

    if sort_for_review:
        rows.sort(key=review_priority_key)

    for row in rows:
        update_derived_fields(row)

    atomic_write_csv(output_path, fields, rows)
    return fields, rows

def audit_rows(rows: List[Dict[str, str]]) -> Dict[str, int]:
    counts = {
        "rows": len(rows),
        "unique_imdb_ids": len({clean(r.get("imdb_id", "")) for r in rows if clean(r.get("imdb_id", ""))}),
        "pending": 0,
        "resolved": 0,
        "genuinely_unrated": 0,
        "unresolved_after_manual_review": 0,
        "unresolved_after_automated_sources": 0,
        "merge_ready": 0,
        "merge_blocked": 0,
        "conflicts": 0,
        "no_usable_rating_found": 0,
    }
    for r in rows:
        st = clean(r.get("manual_review_status", ""))
        if st == "pending_manual_review":
            counts["pending"] += 1
        elif st in {"resolved", "genuinely_unrated", "unresolved_after_manual_review", "unresolved_after_automated_sources"}:
            counts[st] += 1
        if clean(r.get("ready_for_final_merge", "")).upper() == "TRUE":
            counts["merge_ready"] += 1
        else:
            counts["merge_blocked"] += 1
        descr = (
            clean(r.get("manual_conflict_type", "")) + " " +
            clean(r.get("resolution_method", "")) + " " +
            clean(r.get("conflict_reason", ""))
        ).upper()
        if "CONFLICT" in descr:
            counts["conflicts"] += 1
        if "NO_USABLE_RATING" in descr:
            counts["no_usable_rating_found"] += 1
    return counts

def print_audit(rows: List[Dict[str, str]], path: Path) -> None:
    c = audit_rows(rows)
    print(f"Audit: {path}")
    print(f"  Rows: {c['rows']:,}")
    print(f"  Unique IMDb IDs: {c['unique_imdb_ids']:,}")
    print(f"  Pending manual review: {c['pending']:,}")
    print(f"  Resolved: {c['resolved']:,}")
    print(f"  Genuinely unrated: {c['genuinely_unrated']:,}")
    print(f"  Unresolved after manual review: {c['unresolved_after_manual_review']:,}")
    print(f"  Unresolved after automated sources: {c['unresolved_after_automated_sources']:,}")
    print(f"  Ready for final merge: {c['merge_ready']:,}")
    print(f"  Blocked from final merge: {c['merge_blocked']:,}")
    print(f"  Conflict cases: {c['conflicts']:,}")
    print(f"  No-usable-rating cases: {c['no_usable_rating_found']:,}")

def self_test() -> None:
    sample_fields = [
        "review_case_id", "review_priority", "manual_conflict_type", "imdb_id",
        "master_title", "master_release_year", "tmdb_candidate_rating",
        "omdb_candidate_rating", "resolution_method", "conflict_reason",
    ]
    sample_rows = [
        {
            "review_case_id": "MPA-MANUAL-0001",
            "review_priority": "1_CONFLICT_REQUIRES_ADJUDICATION",
            "manual_conflict_type": "TMDB_VS_OMDB_CONFLICT",
            "imdb_id": "tt0000001",
            "master_title": "Test Movie",
            "master_release_year": "1999",
            "tmdb_candidate_rating": "R",
            "omdb_candidate_rating": "PG-13",
            "resolution_method": "SOURCE_CONFLICT",
            "conflict_reason": "TMDb=R; OMDb=PG-13",
        },
        {
            "review_case_id": "MPA-MANUAL-0002",
            "review_priority": "2_NO_RATING_FOUND_REQUIRES_LOOKUP",
            "manual_conflict_type": "NO_USABLE_RATING_FOUND_BOTH_SOURCES",
            "imdb_id": "tt0000002",
            "master_title": "Another Film",
            "master_release_year": "1982",
            "tmdb_candidate_rating": "",
            "omdb_candidate_rating": "",
            "resolution_method": "NO_USABLE_RATING_FOUND",
            "conflict_reason": "",
        },
    ]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "in.csv"
        out = td / "out.csv"
        atomic_write_csv(inp, sample_fields, sample_rows)
        fields, rows = prepare_working_file(inp, out)
        assert len(rows) == 2
        assert rows[0]["filmratings_search_url"].startswith(FILMRATINGS_SEARCH_BASE)
        assert "Test+Movie" in rows[0]["filmratings_search_url"]
        assert rows[0]["ready_for_final_merge"] == "FALSE"

        r = rows[0]
        r["manual_identity_check_status"] = "exact_title_year_match"
        r["official_mpa_lookup_status"] = "exact_match_found"
        r["official_mpa_rating_raw"] = "PG-13"
        r["official_mpa_certificate_number"] = "12345"
        r["manual_final_mpa_rating_raw"] = "PG-13"
        r["manual_review_status"] = "resolved"
        r["manual_authoritative_source"] = "official_mpa"
        update_derived_fields(r)
        assert r["manual_final_mpa_rating_normalized"] == "PG-13"
        assert r["manual_final_display_group"] == "PG-13"
        assert r["ready_for_final_merge"] == "TRUE"
        assert r["official_mpa_source_reference"].endswith("?cn=12345")

        r2 = rows[1]
        r2["manual_identity_check_status"] = "no_official_match"
        r2["official_mpa_lookup_status"] = "no_result_found"
        r2["manual_final_mpa_rating_raw"] = "MISSING"
        r2["manual_review_status"] = "unresolved_after_manual_review"
        r2["manual_review_notes"] = "No official MPA match found after title/year review."
        update_derived_fields(r2)
        assert r2["ready_for_final_merge"] == "TRUE"
        assert r2["manual_final_mpa_rating_normalized"] == "missing"

        atomic_write_csv(out, fields, rows)
        _, reread = read_csv(out)
        assert len(reread) == 2

    print("SELF-TEST PASS")

class ReviewApp:
    def __init__(self, root, fields: List[str], rows: List[Dict[str, str]], output_path: Path):
        import tkinter as tk
        from tkinter import ttk, messagebox

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.root = root
        self.fields = fields
        self.rows = rows
        self.output_path = output_path
        self.index = self._first_pending_index()

        root.title("DMC MPA/MPAA Manual Adjudication")
        root.geometry("1100x700")
        root.minsize(900, 600)

        # Keyboard shortcuts remain available even when the lower form is scrolled.
        # Ctrl+Enter: save/advance/open next search. Ctrl+U: next unresolved.
        root.bind("<Control-Return>", lambda event: self.move_onto_next_row())
        root.bind("<Control-u>", lambda event: self.next_unresolved())
        root.bind("<Control-U>", lambda event: self.next_unresolved())

        self.vars = {}
        self._build()
        self.load_row(self.index)

    def _first_pending_index(self) -> int:
        for i, r in enumerate(self.rows):
            if clean(r.get("ready_for_final_merge", "")).upper() != "TRUE":
                return i
        return 0

    def _build(self):
        tk, ttk = self.tk, self.ttk

        # ------------------------------------------------------------------
        # Fixed top area: always visible on short laptop screens.
        # ------------------------------------------------------------------
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        self.progress = ttk.Label(outer, text="")
        self.progress.pack(anchor="w", pady=(0, 6))

        top_nav = ttk.Frame(outer)
        top_nav.pack(fill="x", pady=(0, 8))

        ttk.Button(
            top_nav,
            text="SAVE + NEXT ROW →",
            command=self.move_onto_next_row,
        ).pack(side="left", padx=(0, 5))

        ttk.Button(
            top_nav,
            text="NEXT UNRESOLVED  (Ctrl+U)",
            command=self.next_unresolved,
        ).pack(side="left", padx=5)

        ttk.Button(
            top_nav,
            text="Save",
            command=self.save_current,
        ).pack(side="left", padx=5)

        ttk.Button(
            top_nav,
            text="Previous",
            command=self.previous,
        ).pack(side="left", padx=5)

        ttk.Button(
            top_nav,
            text="Next",
            command=self.next,
        ).pack(side="left", padx=5)

        ttk.Button(
            top_nav,
            text="Audit progress",
            command=self.audit_popup,
        ).pack(side="right", padx=(5, 0))

        # ------------------------------------------------------------------
        # Scrollable body.  The original GUI put the final navigation row at
        # the bottom of a tall fixed form, which could disappear below the
        # Windows taskbar on laptop displays.  Everything below the fixed top
        # navigation can now be vertically scrolled.
        # ------------------------------------------------------------------
        scroll_host = ttk.Frame(outer)
        scroll_host.pack(fill="both", expand=True)
        scroll_host.rowconfigure(0, weight=1)
        scroll_host.columnconfigure(0, weight=1)

        self.body_canvas = tk.Canvas(
            scroll_host,
            highlightthickness=0,
            borderwidth=0,
        )
        body_scrollbar = ttk.Scrollbar(
            scroll_host,
            orient="vertical",
            command=self.body_canvas.yview,
        )
        self.body_canvas.configure(yscrollcommand=body_scrollbar.set)

        self.body_canvas.grid(row=0, column=0, sticky="nsew")
        body_scrollbar.grid(row=0, column=1, sticky="ns")

        body = ttk.Frame(self.body_canvas, padding=(0, 0, 6, 6))
        self._body_window = self.body_canvas.create_window(
            (0, 0),
            window=body,
            anchor="nw",
        )

        def _sync_scrollregion(event=None):
            self.body_canvas.configure(
                scrollregion=self.body_canvas.bbox("all")
            )

        def _sync_body_width(event):
            self.body_canvas.itemconfigure(
                self._body_window,
                width=event.width,
            )

        body.bind("<Configure>", _sync_scrollregion)
        self.body_canvas.bind("<Configure>", _sync_body_width)

        def _mousewheel(event):
            # Windows/macOS Tk reports wheel movement via event.delta.
            if event.delta:
                self.body_canvas.yview_scroll(
                    int(-1 * (event.delta / 120)),
                    "units",
                )

        # Bind while the pointer is over the scrollable body rather than
        # globally, so normal controls elsewhere keep their expected behavior.
        self.body_canvas.bind("<Enter>", lambda e: self.root.bind_all("<MouseWheel>", _mousewheel))
        self.body_canvas.bind("<Leave>", lambda e: self.root.unbind_all("<MouseWheel>"))
        body.bind("<Enter>", lambda e: self.root.bind_all("<MouseWheel>", _mousewheel))

        # ------------------------------------------------------------------
        # Existing evidence panel and review controls.
        # ------------------------------------------------------------------
        info = ttk.LabelFrame(body, text="Film and existing evidence", padding=8)
        info.pack(fill="x")

        self.case_label = ttk.Label(info, text="", font=("Segoe UI", 11, "bold"))
        self.case_label.grid(row=0, column=0, columnspan=4, sticky="w")

        labels = [
            ("IMDb", "imdb_id"), ("Title", "master_title"), ("Release year", "master_release_year"),
            ("TMDb candidate", "tmdb_candidate_rating"), ("OMDb candidate", "omdb_candidate_rating"),
            ("Resolution method", "resolution_method"), ("Conflict", "conflict_reason"),
        ]
        for j, (lab, key) in enumerate(labels, start=1):
            ttk.Label(info, text=lab + ":").grid(row=j, column=0, sticky="nw", padx=(0, 6))
            val = ttk.Label(info, text="", wraplength=800, justify="left")
            val.grid(row=j, column=1, columnspan=3, sticky="w")
            self.vars["label_" + key] = val

        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=8)
        ttk.Button(buttons, text="Open FilmRatings title search", command=self.open_search).pack(side="left", padx=(0,5))
        ttk.Button(buttons, text="Open certificate page", command=self.open_certificate).pack(side="left", padx=5)
        ttk.Button(buttons, text="Use official rating as final", command=self.use_official).pack(side="left", padx=5)
        ttk.Button(buttons, text="Use TMDb candidate", command=self.use_tmdb).pack(side="left", padx=5)
        ttk.Button(buttons, text="Use OMDb candidate", command=self.use_omdb).pack(side="left", padx=5)
        ttk.Button(buttons, text="No official result -> MISSING", command=self.mark_manual_no_result).pack(side="left", padx=5)

        form = ttk.LabelFrame(body, text="Manual MPA review", padding=8)
        form.pack(fill="both", expand=True)

        def add_combo(row, label, key, values, width=38):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0,6), pady=2)
            var = tk.StringVar()
            w = ttk.Combobox(form, textvariable=var, values=values, state="normal", width=width)
            w.grid(row=row, column=1, sticky="ew", pady=2)
            self.vars[key] = var

        def add_entry(row, label, key, width=50):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0,6), pady=2)
            var = tk.StringVar()
            w = ttk.Entry(form, textvariable=var, width=width)
            w.grid(row=row, column=1, sticky="ew", pady=2)
            self.vars[key] = var

        add_combo(0, "Identity check", "manual_identity_check_status", IDENTITY_STATUSES)
        add_combo(1, "Official MPA lookup", "official_mpa_lookup_status", LOOKUP_STATUSES)
        add_entry(2, "Official MPA title", "official_mpa_title")
        add_entry(3, "Year rated", "official_mpa_year_rated")
        add_combo(4, "Official MPA rating", "official_mpa_rating_raw", ALLOWED_FINAL[:-1])
        add_entry(5, "Certificate #", "official_mpa_certificate_number")
        add_entry(6, "Distributor", "official_mpa_distributor")
        add_entry(7, "Rating reason", "official_mpa_reason")
        add_entry(8, "Official source URL", "official_mpa_source_reference")
        add_entry(9, "Secondary source name", "secondary_source_name")
        add_combo(10, "Secondary rating", "secondary_authoritative_rating_raw", ALLOWED_FINAL[:-1])
        add_entry(11, "Secondary source URL/reference", "secondary_source_reference")
        add_combo(12, "FINAL rating", "manual_final_mpa_rating_raw", ALLOWED_FINAL)
        add_combo(13, "Review status", "manual_review_status", REVIEW_STATUSES)
        add_entry(14, "Resolution method", "manual_resolution_method")
        add_entry(15, "Authoritative source", "manual_authoritative_source")
        add_entry(16, "Reviewer", "manual_reviewer")

        ttk.Label(form, text="Notes").grid(row=17, column=0, sticky="nw", padx=(0,6), pady=2)
        self.notes = tk.Text(form, height=5, wrap="word")
        self.notes.grid(row=17, column=1, sticky="nsew", pady=2)

        self.derived = ttk.Label(form, text="", justify="left")
        self.derived.grid(row=18, column=0, columnspan=2, sticky="w", pady=(8,0))

        form.columnconfigure(1, weight=1)
        form.rowconfigure(17, weight=1)

        # Retain the original lower navigation row as a duplicate convenience.
        # It is now reachable by scrolling, but all critical navigation also
        # exists in the fixed top bar.
        nav = ttk.Frame(body)
        nav.pack(fill="x", pady=(8,0))
        ttk.Button(nav, text="Previous", command=self.previous).pack(side="left")
        ttk.Button(nav, text="Next", command=self.next).pack(side="left", padx=5)
        ttk.Button(nav, text="Save", command=self.save_current).pack(side="left", padx=5)
        ttk.Button(nav, text="Move onto next row", command=self.move_onto_next_row).pack(side="left", padx=5)
        ttk.Button(nav, text="Next unresolved", command=self.next_unresolved).pack(side="left", padx=5)
        ttk.Button(nav, text="Audit progress", command=self.audit_popup).pack(side="right")

    def current(self) -> Dict[str, str]:
        return self.rows[self.index]

    def load_row(self, idx: int):
        self.index = max(0, min(idx, len(self.rows)-1))
        r = self.current()

        merge_ready = sum(clean(x.get("ready_for_final_merge", "")).upper() == "TRUE" for x in self.rows)
        self.progress.config(text=f"Row {self.index+1:,} of {len(self.rows):,}   |   merge-ready: {merge_ready:,}")

        case = clean(r.get("review_case_id", "")) or f"row-{self.index+1}"
        priority = clean(r.get("review_priority", ""))
        self.case_label.config(text=f"{case}   {priority}")

        for key in ["imdb_id","master_title","master_release_year","tmdb_candidate_rating",
                    "omdb_candidate_rating","resolution_method","conflict_reason"]:
            self.vars["label_" + key].config(text=clean(r.get(key, "")))

        for key in [
            "manual_identity_check_status","official_mpa_lookup_status","official_mpa_title",
            "official_mpa_year_rated","official_mpa_rating_raw","official_mpa_certificate_number",
            "official_mpa_distributor","official_mpa_reason","official_mpa_source_reference",
            "secondary_source_name","secondary_authoritative_rating_raw","secondary_source_reference",
            "manual_final_mpa_rating_raw","manual_review_status","manual_resolution_method",
            "manual_authoritative_source","manual_reviewer",
        ]:
            self.vars[key].set(clean(r.get(key, "")))

        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", clean(r.get("manual_review_notes", "")))
        self.update_derived_label()

    def harvest(self):
        r = self.current()
        for key in [
            "manual_identity_check_status","official_mpa_lookup_status","official_mpa_title",
            "official_mpa_year_rated","official_mpa_rating_raw","official_mpa_certificate_number",
            "official_mpa_distributor","official_mpa_reason","official_mpa_source_reference",
            "secondary_source_name","secondary_authoritative_rating_raw","secondary_source_reference",
            "manual_final_mpa_rating_raw","manual_review_status","manual_resolution_method",
            "manual_authoritative_source","manual_reviewer",
        ]:
            r[key] = clean(self.vars[key].get())
        r["manual_review_notes"] = clean(self.notes.get("1.0", "end"))
        update_derived_fields(r)

    def update_derived_label(self):
        r = self.current()
        self.derived.config(
            text=(
                f"Normalized: {clean(r.get('manual_final_mpa_rating_normalized','')) or '—'}   |   "
                f"Display group: {clean(r.get('manual_final_display_group','')) or '—'}   |   "
                f"Ready for final merge: {clean(r.get('ready_for_final_merge','FALSE'))}   |   "
                f"Block: {clean(r.get('final_merge_block_reason','')) or 'none'}"
            )
        )

    def persist(self):
        atomic_write_csv(self.output_path, self.fields, self.rows)

    def save_current(self):
        self.harvest()
        self.persist()
        self.update_derived_label()

    def save_next(self):
        """Save the current row and advance one row without opening a browser."""
        self.save_current()
        if self.index < len(self.rows)-1:
            self.load_row(self.index + 1)

    def move_onto_next_row(self):
        """
        Save every change made on the current row, advance to the next row,
        refresh the interface with that film, and automatically open that
        next film's FilmRatings.com title-search page in the default browser.
        """
        self.save_current()

        if self.index >= len(self.rows) - 1:
            self.messagebox.showinfo(
                "MPA review",
                "The current row was saved. You are already on the final row."
            )
            return

        self.load_row(self.index + 1)
        self.open_search()

    def next(self):
        self.save_current()
        self.load_row(min(self.index + 1, len(self.rows)-1))

    def previous(self):
        self.save_current()
        self.load_row(max(self.index - 1, 0))

    def next_unresolved(self):
        self.save_current()
        n = len(self.rows)
        for step in range(1, n+1):
            i = (self.index + step) % n
            if clean(self.rows[i].get("ready_for_final_merge", "")).upper() != "TRUE":
                self.load_row(i)
                return
        self.messagebox.showinfo("MPA review", "All rows are marked ready for final merge.")

    def open_search(self):
        url = self.current().get("filmratings_search_url") or filmratings_search_url(
            self.current().get("master_title", "")
        )
        webbrowser.open(url, new=2)

    def open_certificate(self):
        cert = clean(self.vars["official_mpa_certificate_number"].get())
        if not cert:
            self.messagebox.showwarning("Certificate number", "Enter a certificate number first.")
            return
        webbrowser.open(certificate_url(cert), new=2)

    def use_official(self):
        rating = normalize_raw_rating(self.vars["official_mpa_rating_raw"].get())
        if not rating:
            self.messagebox.showwarning("Official rating", "Enter the official MPA rating first.")
            return
        self.vars["manual_final_mpa_rating_raw"].set(rating)
        self.vars["manual_review_status"].set("genuinely_unrated" if rating == "UNRATED" else "resolved")
        self.vars["manual_resolution_method"].set("official_mpa_manual_adjudication")
        self.vars["manual_authoritative_source"].set("official_mpa")
        cert = clean(self.vars["official_mpa_certificate_number"].get())
        if cert:
            self.vars["official_mpa_source_reference"].set(certificate_url(cert))

    def use_tmdb(self):
        rating = normalize_raw_rating(self.current().get("tmdb_candidate_rating", ""))
        if not rating:
            self.messagebox.showwarning("TMDb", "This row has no TMDb candidate rating.")
            return
        self.vars["manual_final_mpa_rating_raw"].set(rating)
        self.vars["manual_identity_check_status"].set("exact_imdb_id_linkage")
        self.vars["manual_review_status"].set("genuinely_unrated" if rating == "UNRATED" else "resolved")
        self.vars["manual_resolution_method"].set("manual_accept_tmdb_after_review")
        self.vars["manual_authoritative_source"].set("tmdb_after_manual_review")
        self.vars["secondary_source_name"].set("TMDb")
        self.vars["secondary_authoritative_rating_raw"].set(rating)
        imdb_id = clean(self.current().get("imdb_id", ""))
        tmdb_id = clean(self.current().get("tmdb_movie_id", ""))
        self.vars["secondary_source_reference"].set(
            f"TMDb exact IMDb-ID lookup {imdb_id}" + (f" -> TMDb movie ID {tmdb_id}" if tmdb_id else "")
        )

    def use_omdb(self):
        rating = normalize_raw_rating(self.current().get("omdb_candidate_rating", ""))
        if not rating:
            self.messagebox.showwarning("OMDb", "This row has no OMDb candidate rating.")
            return
        imdb_id = clean(self.current().get("imdb_id", ""))
        returned_id = clean(self.current().get("omdb_returned_imdb_id", ""))
        if returned_id and imdb_id and returned_id != imdb_id:
            self.messagebox.showwarning(
                "OMDb identity mismatch",
                f"Requested {imdb_id} but OMDb returned {returned_id}. Do not accept automatically."
            )
            return
        self.vars["manual_final_mpa_rating_raw"].set(rating)
        self.vars["manual_identity_check_status"].set("exact_imdb_id_linkage")
        self.vars["manual_review_status"].set("genuinely_unrated" if rating == "UNRATED" else "resolved")
        self.vars["manual_resolution_method"].set("manual_accept_omdb_after_review")
        self.vars["manual_authoritative_source"].set("omdb_after_manual_review")
        self.vars["secondary_source_name"].set("OMDb")
        self.vars["secondary_authoritative_rating_raw"].set(rating)
        self.vars["secondary_source_reference"].set(
            f"OMDb exact IMDb-ID lookup {imdb_id}" + (f"; returned imdbID={returned_id}" if returned_id else "")
        )

    def mark_manual_no_result(self):
        """Use only after the reviewer has actually searched FilmRatings.com."""
        self.vars["manual_identity_check_status"].set("no_official_match")
        self.vars["official_mpa_lookup_status"].set("no_result_found")
        self.vars["manual_final_mpa_rating_raw"].set("MISSING")
        self.vars["manual_review_status"].set("unresolved_after_manual_review")
        self.vars["manual_resolution_method"].set("official_mpa_no_result_after_manual_review")
        self.vars["manual_authoritative_source"].set("official_mpa_no_result")
        existing = clean(self.notes.get("1.0", "end"))
        note = "No official MPA match found after reviewer searched FilmRatings.com; retained as MISSING, not explicit Unrated."
        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", (existing + " | " + note) if existing else note)

    def audit_popup(self):
        self.save_current()
        c = audit_rows(self.rows)
        msg = "\n".join([
            f"Rows: {c['rows']:,}",
            f"Pending: {c['pending']:,}",
            f"Resolved: {c['resolved']:,}",
            f"Genuinely unrated: {c['genuinely_unrated']:,}",
            f"Unresolved after manual review: {c['unresolved_after_manual_review']:,}",
            f"Unresolved after automated sources: {c['unresolved_after_automated_sources']:,}",
            f"Ready for final merge: {c['merge_ready']:,}",
            f"Blocked: {c['merge_blocked']:,}",
        ])
        self.messagebox.showinfo("Progress audit", msg)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--prepare-only", action="store_true",
                    help="Create/update the local working CSV and exit without launching the GUI.")
    ap.add_argument("--audit", action="store_true",
                    help="Audit the working CSV and exit.")
    ap.add_argument("--no-sort", action="store_true",
                    help="Preserve original row order rather than putting conflicts first.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    print(f"DMC MPA manual review tool version: {VERSION}")

    if args.self_test:
        self_test()
        return

    root = find_project_root(Path.cwd())
    input_path = args.input.resolve() if args.input else choose_default_input(root)
    output_path = (
        args.output.resolve()
        if args.output
        else root / "reports" / "mpa_enrichment" / "mpa_enrichment_v01_manual_adjudications_working.csv"
    )

    if args.audit and output_path.exists():
        _, rows = read_csv(output_path)
        ensure_manual_fields([], rows)
        for r in rows:
            update_derived_fields(r)
        print_audit(rows, output_path)
        return

    if output_path.exists():
        # Resume the working copy, never overwrite it from the original input.
        fields, rows = read_csv(output_path)
        fields = ensure_manual_fields(fields, rows)
        for r in rows:
            update_derived_fields(r)
        atomic_write_csv(output_path, fields, rows)
        print(f"Resuming working file: {output_path}")
    else:
        fields, rows = prepare_working_file(
            input_path, output_path, sort_for_review=not args.no_sort
        )
        print(f"Created working file: {output_path}")

    print_audit(rows, output_path)

    if args.prepare_only:
        print("PREPARE PASS")
        return

    try:
        import tkinter as tk
    except Exception as e:
        raise RuntimeError(
            "Tkinter is unavailable in this Python installation. "
            "Run --prepare-only to prepare the CSV, or install/use a Python build with Tk support."
        ) from e

    root_window = tk.Tk()
    app = ReviewApp(root_window, fields, rows, output_path)

    def on_close():
        try:
            app.save_current()
        finally:
            root_window.destroy()

    root_window.protocol("WM_DELETE_WINDOW", on_close)
    root_window.mainloop()

if __name__ == "__main__":
    main()
