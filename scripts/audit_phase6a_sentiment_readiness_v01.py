#!/usr/bin/env python3
"""Read-only DMC Phase 6A / raw critic-review sentiment-readiness audit.

Reads but never changes the raw review CSV, existing Phase 6A source files,
processed master, or existing reports. Writes only an aggregate JSON report.
Does not export review text, critic names, review URLs, or review identifiers.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from typing import Any

EXPECTED_REVIEW_SHA256 = "fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f"
EXPECTED_COLUMNS = (
    "id", "reviewId", "creationDate", "criticName", "isTopCritic",
    "originalScore", "reviewState", "publicatioName", "reviewText",
    "scoreSentiment", "reviewUrl",
)
KEY_TOKENS = (
    "reviewText", "reviewId", "isTopCritic", "reviewState", "scoreSentiment",
    "TfidfVectorizer", "CountVectorizer", "ngram_range", "min_df",
    "kruskal", "mannwhitneyu", "spearman", "multipletests",
    "bootstrap", "train_test_split", "read_csv", "read_parquet",
)
ENTITY_RE = re.compile(r"&(?:#(?:x[0-9a-fA-F]+|[0-9]+)|[A-Za-z][A-Za-z0-9]+);")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_from_state(value: str) -> str | None:
    s = value.strip().lower()
    if "rotten" in s:
        return "negative"
    if "fresh" in s:
        return "positive"
    return None


def label_from_sentiment(value: str) -> str | None:
    s = value.strip().lower()
    if "negative" in s:
        return "negative"
    if "positive" in s:
        return "positive"
    return None


def is_top(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "t", "yes", "y"}


def inspect_reviews(path: Path) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
    stats: Counter[str] = Counter()
    review_id_seen: dict[str, bytes] = {}
    film_text_counts: dict[str, int] = defaultdict(int)
    film_top_text_counts: dict[str, int] = defaultdict(int)
    raw_state_counts: Counter[str] = Counter()
    raw_sentiment_counts: Counter[str] = Counter()
    review_years: Counter[str] = Counter()
    word_bins: Counter[str] = Counter()
    date_min: str | None = None
    date_max: str | None = None
    total_text_chars = 0
    total_text_words = 0
    columns: list[str] = []

    # CSV rows are processed sequentially, using reviewId for the same
    # deduplication concept as the original Phase 0 review-archive audit.
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        for row in reader:
            stats["raw_rows"] += 1
            rid = (row.get("reviewId") or "").strip()
            film = (row.get("id") or "").strip()
            content = row.get("reviewText") or ""
            state = row.get("reviewState") or ""
            sentiment = row.get("scoreSentiment") or ""
            date = (row.get("creationDate") or "").strip()
            top = row.get("isTopCritic") or ""

            if rid:
                # Detect *conflicting* reviewId duplicates without retaining
                # raw review text or personal review metadata.
                core = tuple((row.get(k) or "") for k in EXPECTED_COLUMNS if k != "reviewId")
                fingerprint = hashlib.blake2b(
                    "\x1f".join(core).encode("utf-8", "replace"), digest_size=16
                ).digest()
                old = review_id_seen.get(rid)
                if old is not None:
                    stats["duplicate_review_ids"] += 1
                    if old != fingerprint:
                        stats["conflicting_duplicate_review_ids"] += 1
                    continue
                review_id_seen[rid] = fingerprint
            else:
                stats["missing_review_id_rows"] += 1
            stats["distinct_review_rows"] += 1
            if not film:
                stats["rows_without_film_id"] += 1
            raw_state_counts[state.strip().lower() or "<missing>"] += 1
            raw_sentiment_counts[sentiment.strip().lower() or "<missing>"] += 1
            s_label = label_from_state(state)
            p_label = label_from_sentiment(sentiment)
            if s_label and p_label:
                stats["state_sentiment_comparable"] += 1
                if s_label != p_label:
                    stats["state_sentiment_disagreements"] += 1
            if is_top(top):
                stats["top_critic_review_rows"] += 1
            if DATE_RE.fullmatch(date):
                date_min = min(date_min, date) if date_min else date
                date_max = max(date_max, date) if date_max else date
                review_years[date[:4]] += 1
            else:
                stats["missing_or_invalid_review_date"] += 1
            if not content.strip():
                stats["empty_review_text_rows"] += 1
                continue
            stats["nonempty_review_text_rows"] += 1
            if film:
                film_text_counts[film] += 1
                if is_top(top):
                    film_top_text_counts[film] += 1
            if ENTITY_RE.search(content):
                stats["review_text_rows_with_html_entities"] += 1
            # HTML unescape is applied to length diagnostics only; no text
            # is saved or exported.
            normalized = html.unescape(content).strip()
            n_chars = len(normalized)
            n_words = len(normalized.split())
            total_text_chars += n_chars
            total_text_words += n_words
            if n_words < 10:
                word_bins["under_10"] += 1
            elif n_words < 25:
                word_bins["10_to_24"] += 1
            elif n_words < 50:
                word_bins["25_to_49"] += 1
            elif n_words < 100:
                word_bins["50_to_99"] += 1
            else:
                word_bins["100_or_more"] += 1

    nonempty_n = stats["nonempty_review_text_rows"]
    findings = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "expected_sha256": EXPECTED_REVIEW_SHA256,
        "columns": columns,
        "expected_columns_present": {c: c in columns for c in EXPECTED_COLUMNS},
        "counts": dict(stats),
        "review_state_distribution": dict(raw_state_counts.most_common()),
        "score_sentiment_distribution": dict(raw_sentiment_counts.most_common()),
        "unique_film_ids_with_nonempty_review_text": len(film_text_counts),
        "film_support_ge_1": sum(v >= 1 for v in film_text_counts.values()),
        "film_support_ge_5": sum(v >= 5 for v in film_text_counts.values()),
        "film_top_critic_support_ge_3": sum(v >= 3 for v in film_top_text_counts.values()),
        "review_date_min": date_min,
        "review_date_max": date_max,
        "reviews_by_creation_year": dict(sorted(review_years.items())),
        "review_text_word_bins": dict(word_bins),
        "mean_excerpt_characters": round(total_text_chars / nonempty_n, 2) if nonempty_n else None,
        "mean_excerpt_words": round(total_text_words / nonempty_n, 2) if nonempty_n else None,
    }
    findings["sha256_matches_frozen_archive"] = findings["sha256"] == EXPECTED_REVIEW_SHA256
    return findings, film_text_counts, film_top_text_counts


def inspect_master(master: Path | None, film_counts: dict[str, int], top_counts: dict[str, int]) -> dict[str, Any]:
    if not master or not master.exists():
        return {"status": "not_found", "note": "Canonical master is needed to validate 13,180-film cohort coverage."}
    try:
        import pandas as pd
        frame = pd.read_parquet(master)
    except Exception as exc:
        return {"status": "read_failed", "path": str(master), "error": str(exc)}
    result: dict[str, Any] = {
        "status": "read_ok", "path": str(master), "rows": len(frame),
        "candidate_id_column_coverage": {}, "all_columns": list(frame.columns),
    }
    likely = {"id", "film_id", "rt_film_id", "rt_id", "movie_id", "rt_movie_id", "rotten_tomatoes_id", "rotten_tomatoes_movie_id"}
    candidates = [c for c in frame.columns if c in likely or ("id" in c.lower() and ("rt" in c.lower() or "movie" in c.lower() or "film" in c.lower()))]
    for c in candidates:
        ids = set(frame[c].dropna().astype(str).str.strip())
        matched = ids.intersection(film_counts)
        result["candidate_id_column_coverage"][c] = {
            "unique_nonnull_ids": len(ids),
            "matched_ids_with_text": len(matched),
            "matched_ids_ge_5_text_reviews": sum(film_counts[i] >= 5 for i in matched),
            "matched_ids_ge_3_top_critic_text_reviews": sum(top_counts.get(i, 0) >= 3 for i in matched),
        }
    result["note"] = "Identity columns are candidates, not automatically verified joins; investigate unexpected counts."
    return result


def inspect_phase6a_code(root: Path) -> dict[str, Any]:
    found: list[dict[str, Any]] = []
    for folder in (root / "scripts", root / "src", root / "tests"):
        if not folder.exists():
            continue
        for path in folder.rglob("*.py"):
            if "phase6a" not in path.name.lower():
                continue
            code = path.read_text(encoding="utf-8-sig", errors="replace")
            item: dict[str, Any] = {
                "path": str(path.relative_to(root)),
                "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "line_count": code.count("\n") + 1,
                "token_line_numbers": {},
            }
            for token in KEY_TOKENS:
                hits = [i for i, line in enumerate(code.splitlines(), start=1) if token in line]
                if hits:
                    item["token_line_numbers"][token] = hits[:30]
            try:
                tree = ast.parse(code)
                item["top_level_functions"] = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                item["classes"] = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
                item["syntax_ok"] = True
            except SyntaxError as exc:
                item["syntax_ok"] = False
                item["syntax_error"] = str(exc)
            found.append(item)
    return {"files": found, "file_count": len(found), "note": "Static inventory; code behavior cannot be certified by keyword occurrences alone."}


def infer_master(root: Path) -> Path | None:
    files = list((root / "data" / "processed").glob("dmc_us_theatrical_master_1970_2023-04-12_v*_release_timing.parquet"))
    if not files:
        return None
    def version(path: Path) -> int:
        m = re.search(r"_v(\d+)_release_timing", path.name)
        return int(m.group(1)) if m else -1
    return max(files, key=version)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="DMC repository root")
    ap.add_argument("--review-csv", type=Path, help="Override default data/raw/rotten_tomatoes_movie_reviews.csv")
    ap.add_argument("--master", type=Path, help="Override automatically selected latest release-timing master")
    ap.add_argument("--output", type=Path, help="Aggregate JSON output path")
    args = ap.parse_args()
    root = args.root.resolve()
    csv_path = args.review_csv.resolve() if args.review_csv else root / "data" / "raw" / "rotten_tomatoes_movie_reviews.csv"
    if not csv_path.is_file():
        print(f"ERROR: source CSV not found: {csv_path}", file=sys.stderr)
        return 2
    master = args.master.resolve() if args.master else infer_master(root)
    output = args.output.resolve() if args.output else root / "reports" / "phase6a_sentiment_readiness_v01" / "audit.json"
    print("DMC Phase 6A / sentiment-readiness audit — read only")
    print(f"CSV: {csv_path}")
    review, by_film, by_top = inspect_reviews(csv_path)
    report = {
        "review_dataset": review,
        "canonical_master": inspect_master(master, by_film, by_top),
        "phase6a_source_inventory": inspect_phase6a_code(root),
        "methodology_notes": [
            "Only aggregated statistics and code structure are exported, not raw review text or identifying review records.",
            "reviewState and scoreSentiment may encode the same Fresh/Rotten label and are not independent labels.",
            "Review language is post-outcome; exclude from pre-release film prediction.",
            "Review blurbs may be excerpts with HTML entities; inspect short-text and HTML-entity rates before sentiment modeling.",
            "Keep original Phase 6A and Phase 6A-R outputs frozen; build new sentiment analyses as separately versioned outputs.",
            "A master ID join must be explicitly verified before interpreting coverage as canonical-film coverage.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    n = review["counts"]
    print(f"SHA-256 match: {review['sha256_matches_frozen_archive']}")
    print(f"Raw rows: {n.get('raw_rows', 0):,}; distinct review rows: {n.get('distinct_review_rows', 0):,}")
    print(f"Nonempty-text reviews: {n.get('nonempty_review_text_rows', 0):,}")
    print(f"Films with review text (full raw archive): {review['unique_film_ids_with_nonempty_review_text']:,}")
    print(f"Phase 6A-related source files found: {report['phase6a_source_inventory']['file_count']}")
    print(f"Master: {report['canonical_master']['status']}")
    print(f"Aggregate report: {output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
