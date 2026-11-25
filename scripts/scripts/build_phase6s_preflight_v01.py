#!/usr/bin/env python3
"""DMC Phase 6S v0.1 — frozen preflight, NO full-scale sentiment scoring.

Reads pinned original CSV + canonical Parquet + earlier Phase 6A audit.
Exports ONLY aggregate diagnostics and synthetic model-fixture numeric scores.
Does not edit originals, modify Phase 6A/6A-R, or train models.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import html
from importlib import metadata
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
EXPECTED_CSV_COLUMNS = (
    "id", "reviewId", "creationDate", "criticName", "isTopCritic",
    "originalScore", "reviewState", "publicatioName", "reviewText",
    "scoreSentiment", "reviewUrl",
)
SPACE_RE = re.compile(r"\s+")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# All non-reviewId columns: matches the original Phase 6A readiness audit's
# duplicate fingerprint contract. NEVER export raw source rows.
DUP_COLUMNS = tuple(c for c in EXPECTED_CSV_COLUMNS if c != "reviewId")
CODE_PATHS = (
    "src/dmc_thesis/phase6a.py",
    "src/dmc_thesis/phase6ar.py",
    "scripts/build_phase6a_review_language_analysis_v01.py",
    "scripts/build_phase6ar_review_language_robustness_v01.py",
    "tests/test_phase6a.py",
    "tests/test_phase6ar.py",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sentiment_clean_v01(text: str) -> str:
    """Minimal preprocessing; preserves contractions, case and punctuation."""
    return SPACE_RE.sub(" ", html.unescape(text).replace("\xa0", " ")).strip()


def verdict_label(value: str) -> str | None:
    x = value.strip().casefold()
    if x in ("fresh", "certified fresh"):
        return "positive"
    if x == "rotten":
        return "negative"
    return None


def polarity_label(value: str) -> str | None:
    x = value.strip().casefold()
    return x if x in ("positive", "negative") else None


def is_top_critic(value: str) -> bool:
    return value.strip().casefold() in {"true", "1", "t", "yes", "y"}


def textblob_class(score: float, neutral_bound: float = 0.05) -> str:
    if score < -neutral_bound:
        return "negative"
    if score > neutral_bound:
        return "positive"
    return "neutral"


def vader_class(score: float, neutral_bound: float = 0.05) -> str:
    if score <= -neutral_bound:
        return "negative"
    if score >= neutral_bound:
        return "positive"
    return "neutral"


def load_master_ids(path: Path) -> tuple[set[str], dict[str, Any]]:
    # Explicitly select only the one required column; no other content loaded.
    import pandas as pd
    df = pd.read_parquet(path, columns=["film_id"])
    ids = [str(x).strip() for x in df["film_id"].dropna().tolist()]
    result = {"row_count": int(len(df)), "nonmissing_film_id_count": len(ids),
              "unique_film_id_count": len(set(ids)),
              "blank_film_id_count": sum(not x for x in ids)}
    return set(ids), result


def scan_reviews(path: Path, canonical_ids: set[str]) -> dict[str, Any]:
    """Stream 1.4M rows without holding or exporting review text.

    Holds review-ID -> fingerprint in memory to duplicate-check, plus ~13K
    film-level integer counts. Expected memory is a few hundred megabytes.
    """
    counts: Counter[str] = Counter()
    canonical: Counter[str] = Counter()
    support: Counter[str] = Counter()
    top_support: Counter[str] = Counter()
    state_sentiment: Counter[str] = Counter()
    text_bins: Counter[str] = Counter()
    years: Counter[str] = Counter()
    seen: dict[str, bytes] = {}
    original_cols: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        original_cols = list(reader.fieldnames or [])
        missing = sorted(set(EXPECTED_CSV_COLUMNS) - set(original_cols))
        if missing:
            raise ValueError("Missing expected raw CSV columns: " + ", ".join(missing))
        for row in reader:
            counts["raw_rows"] += 1
            rid = (row["reviewId"] or "").strip()
            film_id = (row["id"] or "").strip()
            if not rid:
                counts["missing_review_id_rows"] += 1
            else:
                payload = "\x1f".join((row.get(col) or "") for col in DUP_COLUMNS)
                digest = hashlib.blake2b(payload.encode("utf-8", "replace"), digest_size=16).digest()
                old = seen.get(rid)
                if old is not None:
                    counts["duplicate_review_ids"] += 1
                    if old != digest:
                        counts["conflicting_duplicate_ids"] += 1
                    continue
                seen[rid] = digest
            counts["distinct_review_rows"] += 1
            if not film_id:
                counts["blank_film_id_rows"] += 1
            belongs = film_id in canonical_ids
            if belongs:
                canonical["review_rows"] += 1
            label1 = verdict_label(row["reviewState"] or "")
            label2 = polarity_label(row["scoreSentiment"] or "")
            if label1 is None or label2 is None:
                counts["missing_unknown_polarity_rows"] += 1
                if belongs:
                    canonical["missing_unknown_polarity_rows"] += 1
            else:
                counts["state_sentiment_comparable"] += 1
                if label1 != label2:
                    counts["state_sentiment_disagreements"] += 1
                    if belongs:
                        canonical["state_sentiment_disagreements"] += 1
                state_sentiment[f"{label1}|{label2}"] += 1
                if belongs:
                    canonical[f"reference_{label1}_rows"] += 1
            raw = row["reviewText"] or ""
            if not raw.strip():
                counts["empty_review_text_rows"] += 1
                if belongs:
                    canonical["empty_review_text_rows"] += 1
                continue
            counts["nonempty_review_text_rows"] += 1
            if not belongs:
                continue
            canonical["nonempty_review_text_rows"] += 1
            clean = sentiment_clean_v01(raw)
            if not clean:
                canonical["cleaned_empty_text_rows"] += 1
                continue
            canonical["score_eligible_review_rows"] += 1
            support[film_id] += 1
            if is_top_critic(row["isTopCritic"] or ""):
                canonical["top_critic_score_eligible_rows"] += 1
                top_support[film_id] += 1
            words = len(clean.split())
            if words < 10:
                text_bins["under_10"] += 1
            elif words < 25:
                text_bins["10_to_24"] += 1
            elif words < 50:
                text_bins["25_to_49"] += 1
            elif words < 100:
                text_bins["50_to_99"] += 1
            else:
                text_bins["100_plus"] += 1
            date_value = (row["creationDate"] or "").strip()
            if date_value.startswith("1800-01-01"):
                canonical["date_1800_01_01_rows"] += 1
            if DATE_RE.fullmatch(date_value):
                try:
                    dt = date.fromisoformat(date_value)
                    years[str(dt.year)] += 1
                    if dt > date(2023, 4, 12):
                        canonical["post_snapshot_review_date_rows"] += 1
                except ValueError:
                    canonical["invalid_or_missing_review_date_rows"] += 1
            else:
                canonical["invalid_or_missing_review_date_rows"] += 1
    if counts["raw_rows"] == 0:
        raise ValueError("Review CSV contains no data rows")
    return {
        "columns": original_cols,
        "counts": dict(counts),
        "canonical_counts": dict(canonical),
        "label_cross_tab": dict(sorted(state_sentiment.items())),
        "canonical_text_length_bins": dict(text_bins),
        "canonical_review_years": dict(sorted(years.items())),
        "canonical_films_with_text": len(support),
        "canonical_films_ge5_text_reviews": sum(n >= 5 for n in support.values()),
        "canonical_films_ge3_top_critic_text_reviews": sum(n >= 3 for n in top_support.values()),
        "canonical_films_without_text": len(canonical_ids - set(support)),
    }


def verify_prior_code(root: Path, audit: dict[str, Any]) -> dict[str, Any]:
    known = {item["path"].replace("\\", "/"): item["sha256"]
             for item in audit.get("phase6a_source_inventory", {}).get("files", [])}
    result = []
    for rel in CODE_PATHS:
        path = root / rel
        item: dict[str, Any] = {"relative_path": rel, "exists": path.is_file()}
        if path.is_file():
            content = path.read_text(encoding="utf-8-sig", errors="replace")
            item["current_normalized_sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
            item["audit_normalized_sha256"] = known.get(rel)
            try:
                ast.parse(content)
                item["syntax_ok"] = True
            except SyntaxError:
                item["syntax_ok"] = False
            item["matches_prior_inventory"] = item["current_normalized_sha256"] == known.get(rel)
        result.append(item)
    return {"files": result, "all_present_and_unchanged": all(
        it.get("exists") and it.get("syntax_ok") and it.get("matches_prior_inventory")
        for it in result)}


def model_fixture_checks() -> dict[str, Any]:
    """Only synthetic fixtures; no scores computed on actual review excerpts."""
    info: dict[str, Any] = {"tests": [], "ready": False, "missing_packages": []}
    try:
        from textblob import TextBlob
        info["textblob_version"] = metadata.version("textblob")
    except (ImportError, metadata.PackageNotFoundError) as exc:
        info["missing_packages"].append("textblob")
        info["textblob_problem"] = type(exc).__name__
        TextBlob = None
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        info["vaderSentiment_version"] = metadata.version("vaderSentiment")
        analyzer = SentimentIntensityAnalyzer()
    except (ImportError, metadata.PackageNotFoundError) as exc:
        info["missing_packages"].append("vaderSentiment")
        info["vader_problem"] = type(exc).__name__
        analyzer = None
    if TextBlob is None or analyzer is None:
        return info
    fixtures = (
        ("strong_positive", "I absolutely loved this wonderful, excellent movie!", "positive"),
        ("strong_negative", "I hated this horrible, terrible movie!", "negative"),
        ("factual_neutral", "The film premiered on Tuesday in the city.", "neutral"),
    )
    good = True
    for name, phrase, expected in fixtures:
        try:
            blob = TextBlob(phrase).sentiment
            vad = analyzer.polarity_scores(phrase)
            finite_and_bounded = (-1 <= blob.polarity <= 1 and 0 <= blob.subjectivity <= 1
                                  and -1 <= vad["compound"] <= 1 and
                                  all(0 <= vad[k] <= 1 for k in ("pos", "neg", "neu")) and
                                  abs(sum(vad[k] for k in ("pos", "neg", "neu")) - 1) <= 0.005)
            passed = bool(finite_and_bounded and
                          textblob_class(blob.polarity) == expected and
                          vader_class(vad["compound"]) == expected)
            info["tests"].append({"fixture": name, "passed": passed,
                                  "textblob_polarity": round(blob.polarity, 6),
                                  "textblob_subjectivity": round(blob.subjectivity, 6),
                                  "vader_compound": vad["compound"]})
        except Exception as exc:
            passed = False
            info["tests"].append({"fixture": name, "passed": False,
                                  "error_type": type(exc).__name__})
        good = good and passed
    # Checks explicit that text cleaning preserves polarity-critical characters.
    info["minimal_clean_preserves_negators_and_case"] = (
        sentiment_clean_v01("  NOT&nbsp;good!!!  ") == "NOT good!!!")
    info["html_entity_decoding"] = (
        sentiment_clean_v01("  He&#39;s  good &amp; honest. ") == "He's good & honest.")
    info["ready"] = bool(good and info["minimal_clean_preserves_negators_and_case"]
                         and info["html_entity_decoding"])
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="DMC project root")
    ap.add_argument("--config", type=Path, help="Explicit design JSON; defaults to config/phase6s_design_freeze_v01.json")
    ap.add_argument("--audit", type=Path, help="Phase 6A readiness audit JSON; defaults to reports/phase6a_sentiment_readiness_v01/audit.json")
    ap.add_argument("--master", type=Path, help="Canonical master override, if unchanged relative to frozen configuration")
    ap.add_argument("--review-csv", type=Path, help="Raw review CSV override, if unchanged and matching source hash")
    ap.add_argument("--output-dir", type=Path, help="Only new 6S report files are written here")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    config_path = args.config.resolve() if args.config else root / "config" / "phase6s_design_freeze_v01.json"
    audit_path = args.audit.resolve() if args.audit else root / "reports" / "phase6a_sentiment_readiness_v01" / "audit.json"
    out = args.output_dir.resolve() if args.output_dir else root / "reports" / "phase6s" / "v01_preflight"
    if not config_path.is_file():
        print(f"ERROR: missing design freeze: {config_path}", file=sys.stderr)
        return 2
    if not audit_path.is_file():
        print(f"ERROR: missing earlier audit JSON: {audit_path}", file=sys.stderr)
        return 2
    config, audit = read_json(config_path), read_json(audit_path)
    frozen = config["source"]
    raw_path = args.review_csv.resolve() if args.review_csv else root / frozen["review_csv_relative_path"]
    master_path = args.master.resolve() if args.master else root / frozen["master_relative_path"]
    if not raw_path.is_file() or not master_path.is_file():
        print("ERROR: raw CSV or canonical master not found. Supply --review-csv and/or --master.", file=sys.stderr)
        print(f"Review CSV: {raw_path}; master: {master_path}", file=sys.stderr)
        return 2

    print("DMC Phase 6S v0.1 — FROZEN READ-ONLY PREFLIGHT")
    print("Loading canonical film IDs...")
    try:
        master_ids, master = load_master_ids(master_path)
    except Exception as exc:
        print(f"ERROR: cannot read master: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("Reading full pinned review archive and deduplicating by review ID...")
    try:
        review = scan_reviews(raw_path, master_ids)
    except Exception as exc:
        print(f"ERROR: cannot inspect reviews: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("Hashing raw source and checking prior pipeline files...")
    csv_hash = sha256_file(raw_path)
    design_hash = sha256_file(config_path)
    prior = verify_prior_code(root, audit)
    print("Checking TextBlob and VADER on synthetic fixed expressions...")
    models = model_fixture_checks()

    checks: dict[str, bool] = {}
    def check(name: str, value: bool) -> None:
        checks[name] = bool(value)

    aud = audit.get("review_dataset", {})
    audit_m = audit.get("canonical_master", {})
    check("pinned_csv_sha256", csv_hash == frozen["expected_sha256"] == aud.get("sha256"))
    check("expected_csv_rows", review["counts"].get("raw_rows", 0) == frozen["expected_rows"])
    check("expected_distinct_rows", review["counts"].get("distinct_review_rows", 0) == frozen["expected_distinct_reviews"])
    check("expected_duplicate_review_ids", review["counts"].get("duplicate_review_ids", 0) == frozen["expected_duplicate_ids"])
    check("no_conflicting_duplicates", review["counts"].get("conflicting_duplicate_ids", 0) == frozen["expected_conflicting_duplicates"])
    check("no_missing_review_ids", review["counts"].get("missing_review_id_rows", 0) == 0)
    check("expected_nonempty_text_rows", review["counts"].get("nonempty_review_text_rows", 0) == frozen["expected_nonempty_text_reviews"])
    check("no_cleaned_empty_canonical_text", review["canonical_counts"].get("cleaned_empty_text_rows", 0) == 0)
    check("canonical_master_row_count", master["row_count"] == frozen["expected_canonical_films"] == audit_m.get("rows"))
    check("canonical_unique_ids", master["unique_film_id_count"] == frozen["expected_canonical_films"] and master["blank_film_id_count"] == 0)
    check("canonical_film_coverage", review["canonical_films_with_text"] == frozen["expected_canonical_films_with_text"])
    check("canonical_ge5", review["canonical_films_ge5_text_reviews"] == frozen["expected_canonical_films_ge5_text_reviews"])
    check("canonical_top_ge3", review["canonical_films_ge3_top_critic_text_reviews"] == frozen["expected_canonical_films_ge3_top_critic_text_reviews"])
    check("complete_binary_reference_labels", review["counts"].get("state_sentiment_comparable", 0) == frozen["expected_distinct_reviews"])
    check("zero_state_sentiment_disagreements", review["counts"].get("state_sentiment_disagreements", 0) == 0)
    check("frozen_phase6a_source_inventory", prior["all_present_and_unchanged"])
    check("both_sentiment_libraries_ready", models["ready"])

    runtime_versions = {"python": sys.version.split()[0]}
    for pkg in ("pandas", "pyarrow", "textblob", "vaderSentiment"):
        try:
            runtime_versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            runtime_versions[pkg] = None

    report = {
        "phase": "6S", "version": "v0.1", "status": "GO_FOR_V02_DUAL_SCORING" if all(checks.values()) else "HOLD_FIX_PREFLIGHT_BLOCKERS",
        "runtime_versions": runtime_versions,
        "design_config_path": str(config_path), "design_config_sha256": design_hash,
        "review_source_path": str(raw_path), "review_source_sha256": csv_hash,
        "canonical_master_path": str(master_path), "prior_audit_path": str(audit_path),
        "checks": checks, "failed_checks": [name for name, ok in checks.items() if not ok],
        "canonical_master": master, "review_diagnostics": review,
        "prior_phase6a_source_verification": prior, "synthetic_model_fixtures": models,
        "warnings": [
            "Historical text excerpts are post-outcome measurements, not pre-release predictors.",
            "Fresh/Rotten and scoreSentiment are correlated label fields, not independent validation.",
            "Review dates (especially 1800 placeholders) are not reliable substitutes for film release years.",
            "Sentiment is scored from excerpts; mixed tone and movie subject-matter can affect accuracy.",
            "Analyst must still review Phase 6A function bodies before v0.2 reuses shared code.",
            "The current preflight makes no sentiment claims about actual films."
        ],
        "data_handling": "AGGREGATES_AND_SYNTHETIC_FIXTURES_ONLY_NO_RAW_TEXT_OR_REVIEW_IDS"
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "DMC PHASE 6S v0.1 — DESIGN-FROZEN PREFLIGHT",
        f"STATUS: {report['status']}",
        f"Frozen config SHA-256: {design_hash}",
        f"Raw source SHA-256 matches archive: {checks['pinned_csv_sha256']}",
        f"Canonical master films: {master['row_count']:,}",
        f"Distinct archive reviews: {review['counts'].get('distinct_review_rows', 0):,}",
        f"Canonical reviews eligible for scoring: {review['canonical_counts'].get('score_eligible_review_rows', 0):,}",
        f"Canonical films with text: {review['canonical_films_with_text']:,}",
        f"Canonical films with >=5 text reviews: {review['canonical_films_ge5_text_reviews']:,}",
        f"Canonical films with >=3 top critic text reviews: {review['canonical_films_ge3_top_critic_text_reviews']:,}",
        f"Archived Fresh/Rotten versus scoreSentiment disagreements: {review['counts'].get('state_sentiment_disagreements', 0):,}",
        "Failed checks: " + (", ".join(report["failed_checks"]) if report["failed_checks"] else "NONE"),
        "No real critic reviews were sentiment-scored in this preflight.",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Report:", out / "report.json")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
