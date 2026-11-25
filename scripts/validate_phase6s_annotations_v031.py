#!/usr/bin/env python3
"""Phase 6S v0.3.1 local-only blinded annotation CSV QA.

Validate, NEVER rewrite, frozen 400/80 blinded review annotation sheets.
Only aggregate counts and row-number/error-code diagnostics are emitted.
No excerpts, reviewer identifiers, human notes or annotation IDs in reports.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

FIELDS = ["annotation_id", "excerpt_text", "human_stance", "confidence",
          "irony_suspected", "topic_negativity", "uninterpretable", "notes"]
STANCE = {"positive", "negative", "neutral_mixed"}
YES_NO = {"yes", "no"}
CONFIDENCE = {"1", "2", "3"}
YES_NO_FIELDS = ("irony_suspected", "topic_negativity", "uninterpretable")


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for data in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def issue(kind: str, code: str, row: int | None = None, field: str | None = None) -> dict:
    result = {"level": kind, "code": code}
    if row is not None:
        result["csv_row"] = row
    if field:
        result["field"] = field
    return result


def validate_annotation_row(row: dict, row_number: int, mode: str) -> tuple[list[dict], bool]:
    errors: list[dict] = []
    incomplete = False
    required = ("human_stance", "confidence", *YES_NO_FIELDS)
    values = {k: (row.get(k) or "").strip() for k in FIELDS}
    if not values["annotation_id"]:
        errors.append(issue("error", "missing_annotation_id", row_number, "annotation_id"))
    if not values["excerpt_text"]:
        errors.append(issue("error", "missing_excerpt_text", row_number, "excerpt_text"))

    if values["human_stance"] and values["human_stance"] not in STANCE:
        errors.append(issue("error", "invalid_stance_use_exact_label", row_number, "human_stance"))
    if values["confidence"] and values["confidence"] not in CONFIDENCE:
        errors.append(issue("error", "invalid_confidence_use_1_2_3", row_number, "confidence"))
    for field in YES_NO_FIELDS:
        if values[field] and values[field] not in YES_NO:
            errors.append(issue("error", "invalid_flag_use_yes_no", row_number, field))

    unknown = values["uninterpretable"]
    if unknown == "yes":
        for field in ("human_stance", "confidence"):
            if values[field]:
                errors.append(issue("error", "uninterpretable_conflicts_with_label", row_number, field))
        if not values["notes"]:
            incomplete = True
            if mode == "final":
                errors.append(issue("error", "uninterpretable_requires_explanatory_note", row_number, "notes"))
    elif unknown == "no":
        for field in ("human_stance", "confidence"):
            if not values[field]:
                incomplete = True
                if mode == "final":
                    errors.append(issue("error", "interpretable_requires_stance_and_confidence", row_number, field))
    else:
        incomplete = True

    for field in required:
        if unknown == "yes" and field in ("human_stance", "confidence"):
            continue
        if not values[field]:
            incomplete = True
            if mode == "final":
                errors.append(issue("error", "required_annotation_field_blank", row_number, field))
    return errors, incomplete


def validate_csv(path: Path, expected_ids: set[str], mode: str, role: str) -> dict:
    errors: list[dict] = []
    actual = {}
    incomplete_count = 0
    stance_counts = Counter()
    uninterpretable_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != FIELDS:
            return {"role": role, "rows": 0, "incomplete_rows": 0,
                    "errors": [issue("error", "header_must_equal_original_eight_columns_in_order")],
                    "data": {}, "stance_counts": {}, "uninterpretable_n": 0}
        for csv_row, row in enumerate(reader, start=2):
            # None means a row contained extra delimiter(s).
            if None in row or any(v is None for v in row.values()):
                errors.append(issue("error", "malformed_csv_row_or_unquoted_comma", csv_row))
                continue
            rid = row["annotation_id"]
            if rid in actual:
                errors.append(issue("error", "duplicate_annotation_id", csv_row, "annotation_id"))
            if rid not in expected_ids:
                errors.append(issue("error", "annotation_id_not_in_frozen_sample", csv_row, "annotation_id"))
            actual[rid] = row
            row_errors, incomplete = validate_annotation_row(row, csv_row, mode)
            errors.extend(row_errors)
            if incomplete:
                incomplete_count += 1
            stance = row["human_stance"].strip()
            if stance in STANCE and row["uninterpretable"].strip() == "no":
                stance_counts[stance] += 1
            if row["uninterpretable"].strip() == "yes":
                uninterpretable_count += 1
    if set(actual) != expected_ids:
        errors.append(issue("error", "sheet_id_set_must_match_frozen_registry"))
    if len(actual) != len(expected_ids):
        errors.append(issue("error", "incorrect_number_of_review_rows"))
    return {"role": role, "rows": len(actual), "incomplete_rows": incomplete_count,
            "errors": errors, "data": actual, "stance_counts": dict(sorted(stance_counts.items())),
            "uninterpretable_n": uninterpretable_count}


def registry_snapshot(registry_path: Path) -> tuple[set[str], set[str], dict[str, int]]:
    # Imported only when running with local v0.3 Parquet; no historical files changed.
    import pyarrow.parquet as pq
    table = pq.read_table(registry_path, columns=["annotation_id", "double_code", "sampling_stratum"])
    ids = set()
    secondary = set()
    cells = Counter()
    doubled = Counter()
    for r in table.to_pylist():
        rid = str(r["annotation_id"])
        if not rid or rid in ids:
            raise ValueError("Frozen registry includes missing/duplicate annotation ID")
        ids.add(rid)
        s = r["sampling_stratum"]
        cells[s] += 1
        if r["double_code"]:
            secondary.add(rid)
            doubled[s] += 1
    if len(ids) != 400 or len(secondary) != 80 or len(cells) != 8 or set(cells.values()) != {50} or set(doubled.values()) != {10} or len(doubled) != 8:
        raise ValueError("Frozen 400/80/eight-stratum distribution changed")
    return ids, secondary, dict(cells)


def audit(root: Path, mode: str, a_override: Path | None = None,
          b_override: Path | None = None, skip_b: bool = False,
          registry_reader=registry_snapshot) -> dict:
    root = root.resolve()
    cb = read_json(root / "config/phase6s_annotation_codebook_v031.json")
    if cb["required_columns_in_order"] != FIELDS or cb["sample"]["primary_reviews"] != 400 or cb["sample"]["secondary_reviews"] != 80 or cb["sample"]["selection_seed"] != 6202601:
        raise ValueError("Unexpected v0.3.1 codebook; refuse to reinterpret frozen scheme")
    spec_path = root / "config/phase6s_v03_validation_spec.json"
    spec = read_json(spec_path)
    historical_design = root / "config/phase6s_design_freeze_v01.json"
    if digest_file(historical_design) != spec["v02_report_pins"]["design_v01_sha256"]:
        raise ValueError("Original Phase 6S v0.1 design hash does not match")
    historical_coding = read_json(historical_design)["validation"]["manual_coding"]
    if (historical_coding["planned_total_reviews"] != 400 or historical_coding["planned_double_coded_reviews"] != 80 or
        historical_coding["selection_seed"] != 6202601 or historical_coding["target_per_stratum_if_available"] != 50):
        raise ValueError("Original human sampling plan mismatch")
    report = read_json(root / spec["outputs"]["report_directory"] / "report.json")
    if report.get("status") != "PASS_V03_VALIDATION_AND_BLIND_SAMPLE":
        raise ValueError("Phase 6S v0.3 has not passed")
    if digest_file(spec_path) != report["input_hashes"]["v03_spec"]:
        raise ValueError("Phase 6S v0.3 spec hash changed")
    if report["sample_plan"]["sample_n"] != 400 or report["sample_plan"]["double_coded_n"] != 80 or report["sample_plan"]["seed"] != 6202601:
        raise ValueError("Phase 6S v0.3 report no longer matches frozen sample")
    regpath = root / spec["outputs"]["sample_registry_parquet"]
    if digest_file(regpath) != report["output_sha256"]["sample_registry"]:
        raise ValueError("Phase 6S v0.3 registry hash changed")
    expected_a, expected_b, strata = registry_reader(regpath)
    a = a_override if a_override is not None else root / "data/private/phase6s_v03/coder_a_blinded_annotation.csv"
    b = b_override if b_override is not None else root / "data/private/phase6s_v03/coder_b_blinded_annotation.csv"
    if not a.exists():
        raise FileNotFoundError("Coder A sheet missing; first run the v0.3 private annotation sheet generator")
    checks = [validate_csv(a, expected_a, mode, "coder_a")]
    if b.exists() and not skip_b:
        checks.append(validate_csv(b, expected_b, mode, "coder_b"))
        # Identity and exact excerpt equality: never export excerpts or IDs.
        for rid, row_b in checks[1]["data"].items():
            row_a = checks[0]["data"].get(rid)
            if row_a is not None and row_a["excerpt_text"] != row_b["excerpt_text"]:
                checks[1]["errors"].append(issue("error", "coder_excerpt_mismatch_on_double_coded_review"))
    else:
        if b_override is not None and not skip_b:
            raise FileNotFoundError("Specified coder B sheet missing")
    all_errors = [dict(e, role=part["role"]) for part in checks for e in part["errors"]]
    total_incomplete = sum(part["incomplete_rows"] for part in checks)
    if all_errors:
        status = "FAIL_ANNOTATION_QA"
    elif mode == "draft":
        status = "PASS_DRAFT_QA"  # not a human reliability/accuracy gate
    elif len(checks) == 1:
        status = "PASS_SINGLE_CODER_ONLY"
    else:
        status = "PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED"
    return {
        "phase": "6S", "version": "v0.3.1", "mode": mode, "status": status,
        "frozen_sample_n": 400, "frozen_double_coded_n": 80, "frozen_strata_n": len(strata),
        "codebook_sha256": digest_file(root / "config/phase6s_annotation_codebook_v031.json"),
        "coder_sheets_present": [p["role"] for p in checks],
        "coder_checks": [{"role": c["role"], "rows": c["rows"], "incomplete_rows": c["incomplete_rows"],
                          "uninterpretable_n": c["uninterpretable_n"],
                          "stance_counts": c["stance_counts"], "error_count": len(c["errors"])} for c in checks],
        "incomplete_rows_total": total_incomplete,
        "errors": all_errors,
        "two_coder_reliability_estimated": False,
        "human_model_accuracy_estimated": False,
        "privacy": "AGGREGATE_QA_AND_ROW_NUMBER_ERROR_CODES_ONLY_NO_RAW_EXCERPTS_IDS_OR_NOTES",
        "note": "Passing final QA checks completeness and frozen identities only. Independent reliability, adjudication, and model validation are separate steps."
    }


def save_report(root: Path, report: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                     prefix=".annotation_qa_", suffix=".json", delete=False) as f:
        candidate = Path(f.name)
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(candidate, output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--mode", choices=["draft", "final"], default="draft",
                        help="draft permits blanks; final requires complete, consistent annotation fields")
    parser.add_argument("--coder-a", type=Path, default=None,
                        help="Override coder A CSV path (default data/private/phase6s_v03/...)")
    parser.add_argument("--coder-b", type=Path, default=None,
                        help="Override coder B CSV path (default data/private/phase6s_v03/...)")
    parser.add_argument("--single-coder", action="store_true",
                        help="Validate coder A only; ignore an existing unfinished coder B file (no reliability claim)")
    parser.add_argument("--no-report", action="store_true", help="Do not write aggregate local QA JSON")
    args = parser.parse_args(argv)
    if args.single_coder and args.coder_b is not None:
        parser.error("Cannot use --coder-b with --single-coder")
    try:
        root = args.root.resolve()
        result = audit(root, args.mode, args.coder_a, args.coder_b, skip_b=args.single_coder)
        if not args.no_report:
            report_path = root / "reports/phase6s/v031_annotation_qa/report.json"
            save_report(root, result, report_path)
            print("QA report:", report_path)
        print("DMC PHASE 6S v0.3.1 ANNOTATION QA")
        print("STATUS:", result["status"])
        for c in result["coder_checks"]:
            print(f"{c['role']}: {c['rows']} rows, {c['incomplete_rows']} incomplete, {c['error_count']} errors")
        for error in result["errors"][:20]:
            print(f"  {error['role']} row={error.get('csv_row','sheet')} field={error.get('field','sheet')} code={error['code']}")
        if len(result["errors"]) > 20:
            print(f"  ... {len(result['errors'])-20} further errors are in the JSON QA report")
        return 2 if result["errors"] else 0
    except (OSError, ValueError, KeyError, ImportError, TypeError) as exc:
        # Exception is a high-level file/integrity message; no review text printed.
        print(f"PHASE 6S v0.3.1 FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
