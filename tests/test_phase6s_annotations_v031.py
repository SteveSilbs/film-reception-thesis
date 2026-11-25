"""Pure synthetic tests: no real archived reviews or annotation IDs are used."""
from __future__ import annotations
import csv
import importlib.util
from pathlib import Path
import sys

MOD_PATH = Path(__file__).resolve().parents[1] / "scripts/validate_phase6s_annotations_v031.py"
spec = importlib.util.spec_from_file_location("dmc_annotation_v031", MOD_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def row(k="S0001", text="A very well-made film.", stance="positive", confidence="3", irony="no", topic="no", unknown="no", notes=""):
    return dict(zip(mod.FIELDS, [k, text, stance, confidence, irony, topic, unknown, notes]))


def sheet(path, rows, headers=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers or mod.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_valid_full_positive_and_negative():
    for stance in ("positive", "negative", "neutral_mixed"):
        errs, incomplete = mod.validate_annotation_row(row(stance=stance), 2, "final")
        assert not errs and not incomplete


def test_uninterpretable_valid_only_when_label_confidence_empty():
    r = row(stance="", confidence="", unknown="yes", notes="Only synopsis; no verdict")
    assert mod.validate_annotation_row(r, 2, "final") == ([], False)
    r["human_stance"] = "neutral_mixed"
    errors, _ = mod.validate_annotation_row(r, 2, "final")
    assert any(e["code"] == "uninterpretable_conflicts_with_label" for e in errors)


def test_yes_no_and_numeric_binary_codes_rejected():
    r = row(irony="1", topic="0", unknown="no")
    errors, _ = mod.validate_annotation_row(r, 2, "final")
    assert sum(e["code"] == "invalid_flag_use_yes_no" for e in errors) == 2
    r = row(stance="1", confidence="yes")
    errors, _ = mod.validate_annotation_row(r, 2, "final")
    assert {e["code"] for e in errors} >= {"invalid_stance_use_exact_label", "invalid_confidence_use_1_2_3"}


def test_draft_allows_missing_fields_but_final_rejects():
    r = row(stance="", confidence="", irony="", topic="", unknown="")
    errors, incomplete = mod.validate_annotation_row(r, 2, "draft")
    assert not errors and incomplete
    errors, incomplete = mod.validate_annotation_row(r, 2, "final")
    assert errors and incomplete


def test_uninterpretable_requires_note_in_final():
    r = row(stance="", confidence="", unknown="yes", notes="")
    assert mod.validate_annotation_row(r, 2, "draft")[0] == []
    errs, _ = mod.validate_annotation_row(r, 2, "final")
    assert any(e["code"] == "uninterpretable_requires_explanatory_note" for e in errs)


def test_valid_frozen_primary_sheet(tmp_path):
    p = tmp_path / "coder_a.csv"
    ids = {f"S{i:04d}" for i in range(1, 401)}
    sheet(p, [row(k=f"S{i:04d}") for i in range(1, 401)])
    out = mod.validate_csv(p, ids, "final", "coder_a")
    assert out["rows"] == 400 and not out["errors"] and out["incomplete_rows"] == 0


def test_detect_duplicate_and_unknown_id_without_exporting_text(tmp_path):
    p = tmp_path / "coder_a.csv"
    sheet(p, [row(k="S0001", text="private hypothetical text"), row(k="S0001", text="different private text")])
    out = mod.validate_csv(p, {"S0001", "S0002"}, "draft", "coder_a")
    assert any(e["code"] == "duplicate_annotation_id" for e in out["errors"])
    assert any(e["code"] == "sheet_id_set_must_match_frozen_registry" for e in out["errors"])
    assert "private hypothetical text" not in str(out["errors"])


def test_wrong_column_order_fails(tmp_path):
    p = tmp_path / "coder_a.csv"
    heads = mod.FIELDS[:]
    heads[0], heads[1] = heads[1], heads[0]
    sheet(p, [], headers=heads)
    out = mod.validate_csv(p, {"S0001"}, "final", "coder_a")
    assert out["errors"][0]["code"] == "header_must_equal_original_eight_columns_in_order"


def test_no_notes_or_excerpt_content_leaks_from_row_qa():
    r = row(text="confidential excerpt", stance="BAD LABEL", notes="private note")
    errors, incomplete = mod.validate_annotation_row(r, 3, "final")
    assert errors
    assert "confidential" not in str(errors) and "private note" not in str(errors)


def test_coder_b_sheet_80_rows_and_no_double_code_id_changes(tmp_path):
    p = tmp_path / "coder_b.csv"
    ids = {f"S{i:04d}" for i in range(1, 81)}
    sheet(p, [row(k=f"S{i:04d}") for i in range(1, 81)])
    out = mod.validate_csv(p, ids, "final", "coder_b")
    assert len(out["data"]) == 80 and out["errors"] == []


def test_csv_unquoted_comma_reports_code_only(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text(",".join(mod.FIELDS) + "\n" + "S0001,raw,unquoted,comma,positive,3,no,no,no,\n", encoding="utf-8")
    out = mod.validate_csv(p, {"S0001"}, "final", "coder_a")
    assert any(e["code"] == "malformed_csv_row_or_unquoted_comma" for e in out["errors"])


def test_no_raw_text_in_report_metadata():
    rpt = {"errors": [mod.issue("error", "invalid_flag_use_yes_no", 25, "topic_negativity")]}
    assert "excerpt_text" not in str(rpt)



def test_end_to_end_synthetic_freeze_and_privacy(tmp_path):
    import hashlib
    import json
    import shutil
    root = tmp_path
    (root / "config").mkdir()
    (root / "reports/phase6s/v03_validation").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "data/private/phase6s_v03").mkdir(parents=True)
    cb_source = Path(__file__).resolve().parents[1] / "config/phase6s_annotation_codebook_v031.json"
    shutil.copyfile(cb_source, root / "config/phase6s_annotation_codebook_v031.json")
    design_path = root / "config/phase6s_design_freeze_v01.json"
    design_path.write_text(json.dumps({"validation": {"manual_coding": {
        "planned_total_reviews": 400, "planned_double_coded_reviews": 80,
        "selection_seed": 6202601, "target_per_stratum_if_available": 50
    }}}), encoding="utf-8")
    spec_path = root / "config/phase6s_v03_validation_spec.json"
    spec_content = {
        "outputs": {"report_directory": "reports/phase6s/v03_validation",
                    "sample_registry_parquet": "data/processed/phase6s_v03_blind_sample_registry.parquet"},
        "v02_report_pins": {"design_v01_sha256": mod.digest_file(design_path)}
    }
    spec_path.write_text(json.dumps(spec_content), encoding="utf-8")
    reg = root / "data/processed/phase6s_v03_blind_sample_registry.parquet"
    reg.write_bytes(b"synthetic frozen registry placeholder - NOT real parquet")
    report_path = root / "reports/phase6s/v03_validation/report.json"
    report_path.write_text(json.dumps({
        "status": "PASS_V03_VALIDATION_AND_BLIND_SAMPLE",
        "input_hashes": {"v03_spec": mod.digest_file(spec_path)},
        "sample_plan": {"sample_n": 400, "double_coded_n": 80, "seed": 6202601},
        "output_sha256": {"sample_registry": mod.digest_file(reg)}
    }), encoding="utf-8")
    a_path = root / "data/private/phase6s_v03/coder_a_blinded_annotation.csv"
    b_path = root / "data/private/phase6s_v03/coder_b_blinded_annotation.csv"
    a_rows = [row(k=f"S{i:04d}", text=f"Imaginary sample film #{i}: pleasant visuals") for i in range(1, 401)]
    sheet(a_path, a_rows)
    sheet(b_path, a_rows[:80])
    ids = {f"S{i:04d}" for i in range(1, 401)}
    b_ids = {f"S{i:04d}" for i in range(1, 81)}
    fake_registry_reader = lambda p: (ids, b_ids, {f"cell{i}":50 for i in range(8)})
    result = mod.audit(root, "final", registry_reader=fake_registry_reader)
    assert result["status"] == "PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED"
    assert result["coder_checks"][0]["rows"] == 400
    assert result["coder_checks"][1]["rows"] == 80
    assert "pleasant visuals" not in json.dumps(result)
    assert "S0001" not in json.dumps(result)
    expected_a_bytes = a_path.read_bytes()
    mod.save_report(root, result, root / "reports/phase6s/v031_annotation_qa/report.json")
    assert a_path.read_bytes() == expected_a_bytes  # never rewrite inputs
    b_rows = a_rows[:80]
    b_rows[0] = row(k="S0001", text="Text replaced in coder B sheet")
    sheet(b_path, b_rows)
    mismatch = mod.audit(root, "draft", registry_reader=fake_registry_reader)
    assert mismatch["status"] == "FAIL_ANNOTATION_QA"
    assert any(e["code"] == "coder_excerpt_mismatch_on_double_coded_review" for e in mismatch["errors"])
    assert "Text replaced" not in json.dumps(mismatch)
    # Generator always writes a blank coder B sheet, so explicit single-coder
    # mode must succeed without deleting or changing that sheet.
    sheet(b_path, [row(k=f"S{i:04d}", stance="", confidence="", irony="", topic="", unknown="") for i in range(1, 81)])
    single = mod.audit(root, "final", skip_b=True, registry_reader=fake_registry_reader)
    assert single["status"] == "PASS_SINGLE_CODER_ONLY"
    assert b_path.exists()

