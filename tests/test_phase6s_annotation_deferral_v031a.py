"""Synthetic fixtures only. No private annotation sheets or real reviews required."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

PKG = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('phase6s_deferral', PKG / 'scripts/manage_phase6s_annotation_deferral_v031a.py')
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)
SOURCE = PKG / 'tests/fixtures'


def prepare(tmp_path):
    root = tmp_path / 'repo'
    for relative, src in [
        ('config/phase6s_design_freeze_v01.json', SOURCE / 'phase6s_v031a_design_v01.json'),
        ('config/phase6s_v03_validation_spec.json', SOURCE / 'phase6s_v031a_spec_v03.json'),
        ('config/phase6s_v031a_annotation_deferral_policy.json', PKG / 'config/phase6s_v031a_annotation_deferral_policy.json'),
        ('config/phase6s_annotation_codebook_v031.json', SOURCE / 'phase6s_v031a_codebook_v031.json'),
        ('reports/phase6s/v03_validation/report.json', SOURCE / 'phase6s_v031a_report_v03.json'),
    ]:
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)
    registry = root / mod.REGISTRY
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_bytes(b'synthetic fake sample-registry marker')
    report_file = root / mod.V03_REPORT
    report = json.loads(report_file.read_text())
    report['output_sha256']['sample_registry'] = mod.sha256(registry)
    report_file.write_text(json.dumps(report, indent=2) + '\n')
    return root


def do(root, action):
    return mod.main(['--root', str(root), '--action', action])


def test_frozen_fixtures_and_status_no_write(tmp_path):
    root = prepare(tmp_path)
    assert mod.verify_frozen_inputs(root)['existing_v031_codebook_present'] is True
    assert do(root, 'status') == 0
    assert not (root / 'reports/phase6s/v031a_annotation_status').exists()


def test_deferral_and_resume_are_append_only(tmp_path):
    root = prepare(tmp_path)
    assert do(root, 'defer') == 0
    events = root / 'reports/phase6s/v031a_annotation_status/events'
    old = (events / 'event-000001.json').read_bytes()
    assert do(root, 'defer') == 1
    assert do(root, 'resume') == 0
    assert do(root, 'status') == 0
    assert (events / 'event-000001.json').read_bytes() == old
    files = sorted(events.glob('*.json'))
    assert len(files) == 2
    s = json.loads((root / 'reports/phase6s/v031a_annotation_status/status.json').read_text())
    assert s['annotation_status'] == mod.STATES['resume']
    assert s['human_ground_truth_accuracy_established'] is False
    assert s['inter_annotator_reliability_established'] is False


def test_can_defer_again_after_resuming(tmp_path):
    root = prepare(tmp_path)
    assert do(root, 'defer') == 0
    assert do(root, 'resume') == 0
    assert do(root, 'defer') == 0
    assert len(list((root / 'reports/phase6s/v031a_annotation_status/events').glob('*.json'))) == 3


def test_qa_registration_requires_completed_and_still_not_truth(tmp_path):
    root = prepare(tmp_path)
    assert do(root, 'defer') == 0
    assert do(root, 'register-qa') == 1  # no QA and no resumption
    assert do(root, 'resume') == 0
    qa_path = root / mod.QA_REPORT
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa = {'status': 'PASS_SINGLE_CODER_ONLY', 'mode': 'final',
          'frozen_sample_n': 400, 'frozen_double_coded_n': 80, 'frozen_strata_n': 8,
          'codebook_sha256': mod.sha256(root / mod.CODEBOOK),
          'incomplete_rows_total': 0, 'errors': []}
    qa_path.write_text(json.dumps(qa))
    assert do(root, 'register-qa') == 0
    s = json.loads((root / 'reports/phase6s/v031a_annotation_status/status.json').read_text())
    assert s['annotation_status'] == mod.STATES['register-qa-single']
    assert s['human_ground_truth_accuracy_established'] is False
    assert do(root, 'resume') == 0  # future second coder may participate
    qa['status'] = 'PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED'
    qa_path.write_text(json.dumps(qa))
    assert do(root, 'register-qa') == 0
    s = json.loads((root / 'reports/phase6s/v031a_annotation_status/status.json').read_text())
    assert s['annotation_status'] == mod.STATES['register-qa-dual']
    assert not s['inter_annotator_reliability_established']


def test_reject_bad_annotation_qa(tmp_path):
    root = prepare(tmp_path)
    do(root, 'defer'); do(root, 'resume')
    p = root / mod.QA_REPORT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'status':'PASS_DRAFT_QA', 'mode':'draft'}))
    assert do(root, 'register-qa') == 1


def test_tampered_event_fails_integrity(tmp_path):
    root = prepare(tmp_path)
    assert do(root, 'defer') == 0
    assert do(root, 'resume') == 0
    p = root / 'reports/phase6s/v031a_annotation_status/events/event-000001.json'
    p.write_text(p.read_text().replace('ANNOTATION_DEFERRED_COMPUTATIONAL_ONLY', 'REPLACED'))
    assert do(root, 'status') == 1


def test_tampered_design_rejected(tmp_path):
    root = prepare(tmp_path)
    (root / mod.DESIGN).write_text('{}')
    assert do(root, 'defer') == 1


def test_tampered_codebook_rejected(tmp_path):
    root = prepare(tmp_path)
    (root / mod.CODEBOOK).write_text('{}')
    assert do(root, 'defer') == 1


def test_frozen_registry_mismatch_rejected(tmp_path):
    root = prepare(tmp_path)
    (root / mod.REGISTRY).write_bytes(b'mutated')
    assert do(root, 'defer') == 1


def test_no_private_files_created(tmp_path):
    root = prepare(tmp_path)
    assert do(root, 'defer') == 0
    assert not (root / 'data/private').exists()
    report = (root / 'reports/phase6s/v031a_annotation_status/status.json').read_text()
    assert 'excerpt_text' not in report and 'annotation_id' not in report


def test_two_coder_qa_does_not_permit_gold_claim(tmp_path):
    root = prepare(tmp_path)
    do(root, 'defer'); do(root, 'resume')
    p = root / mod.QA_REPORT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'status':'PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED',
                             'mode':'final','frozen_sample_n':400,'frozen_double_coded_n':80,
                             'frozen_strata_n':8,'codebook_sha256':mod.sha256(root / mod.CODEBOOK),
                             'errors':[],'incomplete_rows_total':0}))
    assert do(root, 'register-qa') == 0
    s = json.loads((root / 'reports/phase6s/v031a_annotation_status/status.json').read_text())
    assert s['human_ground_truth_accuracy_established'] is False
    assert s['annotation_status'] == mod.STATES['register-qa-dual']
