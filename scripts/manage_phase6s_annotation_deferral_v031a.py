#!/usr/bin/env python3
"""Append-only, reversible Phase 6S human-annotation deferral addendum.

This tool never reads or writes raw reviews or private coder sheets. It does not
change the frozen v0.1/v0.2/v0.3/annotation-QA v0.3.1 research artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

POLICY = Path('config/phase6s_v031a_annotation_deferral_policy.json')
DESIGN = Path('config/phase6s_design_freeze_v01.json')
V03_SPEC = Path('config/phase6s_v03_validation_spec.json')
V03_REPORT = Path('reports/phase6s/v03_validation/report.json')
CODEBOOK = Path('config/phase6s_annotation_codebook_v031.json')
QA_REPORT = Path('reports/phase6s/v031_annotation_qa/report.json')
REGISTRY = Path('data/processed/phase6s_v03_blind_sample_registry.parquet')
STATES = {
    'defer': 'ANNOTATION_DEFERRED_COMPUTATIONAL_ONLY',
    'resume': 'ANNOTATION_RESUMED_HUMAN_VALIDATION_PENDING',
    'register-qa-single': 'SINGLE_CODER_QA_COMPLETE_UNVALIDATED',
    'register-qa-dual': 'DUAL_CODER_QA_COMPLETE_RELIABILITY_PENDING',
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify_frozen_inputs(root: Path) -> dict:
    policy = read_json(root / POLICY)
    design_path, spec_path, report_path = root / DESIGN, root / V03_SPEC, root / V03_REPORT
    if sha256(design_path) != policy['original_design_sha256']:
        raise ValueError('Frozen v0.1 design SHA-256 mismatch; refusing to proceed')
    if sha256(spec_path) != policy['original_v03_spec_sha256']:
        raise ValueError('Frozen v0.3 spec SHA-256 mismatch; refusing to proceed')
    design = read_json(design_path)
    spec = read_json(spec_path)
    report = read_json(report_path)
    if report['status'] != policy['expected_v03_status'] or report['input_hashes']['v03_spec'] != sha256(spec_path):
        raise ValueError('v0.3 report missing PASS status or inconsistent spec hash')
    sample = policy['frozen_annotation_sample']
    coding = design['validation']['manual_coding']
    sp = report['sample_plan']
    checks = (
        coding['planned_total_reviews'] == sample['unique_reviews'],
        coding['planned_double_coded_reviews'] == sample['double_coded_assignments'],
        coding['selection_seed'] == sample['seed'],
        sp['sample_n'] == sample['unique_reviews'],
        sp['double_coded_n'] == sample['double_coded_assignments'],
        sp['seed'] == sample['seed'],
        sp['strata_nonempty'] == sample['strata'],
        report['n_review_scores'] == policy['expected_review_count'],
        report['n_films_with_text'] == policy['expected_canonical_films_with_text'],
        spec['expected_review_rows'] == policy['expected_review_count'],
        report['output_paths']['sample_registry'] == REGISTRY.as_posix(),
        sha256(root / REGISTRY) == report['output_sha256']['sample_registry'],
    )
    if not all(checks):
        raise ValueError('Frozen sample or review metadata differ from v0.3; refusing to proceed')
    if (root / CODEBOOK).exists() and sha256(root / CODEBOOK) != policy['optional_existing_annotation_codebook_sha256']:
        raise ValueError('Existing annotation codebook hash differs from frozen v0.3.1')
    return {
        'policy_sha256': sha256(root / POLICY),
        'design_sha256': sha256(design_path),
        'v03_spec_sha256': sha256(spec_path),
        'v03_report_sha256': sha256(report_path),
        'sample_registry_sha256': sha256(root / REGISTRY),
        'existing_v031_codebook_present': (root / CODEBOOK).exists(),
    }


def read_events(events_dir: Path, expected_policy_sha: str, pinned_report_sha: str, pinned_registry_sha: str) -> list[dict]:
    if not events_dir.exists():
        return []
    names = sorted(events_dir.glob('event-*.json'))
    history = []
    prev_hash = None
    for i, path in enumerate(names, start=1):
        if path.name != f'event-{i:06}.json':
            raise ValueError('Nonsequential event ledger or unrecognized event name')
        obj = read_json(path)
        if (obj.get('event_number') != i or obj.get('previous_event_sha256') != prev_hash
                or obj.get('policy_sha256') != expected_policy_sha):
            raise ValueError('Annotation status ledger integrity check failed')
        if obj.get('action') not in STATES or obj.get('resulting_status') != STATES[obj['action']]:
            raise ValueError('Unrecognized ledger action or state')
        prior = history[-1]['resulting_status'] if history else None
        if not allowed_action(prior, obj['action']):
            raise ValueError('Illegal state transition in existing ledger')
        if obj.get('v03_report_sha256') != pinned_report_sha or obj.get('sample_registry_sha256') != pinned_registry_sha:
            raise ValueError('Ledger is pinned to different v0.3 inputs')
        prev_hash = sha256(path)
        obj['event_sha256'] = prev_hash
        history.append(obj)
    return history


def allowed_action(prior: str | None, action: str) -> bool:
    if action == 'defer':
        return prior in (None, STATES['resume'])
    if action == 'resume':
        return prior in (STATES['defer'], STATES['register-qa-single'])
    if action == 'register-qa-single':
        return prior == STATES['resume']
    if action == 'register-qa-dual':
        return prior == STATES['resume']
    return False


def qualified_qa(root: Path) -> tuple[str, str]:
    path = root / QA_REPORT
    qa = read_json(path)
    status = qa.get('status')
    if qa.get('mode') != 'final' or status not in (
        'PASS_SINGLE_CODER_ONLY', 'PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED'
    ):
        raise ValueError('Only final, passing annotation QA can be registered')
    if qa.get('frozen_sample_n') != 400 or qa.get('frozen_double_coded_n') != 80 or qa.get('frozen_strata_n') != 8:
        raise ValueError('Annotation QA does not match frozen 400/80/eight-stratum design')
    if qa.get('errors') or qa.get('incomplete_rows_total'):
        raise ValueError('Annotation QA has errors or incomplete rows')
    codebook = root / CODEBOOK
    if not codebook.exists() or qa.get('codebook_sha256') != sha256(codebook):
        raise ValueError('Annotation QA codebook integrity mismatch')
    return ('register-qa-single' if status == 'PASS_SINGLE_CODER_ONLY'
            else 'register-qa-dual', sha256(path))


def snapshot(history: list[dict], checks: dict) -> dict:
    last = history[-1] if history else None
    current = last['resulting_status'] if last else 'NO_ANNOTATION_DEFERRAL_DECISION_RECORDED'
    return {
        'phase': '6S', 'version': 'v0.3.1a', 'annotation_status': current,
        'event_count': len(history), 'last_event_timestamp_utc': last['timestamp_utc'] if last else None,
        'last_event_sha256': last['event_sha256'] if last else None,
        'v03_prerequisites': 'VERIFIED', 'checks': checks,
        'frozen_sample': {'reviews': 400, 'additional_double_coder_assignments': 80,
                          'strata': 8, 'seed': 6202601},
        'computational_post_outcome_analysis_allowed': True,
        'human_ground_truth_accuracy_established': False,
        'inter_annotator_reliability_established': False,
        'claims_restriction': 'Algorithm-estimated sentiment, model disagreement and descriptive RT-verdict concordance only; later film-level associations are observational and must be model-specific and sensitivity-tested.',
        'frozen_earlier_artifacts_modified': False,
        'note': 'Resume and subsequent annotation QA do not prove human-validation accuracy. Later reliability/adjudication and design-weighted comparison require separate preregistered outputs.'
    }


def append_event(root: Path, history: list[dict], checks: dict, action: str, qa_sha: str | None = None) -> tuple[list[dict], Path]:
    prior = history[-1]['resulting_status'] if history else None
    if not allowed_action(prior, action):
        raise ValueError(f'Illegal or duplicate transition: {prior} -> {action}')
    outdir = root / 'reports/phase6s/v031a_annotation_status/events'
    outdir.mkdir(parents=True, exist_ok=True)
    index = len(history) + 1
    previous_file = outdir / f'event-{index-1:06}.json'
    obj = {
        'phase': '6S', 'version': 'v0.3.1a', 'event_number': index,
        'action': action, 'resulting_status': STATES[action],
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'policy_sha256': checks['policy_sha256'],
        'v03_report_sha256': checks['v03_report_sha256'],
        'sample_registry_sha256': checks['sample_registry_sha256'],
        'previous_event_sha256': sha256(previous_file) if history else None,
        'annotation_qa_report_sha256': qa_sha,
        'privacy': 'NO_TEXT_NO_REVIEW_IDS_NO_INDIVIDUAL_ANNOTATIONS'
    }
    dest = outdir / f'event-{index:06}.json'
    # Exclusive-create makes every historical decision immutable by this tool.
    with dest.open('x', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write('\n')
    event_hash = sha256(dest)
    obj['event_sha256'] = event_hash
    return history + [obj], dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--action', choices=['defer', 'resume', 'register-qa', 'status'], required=True)
    opts = ap.parse_args(argv)
    try:
        root = opts.root.resolve()
        checks = verify_frozen_inputs(root)
        directory = root / 'reports/phase6s/v031a_annotation_status'
        history = read_events(directory / 'events', checks['policy_sha256'], checks['v03_report_sha256'], checks['sample_registry_sha256'])
        if opts.action != 'status':
            action, qa_sha = opts.action, None
            if action == 'register-qa':
                action, qa_sha = qualified_qa(root)
            history, path = append_event(root, history, checks, action, qa_sha)
            # Mutable convenience view, reconstructable from immutable event files.
            directory.mkdir(parents=True, exist_ok=True)
            import os, tempfile
            with tempfile.NamedTemporaryFile('w', dir=directory, delete=False,
                                             encoding='utf-8', suffix='.json') as tmp:
                json.dump(snapshot(history, checks), tmp, indent=2, sort_keys=True)
                tmp.write('\n')
                temp_path = Path(tmp.name)
            os.replace(temp_path, directory / 'status.json')
            print('Recorded immutable event:', path)
        result = snapshot(history, checks)
        print(json.dumps({'status': result['annotation_status'],
                          'event_count': result['event_count'],
                          'computational_analysis_allowed': result['computational_post_outcome_analysis_allowed'],
                          'human_accuracy_claim_authorized': result['human_ground_truth_accuracy_established'],
                          'event_ledger_verified': True}, indent=2))
        return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f'FAIL_V031A_ANNOTATION_STATUS: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
