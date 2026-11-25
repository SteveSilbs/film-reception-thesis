#!/usr/bin/env python3
"""Read-only package SHA-256 and frozen-governance verifier for Chapter2.2 v0.8."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def run(root):
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for filename, expected in m['sha256'].items():
        p=root/filename
        if not p.is_file() or sha(p)!=expected:
            raise RuntimeError(f'Missing or changed file: {filename}')
    with (root/'tables/validation_model_comparison.csv').open(newline='') as fp:
        vals=list(csv.DictReader(fp))
    with (root/'tables/train_only_svr_uncertainty.csv').open(newline='') as fp:
        gains=list(csv.DictReader(fp))
    assert len(vals)==len(gains)==4
    assert all(v['final_test_scored_by_v04']=='False' and v['historically_prerelease_text']=='False' for v in vals)
    assert all(g['promote_model']=='False' and g['frozen_reference']=='char_wb_3to5_Ridge_alpha10_v04' for g in gains)
    for g in gains:
        assert float(g['point_gain_pct'])<1.0
    with (root/'sources/v07/closeout_decisions.json').open() as fp:
        d=json.load(fp)
    assert d['status']=='TRAIN_ONLY_REFERENCE_FREEZE_NO_NEW_MODEL'
    assert all(not x['model_promotion'] for x in d['recommendations'])
    print(json.dumps({'status':'PASS_V08_REPORTING_CLOSEOUT_VERIFY',
       'hashed_files_verified':len(m['sha256']),'four_targets':True,
       'reference_retained_all_targets':True,'final_test_not_scored_by_new_work':True,
       'historical_prerelease_provenance_certified':False},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'))
    args=p.parse_args();run(args.root.resolve())
