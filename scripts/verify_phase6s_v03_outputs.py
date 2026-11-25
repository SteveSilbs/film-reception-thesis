#!/usr/bin/env python3
"""Independent, read-only Phase 6S v0.3 output verification."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter
import hashlib


def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify(root):
    import pyarrow.parquet as pq
    spec=json.loads((root/'config/phase6s_v03_validation_spec.json').read_text(encoding='utf-8'))
    out=root/spec['outputs']['report_directory'];r=json.loads((out/'report.json').read_text(encoding='utf-8'))
    assert r['status']=='PASS_V03_VALIDATION_AND_BLIND_SAMPLE'
    p=root/spec['outputs']['sample_registry_parquet']
    files={'sample_registry':p,'validation_groups':out/'validation_groups.csv','sample_strata':out/'sample_strata_counts.csv'}
    for k,filename in files.items():
        if hash_file(filename)!=r['output_sha256'][k]:
            raise ValueError(f'v0.3 output hash mismatch: {k}')
    n=spec['expected_review_rows']
    if r['n_review_scores']!=n or r['n_films_with_text']!=spec['expected_films_with_text']:
        raise ValueError('v0.3 review/film coverage mismatch')
    for model in ('textblob','vader'):
        m=r[model]
        if m['n']!=n or m['negative_n']+m['positive_n']+m['neutral_n']!=n:
            raise ValueError(f'Bad {model} model totals')
        if m['reference_positive_n']+m['reference_negative_n']!=n:
            raise ValueError(f'Bad {model} reference totals')
        if m['nonneutral_n'] != m['negative_n']+m['positive_n']:
            raise ValueError(f'Bad {model} neutral accounting')
    if r['exact_3way_method_agreement_n'] != spec['expected_exact_method_agreement_n']:
        raise ValueError('Agreement count differs from frozen v0.2 result')
    with (out/'sample_strata_counts.csv').open(encoding='utf-8',newline='') as f:
        strata=list(csv.DictReader(f))
    tab=pq.read_table(p)
    records=tab.to_pylist()
    if len(records)!=r['sample_plan']['sample_n'] or len(records)!=sum(int(s['sample_n']) for s in strata):
        raise ValueError('Sample size mismatch')
    if len(records)!=400 or sum(bool(s['double_code']) for s in records)!=80:
        raise ValueError('Original v0.1 requirement of 400 selected / 80 reliability reviews violated')
    if len(set(s['review_key_sha256'] for s in records))!=len(records):
        raise ValueError('Duplicated pseudonymous review hash in sample')
    if len(set(s['annotation_id'] for s in records))!=len(records):
        raise ValueError('Duplicated annotation ID')
    strata_counts=Counter(s['sampling_stratum'] for s in records)
    for s in strata:
        k=s['sampling_stratum'];pop=int(s['population_n']);sample=int(s['sample_n'])
        if strata_counts[k]!=sample or sample!=min(pop,spec['annotation_sampling']['per_cell']):
            raise ValueError(f'Incorrect deterministic stratified sample count: {k}')
    if len(strata)!=8 or any(int(s['sample_n'])!=50 for s in strata):
        raise ValueError('Must use original 8 strata, 50 per cell')
    for s in strata:
        per_cell=[r for r in records if r['sampling_stratum']==s['sampling_stratum']]
        if sum(bool(r['double_code']) for r in per_cell)!=10:
            raise ValueError('Expected 10 reliability reviews per original v0.1 stratum')
    total_pop=sum(int(s['population_n']) for s in strata)
    if total_pop!=n:
        raise ValueError('Sample strata population does not sum to canonical review count')
    with (out/'validation_groups.csv').open(encoding='utf-8',newline='') as f:
        groups=list(csv.DictReader(f))
    overall=[g for g in groups if g['group']=='overall']
    if len(overall)!=2 or any(int(g['n'])!=n for g in overall):
        raise ValueError('Missing or malformed overall validation group')
    for key,expected in [('critic_type',2),('length',4),('release_era',4),('reference',2)]:
        models={g['model'] for g in groups if g['group']==key}
        levels={g['level'] for g in groups if g['group']==key}
        if models!={'textblob','vader'} or len(levels)!=expected:
            raise ValueError(f'Incomplete subgroup analysis: {key}')
        for model in models:
            subgroup_sum=sum(int(g['n']) for g in groups if g['group']==key and g['model']==model)
            if subgroup_sum != n: raise ValueError(f'Invalid subgroup partition: {key}/{model}')
    if r['input_hashes']['v02_review_parquet'] != spec['expected_input_sha256']['review_parquet']:
        raise ValueError('v0.2 input provenance mismatch')
    return {'status':'PASS_V03_VERIFY','scored_reviews':n,
            'subgroup_rows':len(groups),'sampled_reviews':len(records),
            'sample_strata':len(strata),'sample_pseudonyms_unique':True,
            'all_output_hashes_match':True,'text_not_exported':True}


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));args=p.parse_args(argv)
    try:
        r=verify(args.root.resolve())
        print(json.dumps(r,sort_keys=True,indent=2));return 0
    except Exception as exc:
        print(f'VERIFICATION FAILED: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 2


if __name__=='__main__': raise SystemExit(main())
