#!/usr/bin/env python3
"""Independent Phase 6S v0.5 audit of pinned inputs and new aggregate outputs."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys
from pathlib import Path

def sha256(p):
    d=hashlib.sha256()
    with p.open('rb') as h:
        for block in iter(lambda:h.read(4*1024*1024),b''):d.update(block)
    return d.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def csvrows(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def verify(root):
    import pandas as pd
    specfile=root/'config/phase6s_v05_robustness_spec.json'
    spec=read(specfile);path=root/spec['outputs']['directory']
    report=read(path/spec['outputs']['report'])
    if report.get('status')!='PASS_V05_ROBUSTNESS_COMPUTATIONAL_ONLY':raise ValueError('v0.5 status failed')
    if report.get('spec_sha256')!=sha256(specfile):raise ValueError('v0.5 configuration changed')
    for name,digest in spec['frozen_hashes'].items():
        p=root/spec['inputs'][name]
        if not p.is_file() or sha256(p)!=digest:raise ValueError('Frozen v0.4 input changed: '+name)
    source=read(root/spec['inputs']['v04_report'])
    if report['v04_report_sha256']!=sha256(root/spec['inputs']['v04_report']):raise ValueError('v0.4 report changed')
    if source.get('status')!='PASS_V04_FILM_LEVEL_OBSERVATIONAL':raise ValueError('v0.4 did not pass')
    files={'s4_era_comparison':2,'s4_heldout':8,'s5_robustness':18,'s3_closeout':None}
    names=spec['outputs']
    for k,num in files.items():
        p=path/names[k]
        if sha256(p)!=report['output_sha256'][k]:raise ValueError('Mismatch output hash '+k)
        if num is not None:
            rows=csvrows(p)
            if len(rows)!=num:raise ValueError('Incorrect result length '+k)
            rfields= {'s4_era_comparison':'s4_era_comparison','s4_heldout':'s4_heldout_cv','s5_robustness':'s5_review_support'}
            if len(report[rfields[k]])!=num:raise ValueError('JSON/CSV cardinality mismatch')
            for a,b in zip(rows,report[rfields[k]]):
                for field,value in b.items():
                    if a[field]==str(value):continue
                    if isinstance(value,(int,float)) and math.isclose(float(a[field]),value,rel_tol=1e-9,abs_tol=1e-9):continue
                    raise ValueError('CSV/JSON disagreement '+k+' '+field)
    s3=read(path/names['s3_closeout'])
    if s3!=report['s3_closeout'] or len(s3['primary_estimates'])!=4:raise ValueError('S3 closeout mismatch')
    if s3['status']!='NOT_ROBUST_IN_V04':raise ValueError('S3 closeout contradicts frozen findings')
    if report['human_annotation_used'] or report['human_accuracy_claimed'] or report['causal_or_prerelease_claimed'] or report['previous_phase_outputs_modified']:
        raise ValueError('Interpretive integrity compromised')
    frame=pd.read_parquet(root/spec['inputs']['v04_frame'])
    if len(frame)!=13180 or not frame.film_id.is_unique or int(frame.review_count.sum())!=949675:raise ValueError('Film frame changed')
    for row in report['reproduced_v04_s4']:
        original=[r for r in source['primary_results'] if r['question']=='S4' and r['period']==row['period'] and r['model']==row['model']]
        if len(original)!=1 or not math.isclose(row['slope'],original[0]['estimate'],abs_tol=1e-8):
            raise ValueError('v0.4 slope failed reproduction')
    for r in report['s4_era_comparison']:
        if r['bootstrap_reps']!=999 or r['n_discovery']!=8501 or r['n_replication']!=4146:raise ValueError('S4 era design invalid')
        if not math.isclose(r['replication_slope_raw']-r['discovery_slope_raw'],r['replication_minus_discovery_slope_raw'],abs_tol=1e-9):
            raise ValueError('S4 difference arithmetic failed')
        if not (0<=r['p_boot']<=1 and 0<=r['bh_q']<=1 and r['raw_diff_ci_low']<=r['raw_diff_ci_high']):raise ValueError('Invalid S4 interval')
    for p in ('discovery_1970_2014','replication_2015_2023'):
        base=[r for r in report['s4_heldout_cv'] if r['period']==p and r['model']=='baseline']
        if len(base)!=1:raise ValueError('Missing heldout baseline')
        for r in [r for r in report['s4_heldout_cv'] if r['period']==p]:
            if r['folds']!=5 or not math.isclose(r['oof_r2']-base[0]['oof_r2'],r['delta_oof_r2_vs_baseline'],abs_tol=1e-10):
                raise ValueError('Heldout R2 delta invalid')
            if not math.isclose(r['oof_mae']-base[0]['oof_mae'],r['delta_oof_mae_vs_baseline'],abs_tol=1e-10):
                raise ValueError('Heldout MAE delta invalid')
    for r in report['s5_review_support']:
        if r['min_reviews_each'] not in (3,5,10) or r['ci_low_normal']>r['ci_high_normal']:
            raise ValueError('Invalid S5 subgroup estimates')
        d=frame[frame.period==r['period']]
        selected=d[(d.top_critic_review_count>=r['min_reviews_each'])&(d.other_critic_review_count>=r['min_reviews_each'])]
        if len(selected)!=r['n_films']:raise ValueError('S5 sample size inconsistent')
    return {'status':'PASS_V05_VERIFY','film_rows':len(frame),'s4_period_comparisons':2,
            's4_heldout_checks':8,'s5_review_support_checks':18,'s3_closed_out':True,
            'all_output_hashes_match':True,'prior_artifacts_unchanged':True,'human_annotation_used':False}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'))
    a=p.parse_args(argv)
    try:print(json.dumps(verify(a.root.resolve()),sort_keys=True,indent=2));return 0
    except Exception as ex:print(f'PHASE 6S v0.5 VERIFICATION FAIL: {type(ex).__name__}: {ex}',file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
