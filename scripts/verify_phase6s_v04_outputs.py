#!/usr/bin/env python3
"""Independent, read-only output and provenance verifier for Phase 6S v0.4."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def load(path:Path):return json.loads(path.read_text(encoding='utf-8'))


def verify(root:Path) -> dict:
    import pandas as pd
    specpath=root/'config/phase6s_v04_analysis_spec.json'; spec=load(specpath)
    directory=root/spec['outputs']['directory']
    reportpath=directory/spec['outputs']['report']; rep=load(reportpath)
    if rep.get('status')!='PASS_V04_FILM_LEVEL_OBSERVATIONAL' or rep.get('spec_sha256')!=sha256(specpath):
        raise ValueError('Build did not pass or design specification changed')
    if rep.get('human_annotation_used') is not False or rep.get('causal_or_prerelease_prediction_claimed') is not False or rep.get('no_previous_phase_files_modified') is not True:
        raise ValueError('Invalid interpretation restrictions')
    for key,expected in spec['frozen_upstream'].items():
        rel={'design_v01_sha256':'design_v01','v02_spec_sha256':'v02_spec',
             'v03_spec_sha256':'v03_spec','v02_review_parquet_sha256':'v02_review_scores',
             'v02_film_parquet_sha256':'v02_film_scores',
             'v03_sample_registry_sha256':'v03_sample_registry'}.get(key)
        if rel and sha256(root/spec['inputs'][rel])!=expected:raise ValueError('Frozen source modified: '+rel)
    if sha256(root/spec['inputs']['canonical_master'])!=rep['upstream']['canonical_master_sha256']:
        raise ValueError('Canonical master changed since v0.4 execution')
    maps={'analysis_frame.parquet':root/spec['outputs']['analysis_frame'],
          'primary_results.csv':directory/spec['outputs']['primary_results'],
          'sensitivity_results.csv':directory/spec['outputs']['sensitivity_results'],
          'period_summary.csv':directory/spec['outputs']['period_summary'],
          'figure_primary_effects.svg':directory/spec['outputs']['figure_svg']}
    for label,path in maps.items():
        if not path.is_file() or sha256(path)!=rep['output_sha256'][label]:
            raise ValueError('Output missing/altered: '+label)
    frame=pd.read_parquet(maps['analysis_frame.parquet'])
    if (len(frame)!=spec['expected']['films'] or frame.film_id.isna().any() or
        not frame.film_id.is_unique or frame.film_id.tolist()!=sorted(frame.film_id.tolist())):
        raise ValueError('Film analysis spine invalid')
    if ('reviewText' in frame or 'reviewId' in frame or 'criticName' in frame or 'review_key_sha256' in frame or 'notes' in frame):
        raise ValueError('Prohibited identifying/text columns in film analysis')
    c=spec['expected']
    if (int(frame.review_count.sum())!=c['eligible_review_rows'] or
        int(frame.top_critic_review_count.sum())!=c['top_critic_review_rows'] or
        (frame.review_count>0).sum()!=c['films_with_reviews'] or
        (frame.review_count>=5).sum()!=c['principal_ge5_films']):
        raise ValueError('Review coverage inconsistent')
    if len(set(frame.period))!=2 or set(frame.period)!={'discovery_1970_2014','replication_2015_2023'}:
        raise ValueError('Historical periods incorrect')
    if frame.loc[frame.release_year_us<=2014,'period'].ne('discovery_1970_2014').any() or frame.loc[frame.release_year_us>=2015,'period'].ne('replication_2015_2023').any():
        raise ValueError('Release-year split incorrect')
    for c in ['critic_score','audience_score','absolute_gap','mean_textblob_polarity','mean_vader_compound']:
        if c in ('critic_score','audience_score','absolute_gap') and frame[c].isna().any():
            raise ValueError('Missing canonical outcome')
    if (abs(frame.critic_score-frame.audience_score)-frame.absolute_gap).abs().max()>1e-8:
        raise ValueError('Absolute reception gap not consistent')
    if frame.loc[frame.review_count==0,['mean_textblob_polarity','mean_vader_compound']].notna().any().any():
        raise ValueError('No-review film improperly scored')
    if ((frame.review_count>0)&frame.mean_textblob_polarity.isna()).any():
        raise ValueError('Film with reviews lacks TextBlob mean')
    if ((frame.review_count>0)&frame.mean_vader_compound.isna()).any():
        raise ValueError('Film with reviews lacks VADER mean')
    if (frame.long_review_count>frame.review_count).any():raise ValueError('Impossible long-review support')
    primary=rep['primary_results'];sensitivity=rep['sensitivity_results'];periods=rep['period_summary']
    if len(primary)!=14 or len(sensitivity)!=24 or len(periods)!=2:
        raise ValueError('Incomplete hypothesis families')
    def rows(path):
        with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    prs=rows(maps['primary_results.csv']);ses=rows(maps['sensitivity_results.csv']); sm=rows(maps['period_summary.csv'])
    if len(prs)!=len(primary) or len(ses)!=len(sensitivity) or len(sm)!=len(periods):
        raise ValueError('CSV result row counts wrong')
    for i,(x,y) in enumerate(zip(primary,prs)):
        for name in ('question','period','model','sensitivity'):
            if x[name]!=y[name]:raise ValueError(f'Primary CSV mismatch row {i}: {name}')
        if not (0<=x['p_boot']<=1 and 0<=x['bh_q']<=1 and x['ci_low']<=x['ci_high']):
            raise ValueError('Invalid primary inference')
        if x.get('bootstrap_reps')!=spec['inference']['bootstrap_repetitions']:
            raise ValueError('Primary bootstrap repetitions different from preregistration')
        if x['n_films']<100:raise ValueError('Insufficient statistical support')
    for period in ('discovery_1970_2014','replication_2015_2023'):
        for question,expected in [('S3',2),('S4',2),('S5',3)]:
            if sum(x['question']==question and x['period']==period for x in primary)!=expected:
                raise ValueError('Missing BH family member')
    if '<svg' not in maps['figure_primary_effects.svg'].read_text(encoding='utf-8'):
        raise ValueError('Missing figure SVG')
    return {'status':'PASS_V04_VERIFY','film_rows':len(frame),'scored_review_support':int(frame.review_count.sum()),
            'primary_tests':len(primary),'sensitivity_tests':len(sensitivity),
            'frozen_source_hashes_match':True,'figures_verified':True,
            'no_review_text_or_human_annotations_in_outputs':True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    opts=p.parse_args(argv)
    try:
        result=verify(opts.root.resolve()); print(json.dumps(result,indent=2,sort_keys=True));return 0
    except Exception as e:
        print(f'PHASE 6S v0.4 VERIFICATION FAIL: {type(e).__name__}: {e}',file=sys.stderr);return 1

if __name__=='__main__': raise SystemExit(main())
