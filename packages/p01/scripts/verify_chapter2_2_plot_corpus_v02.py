#!/usr/bin/env python3
"""Independent read-only verification of the Chapter 2.2 v0.2 film-description corpus."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

REPORT = 'reports/chapter2/tfidf_plot_corpus_v02/report.json'
MASTER = 'data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
SPLITS = 'data/processed/phase1c_temporal_split_assignments_v01.parquet'


def filehash(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root:Path, expected_films:int=13180):
    rep=json.loads((root/REPORT).read_text(encoding='utf-8'))
    if rep.get('version') != 'v0.2':
        raise ValueError('Unexpected corpus version')
    outs=rep['outputs']; expected=rep['output_sha256']
    for dest in [outs['corpus_parquet'],outs['targets_parquet'],outs['source_decisions'],outs['missing_films'],outs['split_summary']]:
        p=root/dest
        if not p.is_file() or expected.get(p.name)!=filehash(p):
            raise ValueError(f'Output hash missing/mismatched: {dest}')
    if filehash(root/MASTER)!=rep['upstream_sha256']['canonical_master']:
        raise ValueError('Canonical master changed')
    if filehash(root/SPLITS)!=rep['upstream_sha256']['frozen_splits']:
        raise ValueError('Split assignments changed')
    corpus=pd.read_parquet(root/outs['corpus_parquet']); targets=pd.read_parquet(root/outs['targets_parquet'])
    from collections import Counter
    if len(corpus)!=expected_films or len(targets)!=expected_films:
        raise ValueError('Unexpected film rows')
    if corpus.film_id.isna().any() or corpus.film_id.duplicated().any() or targets.film_id.duplicated().any():
        raise ValueError('Missing or duplicated film IDs')
    if set(corpus.film_id)!=set(targets.film_id):
        raise ValueError('Corpus/target film ID mismatch')
    master=pd.read_parquet(root/MASTER,columns=['film_id'])
    if set(master.film_id)!=set(corpus.film_id):
        raise ValueError('Canon/description ID mismatch')
    if any(c in corpus.columns for c in ('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap')):
        raise ValueError('Target leakage: score in text-only corpus')
    if corpus.loc[corpus.has_text,'description_text'].isna().any():
        raise ValueError('Nonempty text indicated for missing string')
    if corpus.loc[~corpus.has_text,'description_text'].notna().any():
        raise ValueError('Text present for missing flag')
    if not (corpus.historically_prerelease_verified==False).all():
        raise ValueError('Historical provenance inappropriately claimed')
    for row in corpus.loc[corpus.has_text,['description_text','description_sha256','description_words']].itertuples(index=False):
        text,h,words=row
        if hashlib.sha256(text.encode('utf-8')).hexdigest()!=h:
            raise ValueError('Description hash mismatch')
        import re
        count=len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",text, re.UNICODE))
        if words!=count or words<10:
            raise ValueError('Description word length invalid')
    if not (targets.signed_gap_audience_minus_critic==targets.audience_score-targets.critic_score).all():
        raise ValueError('Signed gap invalid')
    if not (targets.absolute_gap==targets.signed_gap_audience_minus_critic.abs()).all():
        raise ValueError('Absolute gap invalid')
    split_counts=dict(Counter(corpus.split)); from_targets=dict(Counter(targets.split))
    if split_counts!=from_targets or set(split_counts)!={'train','validation','test'}:
        raise ValueError('Split counts disagreement')
    missing=pd.read_csv(root/outs['missing_films'],dtype={'film_id':str})
    if set(missing.film_id)!=set(corpus.loc[~corpus.has_text,'film_id']):
        raise ValueError('Missing film report inconsistent')
    result={'status':'PASS_V02_CORPUS_VERIFY','canonical_films':len(corpus),
            'usable_plot_films':int(corpus.has_text.sum()),'missing_or_held':int((~corpus.has_text).sum()),
            'splits':split_counts, 'all_output_hashes_match':True, 'all_targets_reconcile':True,
            'not_historically_prerelease_certified':True}
    print(json.dumps(result,indent=2)); return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default='.')
    ap.add_argument('--expected-films',type=int,default=13180)
    args=ap.parse_args(argv)
    try: verify(Path(args.root).resolve(),args.expected_films)
    except Exception as e:
        print(f'CORPUS_VERIFY_FAILED: {type(e).__name__}: {e}',file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
