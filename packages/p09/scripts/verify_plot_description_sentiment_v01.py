#!/usr/bin/env python3
"""Validate the Phase 2.6 summary, SHA-256 manifest, and final-test quarantine."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def verify(out):
    audit=json.loads((out/'run_audit.json').read_text('utf-8'))
    assert audit['status']=='PASS_EXPLORATORY_RETROSPECTIVE_PLOT_SENTIMENT'
    assert audit['test_target_inference_performed'] is False
    assert audit['canonical_films']==13180 and audit['scored_films']==13169
    for name, sha in audit['output_sha256'].items():
        p=out/name
        assert p.is_file() and digest(p)==sha, f'Output changed: {name}'
    scored=pd.read_csv(out/'plot_film_sentiment.csv.gz',dtype={'film_id':str})
    val=pd.read_csv(out/'validation_predictions_numeric_only.csv',dtype={'film_id':str})
    assert len(scored)==13180 and scored.film_id.is_unique
    assert len(val)==2297 and val.film_id.is_unique
    assert set(val.film_id)==set(scored.loc[scored.split=='validation','film_id'])
    assert set(val.film_id).isdisjoint(set(scored.loc[scored.split=='test','film_id']))
    assert 'description_text' not in scored.columns and 'description_text' not in val.columns
    print('PASS_CHAPTER26_VERIFY; canonical=13,180; plot scores=13,169; validation=2,297; test outcomes unused')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True)
    x=a.parse_args();verify(x.output)
