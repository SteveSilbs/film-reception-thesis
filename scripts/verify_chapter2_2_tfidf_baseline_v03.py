#!/usr/bin/env python3
"""Independent read-only validation of Chapter 2.2 v0.3 first TF-IDF results."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SPEC='config/chapter2_2_tfidf_word_baseline_v03.json'
OUT='reports/chapter2/tfidf_word_baseline_v03'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def require(value,msg):
    if not bool(value): raise ValueError(msg)


def recomputed_metrics(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    require(np.isfinite(y).all() and np.isfinite(p).all(),'Non-finite outcome or prediction')
    mae=np.abs(y-p).mean()
    rmse=np.sqrt(np.square(y-p).mean())
    denom=np.square(y-y.mean()).sum()
    r2=1-np.square(y-p).sum()/denom if denom else (1.0 if np.allclose(y,p) else 0.0)
    return {'mae':mae,'rmse':rmse,'r2':r2}


def verify(root):
    cfg=json.loads((root/SPEC).read_text('utf-8'))
    out=root/OUT
    report=json.loads((out/'report.json').read_text('utf-8'))
    require(report.get('status')=='PASS_V03_RETROSPECTIVE_TFIDF_TRAIN_VALIDATION_ONLY', 'Expected successful prior build report')
    require(report['input_shas']['v03_spec']==digest(root/SPEC),'Config changed')
    for key, rel in [('corpus','corpus'),('targets','targets')]:
        path=root/cfg['inputs'][rel]
        require(digest(path)==cfg['inputs'][rel+'_sha256'],f'{key} not pinned')
        require(digest(path)==report['input_shas'][key],f'{key} differs from build')
    require(digest(root/cfg['inputs']['corpus_report'])==report['input_shas']['v02_report'], 'v02 source report changed')
    metrics_path=out/'validation_metrics.csv'
    preds_path=out/'validation_predictions.csv'
    for path in [metrics_path,preds_path]:
        require(digest(path)==report['output_sha256'][path.name],f'Output hash changed {path.name}')
    metrics=pd.read_csv(metrics_path)
    preds=pd.read_csv(preds_path,dtype={'film_id':str})
    targets=pd.read_parquet(root/cfg['inputs']['targets'],columns=['film_id','split',*cfg['target_names']])
    targets['film_id']=targets.film_id.astype(str)
    val=targets.loc[targets.split.eq('validation')].copy()
    require(len(targets)==cfg['master_n'],'Target source total changed')
    require(targets.split.value_counts().to_dict()==cfg['split_n'], 'Frozen split counts differ')
    require(len(val)==len(preds)==report['counts']['validation_prediction_rows'], 'Validation count mismatch')
    require(not preds.film_id.duplicated().any(), 'Duplicate validation prediction ID')
    require(preds.film_id.notna().all(),'Missing validation prediction ID')
    require(set(preds.film_id)==set(val.film_id), 'Validation IDs differ or test/train IDs included')
    forbidden=[c for c in preds if any(x in c.lower() for x in ('description_text','reviewtext','originalscore'))]
    require(not forbidden,'Text/other forbidden columns in predictions')
    require(len(metrics)==10 and len(set(zip(metrics.model,metrics.target)))==10, 'Expected ten unique metric records')
    require(set(metrics.model)=={'dummy','ridge','derived_ridge'},'Missing required estimators')
    expected={(model, target) for target in cfg['target_names'] for model in ('dummy','ridge')}
    expected.update({('derived_ridge','signed_gap_audience_minus_critic'),('derived_ridge','absolute_gap')})
    require(set(zip(metrics.model,metrics.target))==expected,'Wrong metric targets/models')
    data=preds.merge(val,on='film_id',validate='one_to_one')
    for metric in metrics.itertuples(index=False):
        col=f'pred_{metric.model}_{metric.target}'
        require(col in data, f'Missing prediction {col}')
        expected_values=recomputed_metrics(data[metric.target],data[col])
        require(metric.n_train==cfg['split_n']['train'] and metric.n_validation==cfg['split_n']['validation'], 'Metric train/validation N wrong')
        for k, v in expected_values.items():
            require(abs(float(getattr(metric,k))-float(v))<=1e-7, f'Metric mismatch: {metric.model} {metric.target} {k}')
    calc_signed=data.pred_ridge_audience_score-data.pred_ridge_critic_score
    require(np.allclose(data.pred_derived_ridge_signed_gap_audience_minus_critic,calc_signed,atol=1e-8,rtol=0), 'Derived signed gap mismatch')
    require(np.allclose(data.pred_derived_ridge_absolute_gap,np.abs(calc_signed),atol=1e-8,rtol=0), 'Derived absolute gap mismatch')
    require(not report['diagnostics']['test_transform_or_prediction_performed'], 'Test split flagged as used')
    require(report['diagnostics']['n_test_not_scored']==cfg['split_n']['test'],'Final-test preservation failed')
    require(report['counts']['canonical_films']==cfg['master_n'],'Canonical count wrong')
    output={
      'status':'PASS_V03_TFIDF_BASELINE_VERIFY',
      'input_film_count':len(targets),
      'validation_films':len(val),
      'validation_metrics_reconciled':len(metrics),
      'test_film_count_unscored':cfg['split_n']['test'],
      'all_input_and_output_hashes_match':True,
      'no_test_ids_in_prediction_csv':True,
      'derived_gap_predictions_reconciled':True,
      'human_pre_release_provenance_verified':False
    }
    print(json.dumps(output,indent=2))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.')
    args=p.parse_args()
    try:verify(Path(args.root).resolve())
    except Exception as e:
        print(f'HOLD_V03_TFIDF_VERIFICATION: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__':main()
