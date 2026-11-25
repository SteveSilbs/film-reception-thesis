#!/usr/bin/env python3
"""Independently reconcile stored v0.6 OOF predictions and CV selection.

This verifier never fits models or vectorizes text. It reads frozen target
records and OOF identifiers to ensure all predicted rows belong to TRAIN.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SPEC = 'config/chapter2_2_tfidf_alternative_models_v06.json'
OUTPUTS = ('cv_results.csv', 'selected_train_only.csv', 'train_oof_predictions.csv',
           'cv_fold_audit.csv', 'model_readiness.json')

def require(test, msg):
    if not bool(test):raise ValueError(msg)

def digest(path:Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def eval_metrics(y,p):
    yy=np.asarray(y,float);pp=np.asarray(p,float)
    require(len(yy)==len(pp) and np.isfinite(yy).all() and np.isfinite(pp).all(),'Invalid target/prediction data')
    return {'mae':float(np.mean(np.abs(yy-pp))),
            'rmse':float(np.sqrt(np.mean((yy-pp)**2))),
            'r2':float(r2_score(yy,pp)),
            'bias':float(np.mean(pp-yy)),
            'predicted_sd':float(np.std(pp,ddof=0)),
            'actual_sd':float(np.std(yy,ddof=0))}

def verify_tables(train,pred,ridge,cv,selected,config,foldaudit):
    require(len(train)==len(pred)==len(ridge), 'OOF row count does not match training')
    ids=train.film_id.astype(str).tolist()
    require(len(set(ids))==len(ids) and ids==pred.film_id.astype(str).tolist()==ridge.film_id.astype(str).tolist(), 'OOF film IDs differ from frozen train')
    candidates=['ridge_v04_frozen']+[c['name'] for c in config['model_space']['candidates']]
    targets=config['target_names']
    require(len(cv)==len(candidates)*len(targets),'Unexpected candidate metric count')
    require(set(zip(cv.target,cv.candidate))=={(t,c) for t in targets for c in candidates},'Wrong target or candidate metric keys')
    require(len(selected)==len(targets) and set(selected.target)==set(targets),'Wrong selected target set')
    require(len(foldaudit)==config['model_space']['folds'],'Unexpected fold audit count')
    require(int(foldaudit.n_holdout.sum())==len(train),'CV folds do not cover all training rows')
    require(all((foldaudit.n_fit+foldaudit.n_holdout).eq(len(train))),'CV fold sizes inconsistent')
    require(all(foldaudit.vocabulary_size.gt(0)),'Empty fold vocabulary')
    for t in targets:
        y=train[t].to_numpy(float)
        for c in candidates:
            col=f'pred_{t}' if c=='ridge_v04_frozen' else f'pred__{c}__{t}'
            source=ridge if c=='ridge_v04_frozen' else pred
            require(col in source,'Missing OOF prediction column: '+col)
            found=cv.loc[cv.target.eq(t)&cv.candidate.eq(c)].iloc[0]
            result=eval_metrics(y,source[col].to_numpy(float))
            for k,v in result.items():
                require(abs(float(found[k])-v)<=max(1e-6,abs(v)*1e-8),f'CV {k} did not reconcile: {t}:{c}')
            if 'gap' in t:
                flag=train.absolute_gap.to_numpy(float)>=40
                require(int(found['large_gap_ge40_n'])==int(flag.sum()), 'Large-gap group size mismatch')
                observed=float(np.mean(np.abs(source[col].to_numpy(float)[flag]-y[flag])))
                require(abs(float(found['large_gap_ge40_mae'])-observed)<1e-6,'Large-gap MAE did not reconcile')
        ranking=cv.loc[cv.target.eq(t)].sort_values(['mae','rmse','candidate'],kind='mergesort')
        best=ranking.iloc[0]
        sel=selected.loc[selected.target.eq(t)].iloc[0]
        require(str(best.candidate)==str(sel.primary_cv_candidate),'Selection is not minimum train CV MAE')
        base=cv.loc[cv.target.eq(t)&cv.candidate.eq('ridge_v04_frozen')].iloc[0]
        gain=(float(base.mae)-float(best.mae))/float(base.mae)
        threshold=float(config['assessment']['meaningful_mae_improvement_threshold_fraction'])
        recommended=str(best.candidate) if str(best.candidate)!='ridge_v04_frozen' and gain>=threshold else 'ridge_v04_frozen'
        require(str(sel.recommended_reference)==recommended,'Selection threshold not honored')
    return True

def run(root:Path):
    cfg=json.loads((root/SPEC).read_text('utf8'))
    folder=root/cfg['output_dir']
    report=json.loads((folder/'report.json').read_text('utf8'))
    require(report['status']=='PASS_V06_TRAIN_ONLY_ALTERNATIVE_MODELS', 'v0.6 build not passed')
    require(report['config_sha256']==digest(root/SPEC),'Config hash mismatch')
    for key,rel in cfg['paths'].items():
        require((root/rel).is_file(),f'Missing frozen input {rel}')
        sha=digest(root/rel)
        require(sha==report['input_sha256'][key],'Input hash differs from report: '+key)
        if cfg['expected_sha256'].get(key):
            require(sha==cfg['expected_sha256'][key],'Frozen input differs from pinned hash: '+key)
    for name in OUTPUTS:
        require(digest(folder/name)==report['output_sha256'][name],f'Output hash changed: {name}')
    # Read split membership and original target values; no features transformed nor fitted.
    v04cfg=json.loads((root/cfg['paths']['v04_config']).read_text('utf8'))
    targets=pd.read_parquet(root/v04cfg['inputs']['targets'])
    corpus=pd.read_parquet(root/v04cfg['inputs']['corpus'])
    require(len(targets)==len(corpus)==cfg['master_n'],'Canonical film count mismatch')
    require('split' in corpus.columns,'Missing frozen splits')
    require(corpus.split.value_counts().to_dict()==cfg['split_n'],'Frozen split sizes changed')
    train_ids=corpus.loc[corpus.split.eq('train'),'film_id'].astype(str)
    val_ids=set(corpus.loc[corpus.split.eq('validation'),'film_id'].astype(str))
    test_ids=set(corpus.loc[corpus.split.eq('test'),'film_id'].astype(str))
    require(len(set(train_ids))==cfg['split_n']['train'], 'Duplicate training IDs')
    selected_targets=['film_id']+cfg['target_names']
    require(set(selected_targets).issubset(targets.columns),'Target columns missing')
    train=targets[selected_targets].merge(pd.DataFrame({'film_id':train_ids}),on='film_id',validate='one_to_one')
    train=train.sort_values('film_id').reset_index(drop=True)
    pred=pd.read_csv(folder/'train_oof_predictions.csv').sort_values('film_id').reset_index(drop=True)
    ridge=pd.read_csv(root/cfg['paths']['v04_train_oof']).sort_values('film_id').reset_index(drop=True)
    require(not (set(pred.film_id.astype(str)) & (val_ids|test_ids)), 'Validation or test film in OOF predictions')
    cv=pd.read_csv(folder/'cv_results.csv')
    selected=pd.read_csv(folder/'selected_train_only.csv')
    foldaudit=pd.read_csv(folder/'cv_fold_audit.csv')
    verify_tables(train,pred,ridge,cv,selected,cfg,foldaudit)
    dec=json.loads((folder/'model_readiness.json').read_text('utf8'))
    require(len(dec['recommendations'])==4,'Missing readiness recommendations')
    require(report['validation_films_not_transformed_or_scored']==cfg['split_n']['validation'],'Validation policy mismatch')
    require(report['test_films_not_transformed_or_scored']==cfg['split_n']['test'],'Test policy mismatch')
    result={'status':'PASS_V06_ALTERNATIVE_MODELS_VERIFY','population':cfg['master_n'],
            'training_oof_films':len(train),'validation_unscored':len(val_ids),
            'test_unscored':len(test_ids),'four_targets_reconciled':True,
            'candidate_models_per_target':len(cfg['model_space']['candidates'])+1,
            'output_hashes_verified':len(OUTPUTS),'old_artifacts_unchanged':True,
            'historically_prerelease_certified':False}
    print(json.dumps(result,indent=2,allow_nan=False))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    args=p.parse_args()
    try:run(args.root.resolve())
    except (FileNotFoundError,ValueError,KeyError) as ex:
        print('FAIL_V06_VERIFY:',str(ex),file=sys.stderr)
        raise SystemExit(2)
if __name__=='__main__':main()
