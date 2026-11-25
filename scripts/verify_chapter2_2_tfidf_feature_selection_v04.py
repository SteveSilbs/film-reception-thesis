#!/usr/bin/env python3
"""Independent read-only verification for Chapter 2.2 v0.4 text TF-IDF comparisons."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SPEC = 'config/chapter2_2_tfidf_feature_selection_v04.json'
OUTFILES = ('cv_results.csv','selected_configs.csv','validation_metrics.csv','validation_predictions.csv',
            'selected_train_oof_predictions.csv','duplicate_text_audit.json')


def digest(path):
    hh=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): hh.update(block)
    return hh.hexdigest()


def require(x,msg):
    if not bool(x):raise ValueError(msg)


def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    require(y.ndim==1 and p.shape==y.shape and np.isfinite(y).all() and np.isfinite(p).all(), 'Bad metric inputs')
    return {
        'mae':float(np.mean(np.abs(y-p))),
        'rmse':float(np.sqrt(np.mean((y-p)**2))),
        'r2':float(1-np.sum((y-p)**2)/np.sum((y-np.mean(y))**2)) if np.sum((y-np.mean(y))**2)>0 else float(1 if np.allclose(y,p) else 0)
    }


def same(a,b,rtol=0,atol=1e-7):
    return np.isclose(float(a),float(b),atol=atol,rtol=rtol)


def verify(root:Path):
    cfg=json.loads((root/SPEC).read_text('utf-8'))
    out=root/cfg['output_dir']
    report=json.loads((out/'report.json').read_text('utf-8'))
    require(report['status']=='PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY', 'Build did not pass')
    require(report['config_sha256']==digest(root/SPEC), 'Spec changed')
    for key,h in report['input_hashes'].items():
        require(digest(root/cfg['inputs'][key])==h, f'Input drift: {key}')
    for key in ('corpus','targets','v03_spec','v03_validation_metrics'):
        require(digest(root/cfg['inputs'][key])==cfg['inputs'][key+'_sha256'], f'Frozen upstream drift: {key}')
    for name in OUTFILES:
        require(digest(out/name)==report['output_sha256'][name],f'Output tampered: {name}')
    require(report['population']==13180 and report['n_train']==9002 and report['n_validation']==2297, 'Wrong canonical population')
    require(report['n_final_test_not_touched']==1881 and not report['test_transform_or_prediction_performed'], 'Test was scored')
    require(report['human_prerelease_provenance_verified'] is False, 'Unsupported historical claim')
    cv=pd.read_csv(out/'cv_results.csv')
    selected=pd.read_csv(out/'selected_configs.csv')
    valmetrics=pd.read_csv(out/'validation_metrics.csv')
    valpred=pd.read_csv(out/'validation_predictions.csv',dtype={'film_id':str})
    oof=pd.read_csv(out/'selected_train_oof_predictions.csv',dtype={'film_id':str})
    targetset=set(cfg['target_names'])
    reps={q['name'] for q in cfg['selection']['representations']}
    alphas=set(float(q) for q in cfg['selection']['alphas'])
    require(len(cv)==len(reps)*len(alphas)*4, 'Unexpected candidate/target grid')
    require(set(cv.target)==targetset and set(cv.representation)==reps and set(cv.alpha.astype(float))==alphas, 'Candidate grid incomplete')
    require(not cv.duplicated(['target','representation','alpha']).any(), 'Duplicated candidate')
    require(cv.cv_n.eq(9002).all() and cv.cv_folds.eq(cfg['selection']['folds']).all(),'Wrong CV sample size')
    require(np.isfinite(cv[['cv_mae','cv_rmse','cv_r2']].to_numpy(float)).all(),'Nonfinite CV metrics')
    require(len(selected)==4 and set(selected.target)==targetset,'Exactly four selected configs required')
    require(len(valmetrics)==6 and len(valpred)==2297 and len(oof)==9002, 'Wrong model result/prediction count')
    # Assert selection is exactly the earliest CV MAE/RMSE/config candidate, not validation-tuned.
    for t in targetset:
        best=cv.loc[cv.target.eq(t)].sort_values(['cv_mae','cv_rmse','representation','alpha'],kind='mergesort').iloc[0]
        sel=selected.loc[selected.target.eq(t)].iloc[0]
        require(sel.representation==best.representation and same(sel.alpha,best.alpha),'Chosen model not train-CV optimum')
        for a,b in [('cv_mae','cv_mae'),('cv_rmse','cv_rmse'),('cv_r2','cv_r2')]:
            require(same(sel[a],best[b]),'Selected metrics do not match CV leaderboard')
    targets=pd.read_parquet(root/cfg['inputs']['targets'],columns=['film_id','split',*cfg['target_names']])
    targets['film_id']=targets.film_id.astype(str)
    require(len(targets)==13180 and not targets.film_id.duplicated().any(), 'Bad master row population')
    require(targets.split.value_counts().to_dict()==cfg['split_n'], 'Split counts changed')
    val=targets.loc[targets.split.eq('validation')].copy()
    train=targets.loc[targets.split.eq('train')].copy()
    testids=set(targets.loc[targets.split.eq('test'),'film_id'])
    require(len(set(valpred.film_id))==2297 and set(valpred.film_id)==set(val.film_id), 'Validation IDs differ')
    require(len(set(oof.film_id))==9002 and set(oof.film_id)==set(train.film_id), 'Train OOF IDs differ')
    require(set(valpred.film_id).isdisjoint(testids) and set(oof.film_id).isdisjoint(testids),'Test ID leaked to predictions')
    require(all('text' not in c.lower() for c in list(valpred)+list(oof)), 'Text in prediction export')
    valall=valpred.merge(val,on='film_id',validate='one_to_one')
    oofall=oof.merge(train,on='film_id',validate='one_to_one')
    for target in cfg['target_names']:
        p='pred_selected_'+target
        op='pred_'+target
        require(p in valall.columns and op in oofall.columns, 'Missing target prediction')
        cvmet=metrics(oofall[target],oofall[op])
        sel=selected.loc[selected.target.eq(target)].iloc[0]
        for a,b in [('mae','cv_mae'),('rmse','cv_rmse'),('r2','cv_r2')]:
            require(same(cvmet[a],sel[b]), f'Selected CV {target} {a} not reconciled')
    computed_signed=valall.pred_selected_audience_score-valall.pred_selected_critic_score
    require(np.allclose(computed_signed,valall.pred_derived_selected_signed_gap_audience_minus_critic,rtol=0,atol=1e-8), 'Derived signed gap inconsistent')
    require(np.allclose(np.abs(computed_signed),valall.pred_derived_selected_absolute_gap,rtol=0,atol=1e-8), 'Derived absolute gap inconsistent')
    assert_keys={(r.model,r.target) for r in valmetrics.itertuples()}
    expected={('selected_ridge',t) for t in targetset} | {('derived_selected_scores',t) for t in ('signed_gap_audience_minus_critic','absolute_gap')}
    require(assert_keys==expected, 'Validation model target combinations differ')
    v03=pd.read_csv(root/cfg['inputs']['v03_validation_metrics'])
    for r in valmetrics.itertuples(index=False):
        name='pred_selected_' + r.target if r.model=='selected_ridge' else 'pred_derived_selected_' + r.target
        value=metrics(valall[r.target],valall[name])
        for k in ['mae','rmse','r2']:
            require(same(value[k],getattr(r,k)), f'Validation {r.model} {r.target} {k} does not reconcile')
        frozen=v03.loc[v03.target.eq(r.target)&v03.model.eq('ridge')].iloc[0]
        dummy=v03.loc[v03.target.eq(r.target)&v03.model.eq('dummy')].iloc[0]
        require(same(r.v03_ridge_mae,frozen.mae) and same(r.v03_dummy_mae,dummy.mae),'Frozen comparison mismatched')
        require(same(r.delta_mae_vs_v03_ridge,r.mae-frozen.mae),'MAE delta incorrect')
    duplicates=json.loads((out/'duplicate_text_audit.json').read_text('utf-8'))
    require(duplicates==report['duplicate_text_audit'],'Text-duplicate report mismatch')
    require(duplicates['training_nonempty_plot_rows']<=9002 and duplicates['validation_nonempty_plot_rows']<=2297,'Duplicate count impossible')
    result={'status':'PASS_V04_TFIDF_SELECTION_VERIFY','population':13180,'train_oof_films':9002,
            'validation_films':2297,'test_films_not_scored':1881,
            'cv_candidates_per_target':len(reps)*len(alphas),'selected_targets':4,
            'validation_metric_rows':6,'output_hashes_verified':len(OUTFILES),
            'historically_prerelease_certified':False}
    print(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    try:verify(Path(p.parse_args().root).resolve())
    except Exception as e:
        print(f'HOLD_V04_TFIDF_VERIFY: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__': main()
