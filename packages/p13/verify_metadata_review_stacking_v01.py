#!/usr/bin/env python3
"""Independent saved-output and chronological-selection verification.

Recomputes reported predictions/metrics/weights/selected method and all paired
bootstrap results from saved film-level predictions and inner OOF evidence.
Does NOT retrain base HGBT/RF/TF-IDF models or validate source copyrights.
"""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODELS=['metadata','review','equal_blend','convex','ridge_stack','selected']
TARGETS=['critic_score','audience_score','signed_gap','absolute_gap']


def fail(msg):raise AssertionError(msg)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def same(a,b,context,atol=1e-8):
    if not np.allclose(np.asarray(a,float),np.asarray(b,float),atol=atol,rtol=0,equal_nan=False):fail(context)

def normalize_assignments(df):
    aliases=['split','split_assignment','temporal_split','data_split','phase1c_split','partition','subset','set','assignment']
    col=next((c for c in aliases if c in df.columns),None)
    if col is None:fail('Official split missing known assignment column')
    labels=df[col].astype(str).str.strip().str.lower()
    mapping={'train':'train','training':'train','train_oof':'train','train_cv':'train','development_train':'train','0':'train',
            'val':'validation','valid':'validation','validation':'validation','dev':'validation','development_validation':'validation','1':'validation',
            'test':'test','final_test':'test','heldout_test':'test','held_out_test':'test','holdout':'test','2':'test'}
    return pd.DataFrame({'film_id':df.film_id.astype(str).str.strip(),'split':labels.map(mapping)})

def candidate_weights(oof):
    yy=oof.actual.to_numpy(float);mm=oof.pred_metadata.to_numpy(float);rr=oof.pred_review.to_numpy(float)
    weights=[round(i/20,2) for i in range(21)]
    vals={str(w):mean_absolute_error(yy,(1-w)*mm+w*rr) for w in weights}
    return min(weights,key=lambda w:(vals[str(w)],w))

def ridge_fit(oof,alpha):
    model=Ridge(alpha=alpha,solver='svd')
    model.fit(oof[['pred_metadata','pred_review']].to_numpy(float),oof.actual.to_numpy(float))
    return float(model.intercept_),np.asarray(model.coef_,float)

def check_fold(g,summary,inner,calib):
    target=summary['target'];fold=summary['fold']
    if set(g.fold)!={fold} or set(g.target)!={target}:fail(f'Wrong fold/target prediction source {fold}/{target}')
    if g.film_id.duplicated().any():fail(f'Per-fold duplicated film {fold}/{target}')
    if len(g)!=summary['eval_films']:fail(f'Per-fold evaluation count mismatch {fold}/{target}')
    if len(inner)!=sum(item['eval_films'] for item in summary['inner_windows']):
        fail(f'Inner OOF row count mismatch: {fold}/{target}')
    if inner.film_id.duplicated().any():fail('Inner OOF duplicated film')
    if set(inner.film_id)&set(g.film_id):fail('Outer evaluation film leaks to inner OOF')
    if len(set(inner.fold))!=3:fail('Expected exactly three chronological OOF periods')
    if inner.release_date_theaters.max()>=g.release_date_theaters.min():fail('Inner residuals include outer future')
    windows=summary['inner_windows']
    for w in windows:
        d=inner[inner.fold==w['inner_fold']]
        if len(d)!=w['eval_films'] or d.empty:fail('Missing inner fold')
        if pd.Timestamp(w['training_end'])>=d.release_date_theaters.min():fail('Inner base prediction chronology violation')
        if not d.release_date_theaters.between(pd.Timestamp(w['eval_start']),pd.Timestamp(w['eval_end'])).all():
            fail('Inner date mismatch')
    # Verify second-level correction calibration was trained ONLY on older inner OOF outcomes.
    folds=[w['inner_fold'] for w in windows]
    calib_scores=[]
    for i in range(1,len(folds)):
        prior=inner.loc[inner.fold.isin(folds[:i])]
        future=inner.loc[inner.fold==folds[i]]
        portion=calib.loc[calib.fold==folds[i]].sort_values('film_id').reset_index(drop=True)
        future=future.sort_values('film_id').reset_index(drop=True)
        if not len(portion) or len(portion)!=len(future) or not (portion.film_id==future.film_id).all():
            fail('Second-level calibration film-ID mismatch')
        if prior.release_date_theaters.max()>=future.release_date_theaters.min():fail('Second-level chronology violation')
        same(portion.actual,future.actual,'Second-level actual mismatch')
        same(portion.pred_metadata,future.pred_metadata,'Second-level metadata mismatch')
        same(portion.pred_review,future.pred_review,'Second-level review mismatch')
        w=candidate_weights(prior)
        intercept,coeff=ridge_fit(prior,summary['final_ridge_stack']['alpha'])
        pm=portion.pred_metadata.to_numpy(float);pr=portion.pred_review.to_numpy(float)
        same(portion.pred_convex,(1-w)*pm+w*pr,'Second-level convex weights differ')
        same(portion.pred_ridge_stack,intercept+coeff[0]*pm+coeff[1]*pr,'Second-level ridge stacking differs')
        same(portion.pred_equal_blend,(pm+pr)/2,'Second-level 50/50 mismatch')
        calib_scores.append(portion)
    rebuilt=pd.concat(calib_scores,ignore_index=True)
    choices={'metadata':'pred_metadata','review':'pred_review','equal_blend':'pred_equal_blend',
             'convex':'pred_convex','ridge_stack':'pred_ridge_stack'}
    maec={m:mean_absolute_error(rebuilt.actual,rebuilt[col]) for m,col in choices.items()}
    selection=summary['chronological_meta_selection']
    for m,val in maec.items():
        same([val],[selection['calibration_scores'][m]],f'Calibration MAE mismatch for {m}')
    singles=min(('metadata','review'),key=lambda m:(maec[m],m))
    fusions=min(('convex','ridge_stack','equal_blend'),key=lambda m:(maec[m],m))
    chosen=fusions if maec[singles]-maec[fusions]>=selection['guardrail_min_gain_pct']*maec[singles] else singles
    if chosen!=selection['selected_model'] or chosen!=g.selected_method.iloc[0]:
        fail(f'Selection method differs: expected {chosen} for {fold}/{target}')
    # Fit one final stage-2 model from ALL inner OOF, then apply it to outer base predictions.
    outer_weight=candidate_weights(inner)
    same([outer_weight],[summary['final_convex_review_weight']],'Final convex weight mismatch')
    intercept,coeff=ridge_fit(inner,summary['final_ridge_stack']['alpha'])
    same([intercept],[summary['final_ridge_stack']['intercept']],'Final stack intercept mismatch')
    same(coeff,[summary['final_ridge_stack']['coef_metadata'],summary['final_ridge_stack']['coef_review']],
         'Final stack coefficients mismatch')
    pm=g.pred_metadata.to_numpy(float);pr=g.pred_review.to_numpy(float)
    same(g.pred_equal_blend,(pm+pr)/2,'Final 50/50 predictions mismatch')
    same(g.pred_convex,(1-outer_weight)*pm+outer_weight*pr,'Final convex predictions mismatch')
    same(g.pred_ridge_stack,intercept+coeff[0]*pm+coeff[1]*pr,'Final stacked predictions mismatch')
    same(g.pred_selected,g[f'pred_{chosen}'],'Final chosen predictions mismatch')
    for model in MODELS:
        diff=np.abs(g.actual.to_numpy(float)-g[f'pred_{model}'].to_numpy(float))
        same(g[f'abs_err_{model}'],diff,f'Absolute error mismatch {model}')
        m=summary['metrics'][model]
        same([m['mae']],[diff.mean()],f'Metric MAE mismatch {model}')
        same([m['rmse']],[mean_squared_error(g.actual,g[f'pred_{model}'])**.5],f'Metric RMSE mismatch {model}')
        if len(g)>1:same([m['r2']],[r2_score(g.actual,g[f'pred_{model}'])],f'Metric R2 mismatch {model}')
    return {'fold':fold,'target':target,'prediction_n':len(g),'inner_n':len(inner),'calibration_n':len(calib),
            'selected_model':chosen}


def verify(output):
    out=Path(output).resolve()
    report=json.loads((out/'analysis_summary.json').read_text(encoding='utf-8'))
    signature=json.loads((out/'run_signature.json').read_text(encoding='utf-8'))
    if report['status'] not in ('PASS_EXPLORATORY_FOUR_TARGETS','PASS_QUICK_SMOKE_ONLY'):
        fail('Main experiment is not complete')
    if report['final_test_scored'] or report['strictly_prerelease_verified']:
        fail('Unexpected reported final-test/prerelease status')
    for key,path in report['input_paths'].items():
        if not Path(path).exists() or sha(path)!=report['input_sha256'][key] or sha(path)!=signature['input_hashes'][key]:
            fail(f'Input hash mismatch: {key}')
    src=Path(report['input_paths']['master'])
    master=pd.read_parquet(src) if src.suffix=='.parquet' else pd.read_csv(src,low_memory=False)
    src=Path(report['input_paths']['splits'])
    off=pd.read_parquet(src) if src.suffix=='.parquet' else pd.read_csv(src,low_memory=False)
    official=normalize_assignments(off)
    if official.film_id.duplicated().any() or official.split.isna().any():fail('Bad official split')
    master['film_id']=master.film_id.astype(str).str.strip()
    if master.film_id.duplicated().any() or set(official.film_id)!=set(master.film_id):fail('Master/split ID parity')
    master['release_date_theaters']=pd.to_datetime(master.release_date_theaters,errors='coerce')
    master['signed_gap']=master.audience_score-master.critic_score
    master['absolute_gap']=master.signed_gap.abs()
    actual=master.set_index('film_id')
    official_map=official.set_index('film_id').split
    all_pred=pd.read_csv(out/'paired_predictions.csv',parse_dates=['release_date_theaters'],low_memory=False)
    if all_pred[['fold','target','film_id']].duplicated().any():fail('Duplicate outer prediction IDs')
    if all_pred.split.eq('test').any() or set(all_pred.film_id)&set(official.loc[official.split=='test','film_id']):
        fail('Final-test label/prediction leakage')
    if not all_pred.film_id.map(official_map).eq(all_pred.split).all():fail('Official split labels disagree')
    expect=actual.loc[all_pred.film_id]
    if not all_pred.release_date_theaters.reset_index(drop=True).eq(expect.release_date_theaters.reset_index(drop=True)).all():
        fail('Date mismatch')
    for target,g in all_pred.groupby('target'):
        same(g.actual,actual.loc[g.film_id,target],f'Canonical target mismatch {target}')
    saved=json.loads((out/'fold_summaries.json').read_text(encoding='utf-8'))['folds']
    if len(saved)!=len(report['executed_folds'])*4:fail('Missing fold-target summaries')
    checked=[]
    detail_dir=out/'model_details'
    for d in saved:
        fold=d['fold'];target=d['target']
        if target not in TARGETS or fold not in report['executed_folds']:fail('Unknown fold/target')
        g=all_pred[(all_pred.fold==fold)&(all_pred.target==target)].copy()
        single=pd.read_csv(detail_dir/f'predictions_{fold}_{target}.csv',parse_dates=['release_date_theaters'])
        g=g.sort_values('film_id').reset_index(drop=True)
        single=single.sort_values('film_id').reset_index(drop=True)
        if not g.film_id.equals(single.film_id):fail('Cached per-fold prediction film IDs differ')
        for m in MODELS:
            same(g[f'pred_{m}'],single[f'pred_{m}'],'Combined prediction differs from cached prediction')
        inner=pd.read_csv(detail_dir/f'inner_oof_{fold}_{target}.csv',parse_dates=['release_date_theaters'])
        calib=pd.read_csv(detail_dir/f'second_level_calibration_{fold}_{target}.csv')
        check=check_fold(g,d,inner,calib)
        if pd.Timestamp(d['training_end'])>=g.release_date_theaters.min():fail('Outer chronology violation')
        expected_split='validation' if fold=='PHASE1C_VALIDATION_EXPOSED' else 'train'
        if not g.split.eq(expected_split).all():fail('Historical/exposed evaluation split mismatch')
        if target=='absolute_gap' and d['metadata_spec'].get('parity_frozen'):
            fail('Absolute gap metadata improperly asserted as frozen')
        checked.append(check)
    dfmetrics=pd.read_csv(out/'metrics.csv')
    dfboot=pd.read_csv(out/'paired_bootstrap.csv')
    population_count=len(set(all_pred.population))
    if len(dfmetrics)!=population_count*len(TARGETS)*len(MODELS):
        fail('Metric table has missing or duplicate model/target rows')
    if dfmetrics[['population','target','model']].duplicated().any():
        fail('Duplicated metric rows')
    if dfboot[['population','target','reference','candidate']].duplicated().any():
        fail('Duplicated bootstrap rows')
    for _,row in dfmetrics.iterrows():
        data=all_pred[(all_pred.target==row.target)&(all_pred.population==row.population)]
        if len(data)!=row.n:fail('Metrics population n mismatch')
        y=data.actual.to_numpy(float);p=data[f'pred_{row.model}'].to_numpy(float)
        same([row.mae],[mean_absolute_error(y,p)],'Aggregate MAE mismatch')
        same([row.rmse],[mean_squared_error(y,p)**.5],'Aggregate RMSE mismatch')
        same([row.r2],[r2_score(y,p)],'Aggregate R2 mismatch')
    seed=signature['seed']
    for _,row in dfboot.iterrows():
        data=all_pred[(all_pred.target==row.target)&(all_pred.population==row.population)]
        v=data[f'abs_err_{row.reference}'].to_numpy(float)-data.abs_err_selected.to_numpy(float)
        same([row.mae_advantage_points],[v.mean()],'Bootstrap point contrast mismatch')
        rng=np.random.default_rng(seed)
        draws=np.array([np.mean(v[rng.integers(0,len(v),size=len(v))]) for _ in range(int(row.repetitions))])
        same([row.percentile_2p5,row["median"],row.percentile_97p5],np.quantile(draws,[.025,.5,.975]),'Bootstrap quantile mismatch')
        seed+=1
    status={'status':'PASS_INDEPENDENT_FOUR_TARGET_STACKING_AUDIT',
            'fold_target_models_checked':len(checked),
            'prediction_rows_reconciled':len(all_pred),
            'inner_oof_rows_checked':int(sum(x['inner_n'] for x in checked)),
            'second_level_calibration_rows_checked':int(sum(x['calibration_n'] for x in checked)),
            'published_metric_rows_checked':len(dfmetrics),
            'paired_bootstrap_rows_checked':len(dfboot),
            'official_split_and_film_ID_parity':True,
            'all_selected_model_weights_and_coefficients_recomputed':True,
            'no_final_test_predictions':True,
            'caveat':'Saved-output consistency only; no proof of original metadata model numeric parity or prerelease availability of reviews'}
    (out/'independent_verification_summary.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    return status

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    try:
        print(json.dumps(verify(args.output),indent=2))
    except Exception as e:
        print(f'INDEPENDENT AUDIT FAILED: {type(e).__name__}: {e}')
        raise
