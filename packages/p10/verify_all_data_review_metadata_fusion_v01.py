#!/usr/bin/env python3
"""Independent saved-output verifier for DMC retrospective nonchronological all-film CV.

Checks source hashes, score arithmetic, all-film/film-fold parity, cached train-only
stacking/model selection, metrics, and bootstrap results. It does not refit base
models or prove the validity of the original Rotten Tomatoes source records.
"""
from __future__ import annotations
import argparse
import json
import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from cross_corpus_analysis import canonical_inputs

TARGETS=['critic_score','audience_score','signed_gap','absolute_gap']
MODELS=['dummy_median','metadata','review','equal_blend','convex','ridge_stack','selected']


def close(a,b,atol=1e-6):
    if not np.isclose(float(a),float(b),atol=atol,rtol=0):
        raise AssertionError(f'Numerical mismatch: {a!r} vs {b!r}')


def check(condition,message):
    if not bool(condition):raise AssertionError(message)


def file_hash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load(p):return json.loads(p.read_text(encoding='utf-8'))


def fit_convex(g):
    yy=g.actual.to_numpy(float);mm=g.pred_metadata.to_numpy(float);rr=g.pred_review.to_numpy(float)
    vals={str(round(i/20,2)):float(np.abs(yy-((1-i/20)*mm+i/20*rr)).mean()) for i in range(21)}
    w=min((round(i/20,2) for i in range(21)),key=lambda x:(vals[str(x)],x))
    return w,vals


def verify_stack(g,alpha):
    model=Ridge(alpha=alpha,solver='svd')
    model.fit(g[['pred_metadata','pred_review']],g.actual)
    return (float(model.intercept_),float(model.coef_[0]),float(model.coef_[1]))


def recalc_boot(d,n,seed):
    vals=d.to_numpy(float);rng=np.random.default_rng(int(seed))
    sample=np.empty(n,float)
    for j in range(n):
        sample[j]=float(vals[rng.integers(0,len(vals),size=len(vals))].mean())
    return [float(vals.mean()),*np.quantile(sample,[.025,.5,.975]).tolist()]


def verify(folder):
    out=Path(folder).resolve()
    cfg=load(out/'run_signature.json')
    summary=load(out/'analysis_summary.json')
    fs=load(out/'fold_summaries.json')['folds']
    check(summary['status'].startswith('PASS_'),'Experiment not marked PASS')
    check(summary['study_type']=='NONCHRONOLOGICAL_ALL_CANONICAL_FILMS_RETROSPECTIVE_RECONSTRUCTION',
          'Unexpected experiment type')
    check(summary['original_phase1c_test_reused_for_exploratory_CV'] is True,
          'Original test exposure not acknowledged')
    for name,p in summary['input_paths'].items():
        check(Path(p).is_file(),'Missing source file '+name)
        check(file_hash(Path(p))==cfg['input_sha256'][name],name+' source-hash mismatch')
    for name,v in cfg['code_sha256'].items():
        check(file_hash(outside:=Path(__file__).resolve().parent/name)==v,
              name+' source-code hash mismatch')
    p=pd.read_csv(out/'all_data_oof_predictions.csv',dtype={'film_id':'string'})
    m=pd.read_csv(out/'metrics.csv')
    b=pd.read_csv(out/'paired_bootstrap.csv')
    check(set(p.target)==set(TARGETS),'Targets not all present')
    check(p[['film_id','target']].notna().all().all(),'Null film IDs or targets')
    check(not p.duplicated(['film_id','target']).any(),'Duplicate film target across outer folds')
    check(all(p.groupby('target').size()==p.film_id.nunique()),'Unequal target film coverage')
    check(len(p)==4*p.film_id.nunique(),'Expected 4 prediction rows per film')
    check(p.film_id.nunique()==summary['actual_cv_films'],'Prediction film count != summary')
    master,splits=canonical_inputs(Path(summary['input_paths']['master']),Path(summary['input_paths']['splits']))
    official=splits.set_index('film_id')['split'].to_dict()
    check(set(p.film_id.astype(str)).issubset(set(official)),'Predictions contain noncanonical film IDs')
    check((p.split.astype(str)==p.film_id.astype(str).map(official)).all(),
          'Exported official Phase1C assignments not consistent with original split file')
    master_index=master.set_index('film_id')
    for target in ['critic_score','audience_score']:
        t=p[p.target==target]
        exp=t.film_id.astype(str).map(master_index[target].to_dict()).to_numpy(float)
        check(np.allclose(t.actual.to_numpy(float),exp,atol=1e-8),
              'Actual outcome differs from canonical source: '+target)
    if not cfg['quick']:
        check(set(p.film_id.astype(str))==set(master.film_id.astype(str)),
              'Not every canonical film appears in all-film CV')
    if not cfg['quick']:
        check(p.film_id.nunique()==summary['coverage']['canonical_films'],
              'Full run omitted canonical films')
        check(set(p.split)=={'train','validation','test'},'Official groups missing')
    check((p.review_eligible==(p.reviews_in_document>=cfg['min_reviews'])).all(),
          'Review threshold mismatch')
    piv=p.pivot(index='film_id',columns='target',values='actual')
    check(np.allclose(piv['signed_gap'],piv['audience_score']-piv['critic_score'],atol=1e-7),
          'Signed Gap not equal audience minus critic')
    check(np.allclose(piv['absolute_gap'],np.abs(piv['signed_gap']),atol=1e-7),
          'Absolute Gap not abs signed gap')
    check((p[['actual']+['pred_'+x for x in MODELS]].apply(pd.to_numeric,errors='coerce').notna().all().all()),
          'Invalid numeric predictions')
    check(len(fs)==cfg['outer_folds'],'Incorrect number of outer folds')
    seen=set()
    n_inner=0;n_l2=0
    for fold in fs:
        f=fold['fold'];fold_pred=p[p.outer_fold==f]
        check(len(fold_pred)==fold['eval_films']*4,'Fold count mismatch '+f)
        ev=set(fold_pred.film_id)
        check(not(seen&ev),'Repeated film in multiple outer folds')
        seen|=ev
        check(len(ev)==fold['eval_films'],'Incorrect fold film IDs')
        tr_ids=set(p.film_id)-ev
        h=hashlib.sha256('\n'.join(sorted(map(str,tr_ids))).encode()).hexdigest()
        check(h==fold['train_film_ids_sha256'],'Fold training-ID hash mismatch')
        evh=hashlib.sha256('\n'.join(sorted(map(str,ev))).encode()).hexdigest()
        check(evh==fold['eval_film_ids_sha256'],'Fold eval-ID hash mismatch')
        detail=out/'model_details'
        small=pd.read_csv(detail/f'predictions_{f}.csv',dtype={'film_id':'string'})
        check(len(small)==len(fold_pred),'Detail and aggregate fold counts differ')
        check(set(small.film_id)==ev,'Detail fold film ID mismatch')
        # Verify exact prediction values between aggregate and per-fold checkpoint.
        join=fold_pred.merge(small,on=['film_id','target'],suffixes=('_agg','_saved'),validate='one_to_one')
        for model in MODELS:
            check(np.allclose(join[f'pred_{model}_agg'],join[f'pred_{model}_saved'],atol=1e-7),
                  'Aggregate/detail prediction mismatch '+f+'/'+model)
        inn=pd.read_csv(detail/f'inner_oof_{f}.csv',dtype={'film_id':'string'})
        cal=pd.read_csv(detail/f'level2_calibration_{f}.csv',dtype={'film_id':'string'})
        n_inner+=len(inn);n_l2+=len(cal)
        check(set(inn.target)==set(TARGETS),'Inner target set mismatch')
        check(not set(inn.film_id)&ev,'Inner OOF/outer eval overlap')
        check(inn.film_id.nunique()==fold['train_films'],'Inner OOF not full training coverage')
        check(len(inn)==fold['train_films']*4,'Inner coverage across targets incomplete')
        check(not inn.duplicated(['film_id','target']).any(),'Duplicate inner OOF')
        check(not cal.duplicated(['film_id','target']).any(),'Duplicate level2 calibration')
        for t in TARGETS:
            one=fold_pred[fold_pred.target==t]
            # Recompute dummy median solely from the corresponding outer train labels.
            tr_idx=list(map(str,tr_ids))
            if t in ('critic_score','audience_score'):
                true_train=master_index.loc[tr_idx,t].astype(float).to_numpy()
            else:
                signed=(master_index.loc[tr_idx,'audience_score'].astype(float)-
                        master_index.loc[tr_idx,'critic_score'].astype(float)).to_numpy()
                true_train=signed if t=='signed_gap' else np.abs(signed)
            expected_median=float(np.median(true_train))
            check(np.allclose(one.pred_dummy_median,expected_median,atol=1e-7),
                  'Dummy baseline not trained exclusively on outer training films')
            absent=one.loc[~one.review_eligible]
            check(np.allclose(absent.pred_review,expected_median,atol=1e-7),
                  'Review-only missing-document fallback is not outer-train median')
            tr=inn[(inn.target==t)&(inn.review_eligible)]
            selection=fold['target_selection'][t]
            alpha=selection['final_ridge_stack']['alpha']
            w,grid=fit_convex(tr)
            close(w,selection['final_convex_review_weight'])
            for key,val in grid.items():close(val,selection['final_convex_grid'][key])
            par=verify_stack(tr,alpha)
            for key,v in zip(('intercept','coef_metadata','coef_review'),par):
                close(v,selection['final_ridge_stack'][key])
            c=cal[cal.target==t]
            check(len(c)==selection['calibration_rows'],'Calibration row count mismatch')
            scores={n:float(np.abs(c.actual-c['pred_'+n]).mean())
                    for n in ['dummy_median','metadata','review','equal_blend','convex','ridge_stack']}
            for key,val in scores.items():close(val,selection['level2_scores'][key])
            single=min(['dummy_median','metadata','review'],key=lambda n:(scores[n],n))
            fused=min(['equal_blend','convex','ridge_stack'],key=lambda n:(scores[n],n))
            best=fused if scores[single]-scores[fused]>=selection['min_gain_pct']*scores[single] else single
            check(selection['best_standalone']==single and selection['best_fusion']==fused
                  and selection['selected_method']==best,'Incorrect training-only method selection')
            mm=one.pred_metadata.to_numpy(float);rr=one.pred_review.to_numpy(float)
            good=one.review_eligible.to_numpy(bool)
            expected={
                'equal_blend':np.where(good,(mm+rr)/2,mm),
                'convex':np.where(good,(1-w)*mm+w*rr,mm),
                'ridge_stack':np.where(good,par[0]+par[1]*mm+par[2]*rr,mm)}
            for name,vals in expected.items():
                check(np.allclose(one['pred_'+name],vals,atol=1e-6),f+' '+t+' '+name+' arithmetic mismatch')
            selected=(one.pred_dummy_median.to_numpy(float) if best=='dummy_median' else
                      np.where(good,one['pred_'+best],mm))
            check(np.allclose(one.pred_selected,selected,atol=1e-6),'Selected prediction mismatch')
            check((one.selected_method==best).all(),'Selected label mismatch')
            ref=(one.pred_dummy_median.to_numpy(float) if single=='dummy_median' else
                      np.where(good,one['pred_'+single],mm))
            check(np.allclose(one.pred_training_selected_standalone,ref,atol=1e-6),
                  'Training-selected standalone mismatch')
            for name in MODELS:
                check(np.allclose(one['abs_err_'+name],abs(one.actual-one['pred_'+name]),atol=1e-6),
                      'Absolute error column mismatch '+name)
            check(np.allclose(one['abs_err_training_selected_standalone'],abs(one.actual-ref),atol=1e-6),
                  'Training-only best standalone absolute error mismatch')
    check(seen==set(p.film_id),'Outer fold coverage not exact')
    for row in m.itertuples(index=False):
        d=p[p.target==row.target]
        if row.population=='all_canonical_films': pass
        elif row.population=='review_eligible':d=d[d.review_eligible]
        elif row.population=='below_min_review_support':d=d[~d.review_eligible]
        elif row.population.startswith('official_'):
            name=row.population.split('_')[1];d=d[d.split==name]
        elif row.population.startswith('reviews_'):
            band=row.population[8:]
            v=d.reviews_in_document
            masks={'0':v==0,'1–4':(v>0)&(v<5),'5–9':(v>=5)&(v<10),
                   '10–49':(v>=10)&(v<50),'50–199':(v>=50)&(v<200),'200+':v>=200}
            d=d[masks[band]]
        else:raise AssertionError('Unknown population: '+row.population)
        check(len(d)==int(row.n_films),'Metric population N mismatch')
        computed=[np.abs(d.actual-d['pred_'+row.model]).mean(),
                  np.sqrt(np.square(d.actual-d['pred_'+row.model]).mean()),
                  r2_score(d.actual,d['pred_'+row.model]) if len(d)>1 and d.actual.std()>0 else None]
        for key,val in zip(('mae','rmse','r2'),computed):
            published=getattr(row,key)
            if val is None:check(pd.isna(published),'Expected NA R2')
            else:close(published,val)
    compare={
        'selected_vs_dummy_median':('dummy_median','selected'),
        'selected_vs_metadata':('metadata','selected'),
        'selected_vs_review':('review','selected'),
        'selected_vs_training_selected_standalone':('training_selected_standalone','selected'),
        'ridge_stack_vs_dummy_median':('dummy_median','ridge_stack'),
        'ridge_stack_vs_metadata':('metadata','ridge_stack'),
        'ridge_stack_vs_review':('review','ridge_stack'),
        'equal_blend_vs_review':('review','equal_blend')}
    for i,t in enumerate(sorted(TARGETS)):
        allp=p[p.target==t]
        for pop in ['all_canonical_films','review_eligible']:
            dd=allp if pop=='all_canonical_films' else allp[allp.review_eligible]
            for j,(name,(ref,cand)) in enumerate(compare.items()):
                row=b[(b.population==pop)&(b.target==t)&(b.comparison==name)]
                check(len(row)==1,'Missing/duplicate bootstrap comparison')
                row=row.iloc[0]
                seed=cfg['seed']+10000+i*100+j*10+(1 if pop=='review_eligible' else 0)
                fields=recalc_boot(dd['abs_err_'+ref]-dd['abs_err_'+cand],int(row.repetitions),seed)
                for col,val in zip(('advantage_points','percentile_2p5','median','percentile_97p5'),fields):
                    close(row[col],val,1e-6)
    status={'status':'PASS_INDEPENDENT_NONCHRONOLOGICAL_ALL_DATA_AUDIT',
        'actual_cv_films':p.film_id.nunique(),'target_predictions':len(p),
        'outer_folds':len(fs),'inner_oof_prediction_rows_checked':n_inner,
        'level2_calibration_rows_checked':n_l2,
        'metric_rows_recomputed':len(m),'bootstrap_rows_recomputed':len(b),
        'all_original_test_films_explicitly_included':bool((p.split=='test').any()),
        'no_in_sample_predictions_reported_as_outer_oof':True,
        'review_corpus_not_refit_by_verifier':True,
        'not_a_prerelease_or_fresh_holdout_test':True,
        'caveat':'Saved-output arithmetic and split consistency audit; not proof of raw review mapping validity, metadata-frozen parity, or prerelease availability'}
    (out/'independent_verification_summary.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    return status


def cli():
    a=argparse.ArgumentParser();a.add_argument('--output',required=True);args=a.parse_args()
    report=verify(args.output)
    print(json.dumps(report,indent=2))


if __name__=='__main__':cli()
