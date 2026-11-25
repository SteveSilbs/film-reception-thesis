#!/usr/bin/env python3
"""DMC Chapter 2: all-film nonchronological retrospective metadata + critic-review fusion.

All canonical films, INCLUDING the previously held-out Phase1C test films, are
assigned to shuffled outer cross-validation folds. The historical test is NOT
untouched in this analysis and these results are NOT prerelease forecasts.

Sparse critic reviews are fitted only on training films with >= min_reviews.
Missing/low-review evaluation films remain in the all-film comparison: the
review-only estimator uses the training-target median, while fused predictions
use the metadata prediction. An additional eligible-film-only comparison is
reported, using exactly the same outer predictions.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from cross_corpus_analysis import (canonical_inputs, resolve_column,
                                   resolve_master_archive_map, aggregate_review_text)
from metadata_plot_fusion_reference_v01 import (ALL_63, SEEDS, metadata_pred,
                                                 sha256, write_json)
from metadata_review_stacking_core_v01 import gap_metadata_predict, TARGETS, MODELS

VERSION = 'v0.1'
DEFAULT_MASTER='data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
DEFAULT_SPLITS='data/processed/phase1c_temporal_split_assignments_v01.parquet'
DEFAULT_REVIEWS='data/raw/rotten_tomatoes_movie_reviews.csv'
DEFAULT_OUT='reports/chapter2/all_data_nonchronological_review_metadata_fusion_v01'
MODEL_COLS={m:'pred_'+m for m in MODELS}
ALL_FILMS='all_canonical_films'
REVIEW_ELIGIBLE='review_eligible'
NO_REVIEW='below_min_review_support'


def utc_now(): return datetime.now(timezone.utc).isoformat()


def check_ids(df,label):
    if df.film_id.isna().any() or df.film_id.duplicated().any() or (df.film_id.astype(str).str.strip()=='').any():
        raise ValueError('Duplicate, null or blank film_id in '+label)


def load_full(master,split,review,out,args):
    m,s=canonical_inputs(master,split)
    m=m.drop(columns=[c for c in ['split','split_assignment','temporal_split','phase1c_split','data_split','partition','subset'] if c in m],errors='ignore')
    needed=ALL_63+['film_id','release_date_theaters','critic_score','audience_score']
    missing=sorted(set(needed)-set(m.columns))
    if missing:raise ValueError('Canonical master missing required columns: '+repr(missing))
    d=m.merge(s,on='film_id',how='inner',validate='one_to_one')
    check_ids(d,'canonical master/official split merge')
    if len(d)!=len(m) or set(d.split.unique())!={'train','validation','test'}:
        raise ValueError('All three official Phase1C groups must be present with exact film-ID parity')
    d['release_date_theaters']=pd.to_datetime(d.release_date_theaters,errors='coerce')
    if d.release_date_theaters.isna().any():raise ValueError('Missing theatrical dates')
    for target in ('critic_score','audience_score'):
        d[target]=pd.to_numeric(d[target],errors='coerce')
        if d[target].isna().any() or not d[target].between(0,100).all():
            raise ValueError(target+' missing or outside 0–100')
    d['signed_gap']=d.audience_score-d.critic_score
    d['absolute_gap']=d.signed_gap.abs()
    header=pd.read_csv(review,nrows=0).columns.tolist()
    shell=pd.DataFrame(columns=header)
    review_key=resolve_column(shell,args.review_movie_key,
        ['id','film_id','rt_movie_id','movie_id','rotten_tomatoes_id'],'review movie key')
    text_col=resolve_column(shell,None,['reviewText','review_text','text','review'],'review text')
    id_col=resolve_column(shell,None,['reviewId','review_id'],'review ID')
    mapping,map_audit=resolve_master_archive_map(m,review,review_key,args.master_key,
                       Path(args.review_map) if args.review_map else None,out)
    # The full canonical film ID set is included by explicit user request.
    texts,ra=aggregate_review_text(review,mapping,set(d.film_id),out,review_key,text_col,id_col,0,0)
    d=d.merge(texts[['film_id','document','reviews_in_document','eligible_unique_reviews_before_cap']],
              on='film_id',how='left',validate='one_to_one')
    d['document']=d.document.fillna('').astype(str)
    d['reviews_in_document']=d.reviews_in_document.fillna(0).astype(int)
    d['eligible_unique_reviews_before_cap']=d.eligible_unique_reviews_before_cap.fillna(0).astype(int)
    d['review_eligible']=(d.reviews_in_document>=args.min_reviews) & d.document.str.strip().ne('')
    d=d.sort_values('film_id').reset_index(drop=True)
    assert len(d)==len(m)
    coverage={'canonical_films':len(d),'review_eligible':int(d.review_eligible.sum()),
              'below_min_review_support':int((~d.review_eligible).sum()),
              'zero_review_films':int(d.reviews_in_document.eq(0).sum()),
              'positive_below_threshold':int(((d.reviews_in_document>0)&(~d.review_eligible)).sum()),
              'by_original_phase1c':{k:{'total':int(len(g)),'review_eligible':int(g.review_eligible.sum())}
                  for k,g in d.groupby('split')},
              'min_reviews':int(args.min_reviews),'max_reviews':'ALL_AVAILABLE',
              'total_review_excerpts_across_canonical':int(d.reviews_in_document.sum())}
    ra['full_all_data_mode']=True
    ra['previous_development_only_counter_is_now_all_data']=True
    return d,coverage,map_audit,ra


def labels_by_decade(d,n_splits):
    years=d.release_date_theaters.dt.year.to_numpy(int)
    val=np.floor_divide(years,10)*10
    counts=pd.Series(val).value_counts()
    strata=np.array([str(v) if counts.loc[v]>=n_splits else 'OTHER' for v in val])
    if pd.Series(strata).value_counts().min()<n_splits:
        return np.zeros(len(d),dtype=int)
    return strata


def outer_splits(d,n_splits,seed):
    strata=labels_by_decade(d,n_splits)
    skf=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    return [(tr,te) for tr,te in skf.split(np.zeros(len(d)),strata)]


def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return {'mae':float(mean_absolute_error(y,p)),
            'rmse':float(np.sqrt(mean_squared_error(y,p))),
            'r2':float(r2_score(y,p)) if len(y)>1 and np.std(y)>0 else None}


def fit_base_models(train,ev,args):
    """First-stage models: all-film metadata; review model fitted only to eligible text."""
    pm={};meta_spec={}
    for t in TARGETS:
        if t in ('critic_score','audience_score'):
            p,s=metadata_pred(train,ev,t,'ALLDATA_NONCHRONOLOGICAL',args.rf_trees,args.rf_seeds,args.jobs,args.hgb_iter)
        else:
            p,s=gap_metadata_predict(train,ev,t,args)
        pm[t]=np.asarray(p,float);meta_spec[t]=s
    matched=train.loc[train.review_eligible]
    if len(matched)<max(args.min_review_train,2):
        raise ValueError(f'Only {len(matched)} review-eligible training films; require >= {args.min_review_train}')
    vec=TfidfVectorizer(lowercase=True,strip_accents='unicode',ngram_range=(1,2),
        min_df=args.min_df,max_df=.95,max_features=args.vocab,sublinear_tf=True,stop_words="english")
    x=vec.fit_transform(matched.document.tolist())
    rmodel=Ridge(alpha=args.review_alpha,solver='lsqr')
    rmodel.fit(x,matched[TARGETS].to_numpy(float))
    pr={}
    for i,t in enumerate(TARGETS):
        pr[t]=np.full(len(ev),float(train[t].median()),dtype=float)
    eval_eligible=ev.review_eligible.to_numpy(bool)
    if eval_eligible.any():
        pred=rmodel.predict(vec.transform(ev.loc[eval_eligible,'document'].tolist()))
        for i,t in enumerate(TARGETS):pr[t][eval_eligible]=pred[:,i]
    return pm,pr,{'metadata':meta_spec,'review':{'n_train_documents':len(matched),
             'vocabulary_size':int(x.shape[1]),'nonzero_tfidf_entries':int(x.nnz),
             'min_df':args.min_df,'max_features':args.vocab,'alpha':args.review_alpha,
             'ngram_range':[1,2]}}


def prediction_frames(ev,pm,pr,fold,train_medians):
    records=[]
    ids=ev[['film_id','split','release_date_theaters','reviews_in_document','review_eligible']].copy()
    for t in TARGETS:
        tmp=ids.copy()
        tmp['target']=t;tmp['actual']=ev[t].to_numpy(float)
        tmp['outer_fold']=fold
        tmp['pred_metadata']=pm[t];tmp['pred_review']=pr[t]
        tmp['pred_dummy_median']=float(train_medians[t])
        records.append(tmp)
    out=pd.concat(records,ignore_index=True)
    if out.duplicated(['film_id','target']).any():raise ValueError('Duplicate film predictions in fold')
    return out


def base_oof(outer_train,args,fold):
    batches=[]; specs=[]
    for i,(tr,ev) in enumerate(outer_splits(outer_train,args.inner_folds,args.seed+1000+fold)):
        t=outer_train.iloc[tr].copy().reset_index(drop=True)
        e=outer_train.iloc[ev].copy().reset_index(drop=True)
        if set(t.film_id)&set(e.film_id):raise ValueError('Inner train/eval overlap')
        pm,pr,s=fit_base_models(t,e,args)
        pred=prediction_frames(e,pm,pr,f'INNER{i+1}',t[TARGETS].median().to_dict())
        batches.append(pred)
        specs.append({'fold':f'INNER{i+1}','train_films':len(t),'eval_films':len(e),
                      'train_review_eligible':int(t.review_eligible.sum()),
                      'eval_review_eligible':int(e.review_eligible.sum())})
        print(f'    {fold}: inner {i+1}/{args.inner_folds} completed',flush=True)
    oof=pd.concat(batches,ignore_index=True)
    for target,g in oof.groupby('target'):
        if len(g)!=len(outer_train) or set(g.film_id)!=set(outer_train.film_id) or g.film_id.duplicated().any():
            raise AssertionError(f'Inner OOF coverage violation for {target}')
    return oof,specs


def fit_convex(cal):
    from sklearn.metrics import mean_absolute_error
    y=cal.actual.to_numpy(float)
    m=cal.pred_metadata.to_numpy(float);r=cal.pred_review.to_numpy(float)
    grid=[round(x/20,2) for x in range(21)]
    vals={str(x):float(mean_absolute_error(y,(1-x)*m+x*r)) for x in grid}
    best=min(grid,key=lambda w:(vals[str(w)],w))
    return float(best),vals


def fit_stack(cal,alpha):
    model=Ridge(alpha=alpha,solver='svd')
    model.fit(cal[['pred_metadata','pred_review']].to_numpy(float),cal.actual.to_numpy(float))
    return {'intercept':float(model.intercept_),'coef_metadata':float(model.coef_[0]),
            'coef_review':float(model.coef_[1]),'alpha':float(alpha)}


def stack_apply(v,par):
    return par['intercept']+par['coef_metadata']*v.pred_metadata.to_numpy(float)+par['coef_review']*v.pred_review.to_numpy(float)


def select_model(inner,args):
    """Second-level internal CV for train-only method selection on review-eligible rows.

    A second-level model is trained only on a subset of inner OOF base predictions
    and scored on a disjoint second-level subset. These internal calibration
    scores are exploratory because first-stage inner fits share training data;
    outer-fold predictions supply the independent cross-fit comparison.
    """
    ok=inner.loc[inner.review_eligible].reset_index(drop=True)
    if len(ok)<args.second_folds*args.min_second_train:
        raise ValueError('Too few review-eligible inner OOF films for level-2 calibration')
    folds=KFold(n_splits=args.second_folds,shuffle=True,random_state=args.seed+999)
    chunks=[]
    for ci,(tr,te) in enumerate(folds.split(ok)):
        prior=ok.iloc[tr];hold=ok.iloc[te].copy()
        w,_=fit_convex(prior)
        stack=fit_stack(prior,args.stack_alpha)
        hold['pred_equal_blend']=(hold.pred_metadata+hold.pred_review)/2
        hold['pred_convex']=(1-w)*hold.pred_metadata+w*hold.pred_review
        hold['pred_ridge_stack']=stack_apply(hold,stack)
        hold['level2_fold']=ci+1
        chunks.append(hold)
    diag=pd.concat(chunks,ignore_index=True)
    scores={name:float(mean_absolute_error(diag.actual,diag[f'pred_{name}']))
            for name in ['dummy_median','metadata','review','equal_blend','convex','ridge_stack']}
    single=min(['dummy_median','metadata','review'],key=lambda k:(scores[k],k))
    fusion=min(['equal_blend','convex','ridge_stack'],key=lambda k:(scores[k],k))
    delta=scores[single]-scores[fusion]
    selected=fusion if delta>=args.min_gain_pct*scores[single] else single
    weight,grid=fit_convex(ok)
    stack=fit_stack(ok,args.stack_alpha)
    return {'calibration_rows':len(diag),'level2_scores':scores,
            'best_standalone':single,'best_fusion':fusion,
            'fusion_improvement':float(delta),'min_gain_pct':args.min_gain_pct,
            'selected_method':selected,'final_convex_review_weight':weight,
            'final_convex_grid':grid,'final_ridge_stack':stack},diag


def apply_models(outer,training_summary):
    """Apply final frozen inner-fit meta model; missing review always metadata fallback."""
    d=outer.copy();eligible=d.review_eligible.to_numpy(bool)
    m=d.pred_metadata.to_numpy(float);r=d.pred_review.to_numpy(float)
    par=training_summary['final_ridge_stack'];w=training_summary['final_convex_review_weight']
    d['pred_equal_blend']=np.where(eligible,(m+r)/2,m)
    d['pred_convex']=np.where(eligible,(1-w)*m+w*r,m)
    d['pred_ridge_stack']=np.where(eligible,stack_apply(d,par),m)
    s=training_summary['selected_method']
    d['pred_selected']=(d['pred_dummy_median'] if s=='dummy_median' else
                        np.where(eligible,d['pred_'+s].to_numpy(float),m))
    standalone=training_summary['best_standalone']
    d['pred_training_selected_standalone']=(d['pred_dummy_median'] if standalone=='dummy_median' else
                        np.where(eligible,d['pred_'+standalone].to_numpy(float),m))
    d['selected_method']=s
    for name in MODELS:
        d['abs_err_'+name]=np.abs(d.actual.to_numpy(float)-d['pred_'+name].to_numpy(float))
    d['abs_err_training_selected_standalone']=abs(d.actual-d.pred_training_selected_standalone)
    return d


def text_count_band(v):
    if v==0:return '0'
    if v<5:return '1–4'
    if v<10:return '5–9'
    if v<50:return '10–49'
    if v<200:return '50–199'
    return '200+'


def summarize_predictions(p):
    n=p.groupby(['film_id','target']).size()
    if n.max()!=1 or len(p)!=p.film_id.nunique()*len(TARGETS):
        raise AssertionError('Each film must receive exactly one outer OOF prediction per target')
    rows=[]
    for target,d in p.groupby('target',sort=True):
        scopes=[(ALL_FILMS,d),(REVIEW_ELIGIBLE,d[d.review_eligible]),(NO_REVIEW,d[~d.review_eligible])]
        scopes += [('official_'+grp+'_EXPLORATORY',d[d.split==grp]) for grp in ['train','validation','test']]
        for pop,g in scopes:
            if not len(g):continue
            for name in MODELS:
                rows.append({'population':pop,'target':target,'model':name,'n_films':len(g),
                             **metrics(g.actual,g[f'pred_{name}'])})
        for band,g in d.groupby(d.reviews_in_document.map(text_count_band),sort=True):
            for name in ['dummy_median','metadata','review','ridge_stack','selected']:
                rows.append({'population':'reviews_'+band,'target':target,'model':name,'n_films':len(g),
                             **metrics(g.actual,g[f'pred_{name}'])})
    return pd.DataFrame(rows)


def bootstrap(differences,n,seed):
    x=np.asarray(differences,float)
    rng=np.random.default_rng(seed)
    draws=np.empty(n,float)
    for k in range(n):
        idx=rng.integers(0,len(x),size=len(x))
        draws[k]=x[idx].mean()
    q=np.quantile(draws,[.025,.5,.975]);return {
        'n_films':len(x),'advantage_points':float(x.mean()),
        'percentile_2p5':float(q[0]),'median':float(q[1]),'percentile_97p5':float(q[2]),
        'repetitions':int(n),
        'note':'Conditional paired film bootstrap on fixed nonchronological OOF predictions; not an independent holdout or model-selection-adjusted CI'}


def make_bootstraps(p,args):
    out=[]
    comparisons={
        'selected_vs_dummy_median':('dummy_median','selected'),
        'selected_vs_metadata':('metadata','selected'),
        'selected_vs_review':('review','selected'),
        'selected_vs_training_selected_standalone':('training_selected_standalone','selected'),
        'ridge_stack_vs_dummy_median':('dummy_median','ridge_stack'),
        'ridge_stack_vs_metadata':('metadata','ridge_stack'),
        'ridge_stack_vs_review':('review','ridge_stack'),
        'equal_blend_vs_review':('review','equal_blend')}
    for i,(target,t) in enumerate(p.groupby('target',sort=True)):
        for pop,dd in [(ALL_FILMS,t),(REVIEW_ELIGIBLE,t[t.review_eligible])]:
            for j,(key,(reference,candidate)) in enumerate(comparisons.items()):
                delta=dd['abs_err_'+reference]-dd['abs_err_'+candidate]
                out.append({'population':pop,'target':target,'comparison':key,
                            **bootstrap(delta,args.bootstrap,args.seed+10000+i*100+j*10+(1 if pop==REVIEW_ELIGIBLE else 0))})
    return pd.DataFrame(out)


def charts(metric,preds,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    main=metric[metric.population==REVIEW_ELIGIBLE]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,t in zip(axes.ravel(),TARGETS):
        sub=main[main.target==t].set_index('model')
        models=['dummy_median','metadata','review','equal_blend','convex','ridge_stack','selected']
        v=sub.loc[models,'mae'].to_numpy(float)
        bars=ax.bar(models,v)
        ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=8)
        ax.set(title=t.replace('_',' ').title(),ylabel='MAE (lower better)')
        ax.tick_params(axis='x',rotation=42)
        ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.suptitle('Nonchronological OOF: metadata vs critic-review TF-IDF, eligible films')
    fig.tight_layout();fig.savefig(out/'01_matched_review_MAE_by_target.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,t in zip(axes.ravel(),TARGETS):
        g=preds[preds.target==t]
        xs=[];md=[];rv=[];st=[]
        for fold,v in g.groupby('outer_fold',sort=True):
            xs.append(fold);md.append(v.abs_err_metadata.mean());rv.append(v.abs_err_review.mean());st.append(v.abs_err_selected.mean())
        ax.plot(xs,md,'o-',label='Metadata');ax.plot(xs,rv,'s-',label='Review');ax.plot(xs,st,'^-',label='Selected')
        ax.set(title=t.replace('_',' ').title(),ylabel='All-film MAE')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('All canonical films: shuffled outer-fold performance')
    fig.tight_layout();fig.savefig(out/'02_outer_fold_MAE.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    a=preds[(preds.target=='audience_score')&(preds.review_eligible)]
    for label in ['metadata','review','selected']:
        ax.scatter(a.actual,a['pred_'+label],s=8,alpha=.11,label=label,rasterized=True)
    ax.plot([0,100],[0,100],'--',linewidth=1,color='black')
    ax.set(xlabel='Observed Audience Score',ylabel='Out-of-fold reconstructed Score',
           title='Audience: nonchronological review-supported films')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'03_audience_score_scatter.png',dpi=160);plt.close(fig)


def run(args):
    repo=Path(args.repo).expanduser().resolve()
    out=(Path(args.output).expanduser().resolve() if args.output else repo/(DEFAULT_OUT+('_QUICK' if args.quick else '')))
    out.mkdir(parents=True,exist_ok=True)
    paths={'master':Path(args.master).resolve() if args.master else repo/DEFAULT_MASTER,
           'splits':Path(args.splits).resolve() if args.splits else repo/DEFAULT_SPLITS,
           'reviews':Path(args.reviews).resolve() if args.reviews else repo/DEFAULT_REVIEWS}
    for name,path in paths.items():
        if not path.is_file():raise FileNotFoundError(f'Missing {name}: {path}')
    hashes={name:sha256(path) for name,path in paths.items()}
    code_files=['all_data_review_metadata_fusion_v01.py','metadata_review_stacking_core_v01.py',
                'metadata_plot_fusion_reference_v01.py','cross_corpus_analysis.py']
    code_hashes={name:sha256(Path(__file__).resolve().parent/name) for name in code_files}
    cfg={'version':VERSION,'input_sha256':hashes,'code_sha256':code_hashes,
         'review_map_sha256':sha256(Path(args.review_map)) if args.review_map else None,
         'min_reviews':args.min_reviews,'master_key':args.master_key,'review_movie_key':args.review_movie_key,
         'review_map':args.review_map,'rf_trees':args.rf_trees,'rf_seeds':args.rf_seeds,'hgb_iter':args.hgb_iter,
         'hgb_min_leaf':args.hgb_min_leaf,'vocab':args.vocab,'min_df':args.min_df,
         'review_alpha':args.review_alpha,'stack_alpha':args.stack_alpha,
         'outer_folds':args.outer_folds,'inner_folds':args.inner_folds,
         'second_folds':args.second_folds,'min_gain_pct':args.min_gain_pct,
         'seed':args.seed,'bootstrap':args.bootstrap,'jobs':args.jobs,'quick':args.quick,
         'quick_film_limit':args.quick_film_limit,'min_review_train':args.min_review_train,
         'min_second_train':args.min_second_train}
    sign=out/'run_signature.json'
    if sign.exists():
        previous=json.loads(sign.read_text(encoding='utf-8'))
        if previous!=cfg:raise ValueError('Run signature mismatch (inputs or code changed). Use a NEW --output folder or restore original settings.')
    else:
        if (out/'analysis_summary.json').exists():raise ValueError('Output contains old summary without matching signature')
        write_json(cfg,sign)
    summary={'version':VERSION,'status':'RUNNING','created_utc':utc_now(),
             'study_type':'NONCHRONOLOGICAL_ALL_CANONICAL_FILMS_RETROSPECTIVE_RECONSTRUCTION',
             'retrospective':True,'prerelease_prediction':False,'chronological_prediction':False,
             'original_phase1c_test_reused_for_exploratory_CV':True,
             'former_test_independence_preserved_for_this_study':False,
             'input_paths':{name:str(path) for name,path in paths.items()},
             'input_sha256':hashes,'code_sha256':code_hashes,
             'warnings':['ALL official Phase1C test films are intentionally included in shuffled CV; this is NOT an independent future holdout.',
              'The original chronological final-test benchmark must be kept separate from this exploratory study.',
              'Published critic-review excerpts can contribute to critic score and are not prerelease inputs.',
              'The metadata incumbent configurations are reconstructed, not numerically parity-proven.',
              'Review-only has training-median fallback for no/low review films; stack/blends have metadata fallback; dummy median always available.',
              'Two-level stacking selection occurs within training folds; only outer-fold predictions are reported as out-of-fold.',
              'Bootstrap intervals condition on fixed fitted predictions and are not a prospective confidence guarantee.']}
    write_json(summary,out/'analysis_summary.json')
    d,coverage,mapping_audit,review_audit=load_full(paths['master'],paths['splits'],paths['reviews'],out,args)
    if args.quick:
        # deterministic subset that samples all original split groups and all decades;
        # never pretend it is the all-data experiment.
        rng=np.random.default_rng(args.seed)
        idx=np.sort(rng.choice(len(d),size=min(args.quick_film_limit,len(d)),replace=False))
        d=d.iloc[idx].sort_values('film_id').reset_index(drop=True)
        summary['quick_actual_rows']=len(d)
    else:
        if len(d)!=coverage['canonical_films']:
            raise AssertionError('Full analysis lost canonical film rows')
    summary['coverage']=coverage
    summary['review_key_matching']=mapping_audit
    summary['review_extraction']=review_audit
    summary['actual_cv_films']=len(d)
    write_json(summary,out/'analysis_summary.json')
    folds=outer_splits(d,args.outer_folds,args.seed)
    all_predictions=[];fold_records=[]
    details=out/'model_details';details.mkdir(exist_ok=True)
    for i,(tridx,evidx) in enumerate(folds,1):
        fold=f'RANDOM{i}'
        ppath=details/f'predictions_{fold}.csv'
        jpath=details/f'summary_{fold}.json'
        oofpath=details/f'inner_oof_{fold}.csv'
        calpath=details/f'level2_calibration_{fold}.csv'
        train=d.iloc[tridx].copy().reset_index(drop=True)
        ev=d.iloc[evidx].copy().reset_index(drop=True)
        if set(train.film_id)&set(ev.film_id):raise AssertionError('Outer train/eval overlap')
        print(f'Outer {fold}: train {len(train):,} / eval {len(ev):,}; eligible train {train.review_eligible.sum():,}',flush=True)
        if ppath.exists() and jpath.exists() and oofpath.exists() and calpath.exists():
            pred=pd.read_csv(ppath,dtype={'film_id':'string'})
            fs=json.loads(jpath.read_text(encoding='utf-8'))
            if set(pred.film_id)!=set(ev.film_id) or len(pred)!=len(ev)*len(TARGETS):
                raise ValueError('Cached fold film-ID parity failed; do not reuse corrupted cache: '+fold)
            print(f'  Reused completed, signature-locked {fold}',flush=True)
        else:
            inner,specs=base_oof(train,args,i)
            pm,pr,base_spec=fit_base_models(train,ev,args)
            raw=prediction_frames(ev,pm,pr,fold,train[TARGETS].median().to_dict())
            chunk=[];selection={}
            calibration=[]
            for target in TARGETS:
                inner_target=inner[inner.target==target].copy()
                info,cal=select_model(inner_target,args)
                outer_target=raw[raw.target==target].copy()
                chunk.append(apply_models(outer_target,info))
                cal['target']=target
                calibration.append(cal)
                selection[target]=info
            pred=pd.concat(chunk,ignore_index=True)
            fs={'fold':fold,'train_films':len(train),'eval_films':len(ev),
                'review_eligible_train':int(train.review_eligible.sum()),
                'review_eligible_eval':int(ev.review_eligible.sum()),
                'metadata_and_review_base_spec':base_spec,
                'inner_folds':specs,'target_selection':selection,
                'train_film_ids_sha256':hashlib.sha256('\n'.join(sorted(train.film_id.astype(str))).encode()).hexdigest(),
                'eval_film_ids_sha256':hashlib.sha256('\n'.join(sorted(ev.film_id.astype(str))).encode()).hexdigest()}
            # Staged files are written only after a complete fold has succeeded.
            # Signature-locked partials are overwritten on exact same-code reruns.
            inner.drop(columns=['release_date_theaters'],errors='ignore').to_csv(oofpath,index=False)
            pd.concat(calibration,ignore_index=True).to_csv(calpath,index=False)
            pred.to_csv(ppath,index=False)
            write_json(fs,jpath)
        all_predictions.append(pred);fold_records.append(fs)
    allp=pd.concat(all_predictions,ignore_index=True)
    for target in TARGETS:
        g=allp[allp.target==target]
        if len(g)!=len(d) or set(g.film_id.astype(str))!=set(d.film_id.astype(str)):
            raise AssertionError(f'Outer-fold full coverage parity FAIL: {target}')
    allp=allp.sort_values(['target','film_id']).reset_index(drop=True)
    # Save actual for all three official groups; intentional all-data exploratory CV.
    allp.to_csv(out/'all_data_oof_predictions.csv',index=False)
    metrics_df=summarize_predictions(allp)
    boot=make_bootstraps(allp,args)
    metrics_df.to_csv(out/'metrics.csv',index=False)
    boot.to_csv(out/'paired_bootstrap.csv',index=False)
    write_json({'folds':fold_records},out/'fold_summaries.json')
    charts(metrics_df,allp,out)
    summary['status']='PASS_SYNTHETIC_SMOKE_ONLY' if args.quick else 'PASS_ALL_CANONICAL_NONCHRONOLOGICAL_OOF'
    summary['finished_utc']=utc_now()
    summary['metric_rows']=json.loads(metrics_df.to_json(orient='records'))
    summary['selected_method_film_counts']={
        f'{t}/{name}':int(n) for (t,name),n in allp.groupby(['target','selected_method']).size().items()}
    summary['folds_executed']=[x['fold'] for x in fold_records]
    summary['final_test_used_in_this_exploratory_study']=bool((allp.split=='test').any())
    write_json(summary,out/'analysis_summary.json')
    lines=['DMC CHAPTER 2 — ALL-DATA NONCHRONOLOGICAL METADATA+CRITIC REVIEW FUSION v0.1',
           '='*78,'Status: '+summary['status'],
           'RETROSPECTIVE NONCHRONOLOGICAL CROSS-VALIDATION; NOT PRERELEASE PREDICTION',
           'Original Phase1C final-test films explicitly INCLUDED (now exposed in this separate study)',
           f'Canonical full films: {coverage["canonical_films"]:,}; CV-scored films: {len(d):,}',
           f'Review-eligible: {coverage["review_eligible"]:,}; below threshold: {coverage["below_min_review_support"]:,}',
           f'Outer folds: {args.outer_folds}; inner folds: {args.inner_folds}; min reviews: {args.min_reviews}',
           'All available deduplicated review excerpts per film; no length or count cap','',
           'LOWER MAE = BETTER; scores based on out-of-fold predictions, never training fit itself.']
    for pop in [ALL_FILMS,REVIEW_ELIGIBLE,NO_REVIEW]:
        lines.append('\n'+pop)
        for target in TARGETS:
            m=metrics_df[(metrics_df.population==pop)&(metrics_df.target==target)]
            if not m.empty:
                lines.append('\n'+target)
                lines.append(m[['model','n_films','mae','rmse','r2']].round(4).to_string(index=False))
    lines += ['','Training-only selected model by outer fold:']
    for fold in fold_records:
        for t in TARGETS:
            lines.append(f'  {fold["fold"]}/{t}: {fold["target_selection"][t]["selected_method"]}')
    lines+=['','ATTENTION: The previous chronological 2019–2023 final-test independence is NOT preserved in this new all-data CV.',
            'Those prior frozen results remain separate historical benchmarks; do not merge with this nonchronological CV.',
            'A successful test here does not establish prerelease forecasting; review text follows film release.']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:12]),flush=True)
    return out


def parse_args(argv=None):
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--repo',required=True)
    a.add_argument('--output');a.add_argument('--master');a.add_argument('--splits');a.add_argument('--reviews')
    a.add_argument('--review-movie-key');a.add_argument('--master-key');a.add_argument('--review-map')
    a.add_argument('--min-reviews',type=int,default=1)
    a.add_argument('--rf-trees',type=int,default=600)
    a.add_argument('--rf-seeds',type=lambda x:[int(v) for v in x.split(',')],default=SEEDS)
    a.add_argument('--hgb-iter',type=int,default=300)
    a.add_argument('--hgb-min-leaf',type=int,default=30)
    a.add_argument('--vocab',type=int,default=20000)
    a.add_argument('--min-df',type=int,default=3)
    a.add_argument('--review-alpha',type=float,default=10.0)
    a.add_argument('--stack-alpha',type=float,default=10.0)
    a.add_argument('--outer-folds',type=int,default=5)
    a.add_argument('--inner-folds',type=int,default=5)
    a.add_argument('--second-folds',type=int,default=3)
    a.add_argument('--min-gain-pct',type=float,default=.01)
    a.add_argument('--seed',type=int,default=20261119)
    a.add_argument('--jobs',type=int,default=-1)
    a.add_argument('--bootstrap',type=int,default=3000)
    a.add_argument('--min-review-train',type=int,default=30)
    a.add_argument('--min-second-train',type=int,default=10)
    a.add_argument('--quick',action='store_true')
    a.add_argument('--quick-film-limit',type=int,default=150)
    args=a.parse_args(argv)
    if args.quick:
        args.outer_folds=min(args.outer_folds,3);args.inner_folds=min(args.inner_folds,3)
        args.rf_trees=min(args.rf_trees,4);args.rf_seeds=args.rf_seeds[:1]
        args.hgb_iter=min(args.hgb_iter,15);args.hgb_min_leaf=min(args.hgb_min_leaf,5)
        args.min_review_train=6;args.min_second_train=3;args.min_df=1
        args.vocab=min(args.vocab,350);args.bootstrap=min(args.bootstrap,100)
    if any([args.outer_folds<3,args.inner_folds<3,args.second_folds<2,
            args.min_reviews<1,args.rf_trees<1,args.vocab<1,args.min_df<1,
            args.bootstrap<20,args.min_gain_pct<0,not args.rf_seeds]):
        a.error('Invalid arguments: require >=3 outer/inner folds, >=2 second folds and positive model parameters')
    return args


if __name__=='__main__':
    import traceback
    try:run(parse_args())
    except Exception as e:
        print(f'FAILED ({type(e).__name__}): {e}',file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
