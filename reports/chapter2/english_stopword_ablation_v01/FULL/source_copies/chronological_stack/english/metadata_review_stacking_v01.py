#!/usr/bin/env python3
"""DMC Chapter 2 v0.1: retrospective review-TF-IDF + metadata stacking, four outcomes.

Review text can itself contribute to Rotten Tomatoes critic ratings; THIS IS
RETROSPECTIVE SCORE RECONSTRUCTION, NOT PRERELEASE PREDICTION.

All candidate selection occurs inside older chronological training data.
Official Phase1C final-test rows are excluded before assembling text/outcomes.
Never writes raw copyrighted review text to output.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from cross_corpus_analysis import (read_table, canonical_inputs, resolve_column,
                                   resolve_master_archive_map, aggregate_review_text)
from metadata_plot_fusion_reference_v01 import (ALL_63, CATEGORICAL, HISTORICAL,
    SEEDS, make_inner_folds, prep_matrix, make_preproc, metadata_pred, sha256, write_json)

VERSION='v0.1'
MASTER='data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
SPLITS='data/processed/phase1c_temporal_split_assignments_v01.parquet'
REVIEWS='data/raw/rotten_tomatoes_movie_reviews.csv'
OUTPUT='reports/chapter2/metadata_review_tfidf_stacking_v01'
TARGETS=['critic_score','audience_score','signed_gap','absolute_gap']
MODELS=['metadata','review','equal_blend','convex','ridge_stack','selected']
EXPOSED='PHASE1C_VALIDATION_EXPOSED'


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def metrics(y,p):
    return {'mae':float(mean_absolute_error(y,p)),
            'rmse':float(mean_squared_error(y,p)**0.5),
            'r2':float(r2_score(y,p)) if len(y)>1 else None}


def check_unique(x,columns,label):
    if x[list(columns)].isna().any().any() or x.duplicated(list(columns)).any():
        raise ValueError(f'Blank/duplicate {label} keys: {columns}')


def read_development(master_path,split_path):
    master,splits=canonical_inputs(master_path,split_path)
    # Canonical master split is NOT authoritative; avoid merging split_x/split_y.
    extra=[c for c in master.columns if c in ['split','split_assignment','phase1c_split','temporal_split','data_split']]
    master=master.drop(columns=extra,errors='ignore')
    if set(splits.split.unique())!={'train','validation','test'}:
        raise ValueError('Require official train, validation and test split assignments')
    required=['release_date_theaters']+ALL_63
    miss=[c for c in required if c not in master.columns]
    if miss:raise ValueError('Missing metadata feature/date columns: '+str(miss))
    joined=master.merge(splits,on='film_id',how='inner',validate='one_to_one')
    # Remove final-test films and all their labels before further data processing.
    d=joined.loc[joined.split.isin(['train','validation'])].copy()
    d['release_date_theaters']=pd.to_datetime(d.release_date_theaters,errors='coerce')
    if d.release_date_theaters.isna().any():raise ValueError('Development theatrical dates missing')
    if not d[['critic_score','audience_score']].notna().all().all():
        raise ValueError('Missing development Critic/Audience Score')
    for c in ['critic_score','audience_score']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
        if not d[c].between(0,100).all():raise ValueError(f'{c} outside 0–100')
    d['signed_gap']=d.audience_score-d.critic_score
    d['absolute_gap']=d.signed_gap.abs()
    if d.film_id.duplicated().any():raise ValueError('Duplicate development film IDs')
    return d,splits,{'canonical_master_count':len(master),'official_train':int((splits.split=='train').sum()),
        'official_validation':int((splits.split=='validation').sum()),
        'official_final_test_EXCLUDED':int((splits.split=='test').sum())}


def build_review_corpus(master_path,split_path,review_path,out, min_reviews=5,
                        max_reviews=0,max_chars=0,review_movie_key=None,
                        master_key=None,review_map=None):
    d,splits,audit=read_development(master_path,split_path)
    # Master IDs are needed for mapping, but no test text or test outcome enters TF-IDF.
    source_master=read_table(master_path)
    header=pd.read_csv(review_path,nrows=0).columns.tolist()
    shell=pd.DataFrame(columns=header)
    mkey=resolve_column(shell,review_movie_key,
             ['id','film_id','rt_movie_id','movie_id','rotten_tomatoes_id'],'review movie key')
    tcol=resolve_column(shell,None,['reviewText','review_text','text','review'],'review text')
    idcol=resolve_column(shell,None,['reviewId','review_id'],'review ID')
    mapping,map_audit=resolve_master_archive_map(source_master,review_path,mkey,master_key,
                    Path(review_map) if review_map else None,out)
    allowed=set(d.film_id)
    documents,review_audit=aggregate_review_text(review_path,mapping,allowed,out,mkey,tcol,
                         idcol,max_reviews,max_chars)
    if not documents.empty and min_reviews>1:
        documents=documents.loc[documents.reviews_in_document>=min_reviews].copy()
    d=d.merge(documents[['film_id','document','reviews_in_document',
                         'eligible_unique_reviews_before_cap']],
              on='film_id',how='inner',validate='one_to_one')
    d=d.sort_values(['release_date_theaters','film_id']).reset_index(drop=True)
    if set(d.split.unique())-{'train','validation'}:raise ValueError('Test data joined into corpus')
    if d.empty:raise ValueError('No films have matched nonempty critic review text')
    if d[['film_id','document']].isna().any().any():raise ValueError('Matched review document missing')
    audit.update({'eligible_review_document_films':len(d),
                  'eligible_train':int((d.split=='train').sum()),
                  'eligible_validation':int((d.split=='validation').sum()),
                  'min_reviews_per_film':int(min_reviews),'max_reviews_per_film':int(max_reviews)})
    return d,splits,audit,map_audit,review_audit


def meta_predictions(train,ev,target,fold,args):
    if target in ('critic_score','audience_score'):
        return metadata_pred(train,ev,target,fold,args.rf_trees,args.rf_seeds,args.jobs,args.hgb_iter)
    if target=='signed_gap':
        fs=[f for f in ALL_63 if f not in
            ('us_theatrical_release_day_of_year_sin','us_theatrical_release_day_of_year_cos')
            and train[f].notna().any()]
        if not fs:raise ValueError('No features for gap HGBT')
        tr,te=prep_matrix(train,ev,fs)
        pipe=Pipeline([('preprocess',make_preproc(fs)),
           ('estimator',HistGradientBoostingRegressor(loss='absolute_error',
                  learning_rate=.05,max_iter=args.hgb_iter,max_leaf_nodes=63,
                  min_samples_leaf=args.hgb_min_leaf,l2_regularization=1,
                  early_stopping=False,random_state=163))])
        pipe.fit(tr,train[target].to_numpy(float))
        return pipe.predict(te),{'algorithm':'HGBT_score_gap_reconstructed','features':len(fs),
                                  'excluded':'US release day-of-year sin/cos','parity_frozen':False}
    if target=='absolute_gap':
        # Original four-target RF found direct absolute-gap regression stronger
        # than deriving it from the Critic/Audience predictions. It was not
        # re-benchmarked in the later HGBT competition; this is an exploratory
        # historical RF-like reference, NOT a frozen numerically identical model.
        fs=[f for f in ALL_63 if train[f].notna().any()]
        tr,te=prep_matrix(train,ev,fs)
        preds=[]
        for seed in args.rf_seeds:
            pipe=Pipeline([('preprocess',make_preproc(fs)),
               ('estimator',RandomForestRegressor(n_estimators=args.rf_trees,
                        max_depth=None,min_samples_leaf=5,max_features=11,
                        bootstrap=True,random_state=seed,n_jobs=args.jobs))])
            pipe.fit(tr,train[target].to_numpy(float))
            preds.append(pipe.predict(te))
        return np.mean(preds,axis=0),{'algorithm':'EXPLORATORY_RF_absolute_gap','features':len(fs),
                  'max_features':11,'trees_per_seed':args.rf_trees,'seeds':args.rf_seeds,
                  'parity_frozen':False}
    raise ValueError(target)


def review_predictions(train,ev,target,args):
    vec=TfidfVectorizer(lowercase=True,strip_accents='unicode',ngram_range=(1,2),
        min_df=args.min_df,max_df=.95,max_features=args.vocab,
        sublinear_tf=True,stop_words="english")
    x=vec.fit_transform(train.document.tolist())
    y=vec.transform(ev.document.tolist())
    model=Ridge(alpha=args.review_alpha,solver='lsqr')
    model.fit(x,train[target].to_numpy(float))
    return model.predict(y),{'algorithm':'TFIDF_word_1_2_Ridge','terms':int(x.shape[1]),
                            'train_nonzeros':int(x.nnz),'ridge_alpha':args.review_alpha,
                            'max_features':args.vocab,'min_df':args.min_df}


def validate_chronology(train,ev,fold):
    if train.empty or ev.empty:raise ValueError(f'Empty training/evaluation for {fold}')
    if set(train.film_id)&set(ev.film_id):raise ValueError('Train/eval film overlap')
    if train.release_date_theaters.max()>=ev.release_date_theaters.min():
        raise ValueError(f'CHRONOLOGY VIOLATION: {fold}')
    if not train.split.eq('train').all():raise ValueError('Outer training includes validation or test films')
    if fold==EXPOSED:
        if not ev.split.eq('validation').all():raise ValueError('Exposed evaluation split mismatch')
    elif not ev.split.eq('train').all():
        raise ValueError('Historical evaluation includes non-training film')


def prediction_frame(ev,target,meta,review,fold,subset):
    g=ev[['film_id','split','release_date_theaters','reviews_in_document',target]].copy()
    g=g.rename(columns={target:'actual'})
    g['target']=target;g['fold']=fold;g['population']=subset
    g['pred_metadata']=np.asarray(meta,float)
    g['pred_review']=np.asarray(review,float)
    return g


def oof_base_models(train,target,fold,args):
    chunks=[];spec=[]
    for name,t,e in make_inner_folds(train,args.min_inner_train,min_eval=args.min_inner_eval):
        validate_chronology(t,e,name)
        pm,_=meta_predictions(t,e,target,fold,args)
        pr,_=review_predictions(t,e,target,args)
        frame=prediction_frame(e,target,pm,pr,name,'inner_training_only')
        chunks.append(frame)
        spec.append({'inner_fold':name,'train_films':len(t),'eval_films':len(e),
                     'training_end':str(t.release_date_theaters.max().date()),
                     'eval_start':str(e.release_date_theaters.min().date()),
                     'eval_end':str(e.release_date_theaters.max().date())})
    oof=pd.concat(chunks,ignore_index=True)
    check_unique(oof,['film_id'],'inner oof')
    return oof,spec


def convex_fit(data):
    y=data.actual.to_numpy(float);m=data.pred_metadata.to_numpy(float);r=data.pred_review.to_numpy(float)
    grid=[round(i/20,2) for i in range(21)]
    scores={str(w):float(mean_absolute_error(y,(1-w)*m+w*r)) for w in grid}
    best=min(grid,key=lambda w:(scores[str(w)],w))
    return float(best),scores


def stack_fit(data,alpha=10.0):
    x=data[['pred_metadata','pred_review']].to_numpy(float)
    y=data.actual.to_numpy(float)
    model=Ridge(alpha=alpha,solver='svd')
    model.fit(x,y)
    return {'intercept':float(model.intercept_),
            'coef_metadata':float(model.coef_[0]),
            'coef_review':float(model.coef_[1]),'alpha':float(alpha)}


def stack_predict(params,data):
    return params['intercept']+params['coef_metadata']*data.pred_metadata.to_numpy(float)+\
           params['coef_review']*data.pred_review.to_numpy(float)


def chronological_meta_calibration(oof,minimum_gain=.01,alpha=10.0):
    # Train stack/convex weights on chronologically earlier inner OOF periods;
    # evaluate on later OOF periods only. This second level is not in-sample.
    folds=sorted(oof.fold.unique(),key=lambda s:int(s.split('_')[1]))
    if len(folds)<3:raise ValueError('At least three disjoint chronological inner OOF periods required')
    chunks=[];spec=[]
    for i in range(1,len(folds)):
        prior=oof[oof.fold.isin(folds[:i])].copy()
        later=oof[oof.fold==folds[i]].copy()
        if prior.release_date_theaters.max()>=later.release_date_theaters.min():
            raise ValueError('Second-level calibration chronology violated')
        w,_=convex_fit(prior)
        par=stack_fit(prior,alpha)
        d=later[['film_id','actual','pred_metadata','pred_review','fold']].copy()
        d['pred_equal_blend']=(d.pred_metadata+d.pred_review)/2
        d['pred_convex']=(1-w)*d.pred_metadata+w*d.pred_review
        d['pred_ridge_stack']=stack_predict(par,d)
        chunks.append(d)
        spec.append({'calibration_fold':folds[i],
                     'trained_on_inner_folds':folds[:i],
                     'previous_max_date':str(prior.release_date_theaters.max().date()),
                     'calibration_start_date':str(later.release_date_theaters.min().date()),
                     'train_n':len(prior),'eval_n':len(later),'convex_review_weight':w,
                     'ridge_coefficients':par})
    calibration=pd.concat(chunks,ignore_index=True)
    cmp={'metadata':'pred_metadata','review':'pred_review',
         'equal_blend':'pred_equal_blend','convex':'pred_convex','ridge_stack':'pred_ridge_stack'}
    scores={k:float(mean_absolute_error(calibration.actual,calibration[c])) for k,c in cmp.items()}
    single=min(('metadata','review'),key=lambda x:(scores[x],x))
    fus=min(('convex','ridge_stack','equal_blend'),key=lambda x:(scores[x],x))
    improvement=scores[single]-scores[fus]
    chosen=fus if improvement>=minimum_gain*scores[single] else single
    return calibration,{'calibration_n':len(calibration),'calibration_scores':scores,
                        'best_single':single,'best_fusion':fus,
                        'best_fusion_gain_vs_best_single_points':improvement,
                        'guardrail_min_gain_pct':minimum_gain,
                        'selected_model':chosen,'calibration_windows':spec}


def outer_fold(data,fold,target,args,folder):
    # Source reviewed films from the official development population only.
    if fold==EXPOSED:
        train=data.loc[data.split=='train'].copy()
        ev=data.loc[data.split=='validation'].copy()
        population='exposed_phase1c_validation'
    else:
        name,train_end,eval_start,eval_end=next(x for x in HISTORICAL if x[0]==fold)
        dates=data.release_date_theaters
        train=data.loc[(data.split=='train') & (dates<=pd.Timestamp(train_end))].copy()
        ev=data.loc[(data.split=='train') & (dates.between(pd.Timestamp(eval_start),pd.Timestamp(eval_end)))].copy()
        population='historical_training_outer_folds'
    if args.quick:
        # Preserve chronological order when reducing N; every inner fold must remain viable.
        train=train.groupby(train.release_date_theaters.dt.year,group_keys=False).head(args.quick_per_year)
        ev=ev.groupby(ev.release_date_theaters.dt.year,group_keys=False).head(args.quick_per_year)
    validate_chronology(train,ev,fold)
    print(f'  {fold}/{target}: {len(train):,} train, {len(ev):,} eval',flush=True)
    oof,inner_windows=oof_base_models(train,target,fold,args)
    calibration,selection=chronological_meta_calibration(oof,args.min_gain_pct,args.stack_alpha)
    final_weight,grid=convex_fit(oof)
    final_stack=stack_fit(oof,args.stack_alpha)
    pm,md=meta_predictions(train,ev,target,fold,args)
    pr,rd=review_predictions(train,ev,target,args)
    preds=prediction_frame(ev,target,pm,pr,fold,population)
    preds['pred_equal_blend']=(preds.pred_metadata+preds.pred_review)/2
    preds['pred_convex']=(1-final_weight)*preds.pred_metadata+final_weight*preds.pred_review
    preds['pred_ridge_stack']=stack_predict(final_stack,preds)
    selected=selection['selected_model']
    preds['pred_selected']=preds[f'pred_{selected}']
    preds['selected_method']=selected
    preds['selected_review_weight']=final_weight if selected=='convex' else np.nan
    for name in MODELS:
        preds[f'abs_err_{name}']=np.abs(preds.actual-preds[f'pred_{name}'])
    summary={'fold':fold,'target':target,'population':population,
             'train_films':len(train),'eval_films':len(ev),
             'training_end':str(train.release_date_theaters.max().date()),
             'eval_start':str(ev.release_date_theaters.min().date()),
             'eval_end':str(ev.release_date_theaters.max().date()),
             'metadata_spec':md,'review_spec':rd,'inner_windows':inner_windows,
             'chronological_meta_selection':selection,
             'final_convex_review_weight':final_weight,'final_convex_grid':grid,
             'final_ridge_stack':final_stack,
             'metrics':{m:metrics(preds.actual,preds[f'pred_{m}']) for m in MODELS}}
    folder.mkdir(parents=True,exist_ok=True)
    preds.to_csv(folder/f'predictions_{fold}_{target}.csv',index=False)
    oof.to_csv(folder/f'inner_oof_{fold}_{target}.csv',index=False)
    calibration.to_csv(folder/f'second_level_calibration_{fold}_{target}.csv',index=False)
    write_json(summary,folder/f'summary_{fold}_{target}.json')
    return preds,summary


def bootstrap(difference,reps,seed):
    v=np.asarray(difference,float)
    rng=np.random.default_rng(seed)
    boot=np.empty(reps,float)
    for k in range(reps):boot[k]=v[rng.integers(0,len(v),size=len(v))].mean()
    lo,mid,hi=np.quantile(boot,[.025,.5,.975])
    return {'n':len(v),'mae_advantage_points':float(v.mean()),
            'percentile_2p5':float(lo),'median':float(mid),'percentile_97p5':float(hi),
            'repetitions':reps,'interpretation':'Conditional film-level bootstrap on fixed model predictions; overlapping outer training histories not independent'}


def make_charts(pred,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    historical=pred[pred.population=='historical_training_outer_folds'].copy()
    rows=[]
    for t in TARGETS:
        d=historical[historical.target==t]
        if not len(d):continue
        for model in ['metadata','review','selected','ridge_stack']:
            rows.append((t,model,float(d[f'abs_err_{model}'].mean())))
    df=pd.DataFrame(rows,columns=['target','model','mae'])
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,t in zip(axes.ravel(),TARGETS):
        v=df[df.target==t]
        if v.empty:continue
        bars=ax.bar(v.model,v.mae)
        ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=8)
        ax.set(title=t.replace('_',' ').title(),ylabel='MAE (RT points; lower better)')
        ax.tick_params(axis='x',rotation=16);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Metadata vs review-text TF-IDF vs stacking — historical folds')
    fig.tight_layout();fig.savefig(out/'01_historical_MAE_by_target.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,t in zip(axes.ravel(),TARGETS):
        data=historical[historical.target==t]
        if data.empty:continue
        x=[];md=[];rev=[];sel=[]
        for fold,sub in data.groupby('fold',sort=True):
            x.append(fold);md.append(sub.abs_err_metadata.mean());rev.append(sub.abs_err_review.mean());sel.append(sub.abs_err_selected.mean())
        ax.plot(x,md,'o-',label='Metadata');ax.plot(x,rev,'s-',label='Review');ax.plot(x,sel,'^-',label='Selected')
        ax.set(title=t.replace('_',' ').title(),ylabel='MAE');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Does stacking help consistently across historical periods?')
    fig.tight_layout();fig.savefig(out/'02_outer_fold_MAE.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,t in zip(axes,TARGETS[:2]):
        d=pred[(pred.target==t)&(pred.population=='exposed_phase1c_validation')]
        if d.empty:continue
        ax.scatter(d.actual,d.pred_metadata,s=9,alpha=.15,label='Metadata',rasterized=True)
        ax.scatter(d.actual,d.pred_review,s=9,alpha=.15,label='Review',rasterized=True)
        ax.scatter(d.actual,d.pred_selected,s=9,alpha=.15,label='Selected',rasterized=True)
        ax.plot([0,100],[0,100],'k--',linewidth=1)
        ax.set(title=t.replace('_',' ').title(),xlabel='Observed score',ylabel='Predicted score')
        ax.grid(alpha=.18);ax.legend(fontsize=7)
    fig.suptitle('Exposed validation: paired film predictions')
    fig.tight_layout();fig.savefig(out/'03_exposed_score_scatter.png',dpi=170);plt.close(fig)
    # Prediction export contains no reviews or descriptions.


def run(args):
    repo=Path(args.repo).expanduser().resolve()
    output=Path(args.output).expanduser().resolve() if args.output else repo/(OUTPUT+('_QUICK' if args.quick else ''))
    output.mkdir(parents=True,exist_ok=True)
    path={'master':Path(args.master) if args.master else repo/MASTER,
          'splits':Path(args.splits) if args.splits else repo/SPLITS,
          'reviews':Path(args.reviews) if args.reviews else repo/REVIEWS}
    for name,p in path.items():
        if not p.is_file():raise FileNotFoundError(f'Missing {name}: {p}')
    run_config={'input_hashes':{k:sha256(v) for k,v in path.items()},
       'min_reviews':args.min_reviews,'max_reviews':args.max_reviews,'max_chars':args.max_chars,
       'review_movie_key':args.review_movie_key,'master_key':args.master_key,'review_map':args.review_map,
       'quick':args.quick,'quick_per_year':args.quick_per_year,
       'vocab':args.vocab,'min_df':args.min_df,'alpha':args.review_alpha,
       'rf_trees':args.rf_trees,'rf_seeds':args.rf_seeds,'hgb_iter':args.hgb_iter,
       'hgb_min_leaf':args.hgb_min_leaf,'jobs':args.jobs,'min_gain_pct':args.min_gain_pct,
       'stack_alpha':args.stack_alpha,'skip_validation':args.skip_validation,
       'min_inner_train':args.min_inner_train,'min_inner_eval':args.min_inner_eval,
       'bootstrap':args.bootstrap,'seed':args.seed}
    if args.review_map:run_config['review_map_sha256']=sha256(Path(args.review_map))
    sign=output/'run_signature.json'
    if sign.exists():
        previous=json.loads(sign.read_text(encoding='utf-8'))
        if previous!=run_config:raise ValueError('Run signature differs from cached outputs. Use a fresh --output or restore original settings.')
    else:
        # Avoid silently overlaying an unrelated result directory.
        if (output/'analysis_summary.json').exists():
            raise ValueError('Output exists without matching signature. Use a new --output folder.')
        write_json(run_config,sign)
    summary={'version':VERSION,'status':'RUNNING','created_utc':timestamp(),
      'study_type':'RETROSPECTIVE_FOUR_TARGET_METADATA_CRITIC_REVIEW_TEXT_STACKING',
      'strictly_prerelease_verified':False,'quick_smoke_test':args.quick,
      'final_test_scored':False,'targets':TARGETS,
      'input_paths':{k:str(v) for k,v in path.items()},
      'input_sha256':run_config['input_hashes'],
      'warnings':['Reviews are observed after release and may contribute to RT Critic Score; not independent forecasts.',
         'Metadata baselines reconstructed from documented incumbent settings; exact numerical parity not established.',
         'The Absolute Gap Random Forest is exploratory, not a verified frozen historical incumbent.',
         'Chronological backtests and 2015–2018 exposed validation are exploratory; 2019–2023 final test unscored.',
         'Review-TF-IDF and metadata use matched film IDs within every training/evaluation fold.',
         'Bootstrap intervals are conditional on fitted predictions and overlapping outer training histories.']}
    write_json(summary,output/'analysis_summary.json')
    d,splits,coverage,mapping_audit,review_audit=build_review_corpus(
        path['master'],path['splits'],path['reviews'],output,args.min_reviews,
        args.max_reviews,args.max_chars,args.review_movie_key,args.master_key,args.review_map)
    summary['coverage']=coverage;summary['review_key_matching']=mapping_audit
    summary['review_extraction']=review_audit
    folders=output/'model_details';folders.mkdir(exist_ok=True)
    folds=([HISTORICAL[1][0]] if args.quick else [v[0] for v in HISTORICAL])
    if not args.skip_validation:folds.append(EXPOSED)
    predictions=[];details=[]
    for fold in folds:
        for target in TARGETS:
            cp=folders/f'predictions_{fold}_{target}.csv'
            cs=folders/f'summary_{fold}_{target}.json'
            ci=folders/f'inner_oof_{fold}_{target}.csv'
            ca=folders/f'second_level_calibration_{fold}_{target}.csv'
            if all(x.exists() for x in [cp,cs,ci,ca]):
                print(f'  Resuming verified-config cached run: {fold}/{target}',flush=True)
                pred=pd.read_csv(cp,parse_dates=['release_date_theaters'])
                info=json.loads(cs.read_text(encoding='utf-8'))
            else:
                pred,info=outer_fold(d,fold,target,args,folders)
            predictions.append(pred);details.append(info)
    pred=pd.concat(predictions,ignore_index=True)
    check_unique(pred,['fold','target','film_id'],'saved predictions')
    if pred.split.eq('test').any():raise ValueError('Final test prediction entered combined output')
    pred.to_csv(output/'paired_predictions.csv',index=False)
    metrics_rows=[];boot_rows=[];seed=args.seed
    for (pop,target),sub in pred.groupby(['population','target'],sort=True):
        for model in MODELS:
            m=metrics(sub.actual,sub[f'pred_{model}'])
            metrics_rows.append({'population':pop,'target':target,'model':model,'n':len(sub),**m})
        for comparison in ['metadata','review','ridge_stack']:
            diff=sub[f'abs_err_{comparison}']-sub.abs_err_selected
            boot_rows.append({'population':pop,'target':target,
                              'reference':comparison,'candidate':'selected',
                              **bootstrap(diff,args.bootstrap,seed)})
            seed+=1
    dfmetrics=pd.DataFrame(metrics_rows)
    dfboots=pd.DataFrame(boot_rows)
    dfmetrics.to_csv(output/'metrics.csv',index=False)
    dfboots.to_csv(output/'paired_bootstrap.csv',index=False)
    write_json({'folds':details},output/'fold_summaries.json')
    make_charts(pred,output)
    summary['status']='PASS_QUICK_SMOKE_ONLY' if args.quick else 'PASS_EXPLORATORY_FOUR_TARGETS'
    summary['finished_utc']=timestamp()
    summary['executed_folds']=folds
    summary['matched_train_films']=int((d.split=='train').sum())
    summary['matched_validation_films']=int((d.split=='validation').sum())
    summary['metric_rows']=dfmetrics.to_dict(orient='records')
    summary['selected_methods']={f'{k[0]}/{k[1]}':int(v) for k,v in
         pred.groupby(['target','selected_method']).size().items()}
    summary['final_test_scored']=False
    write_json(summary,output/'analysis_summary.json')
    lines=['DMC CHAPTER 2 — METADATA + CRITIC-REVIEW TF-IDF STACKING v0.1',
           '='*75, f'Status: {summary["status"]}',
           'RETROSPECTIVE RECONSTRUCTION ONLY — NOT PRERELEASE PREDICTION',
           f'Matched train films: {summary["matched_train_films"]}; exposed validation: {summary["matched_validation_films"]}',
           'Final test scored: 0','',
           'Performance: paired models on identical evaluation film IDs (lower MAE better).']
    for (pop,target),g in dfmetrics.groupby(['population','target'],sort=True):
        lines.extend(['',f'{pop} | {target}',g[['model','n','mae','rmse','r2']].round(4).to_string(index=False)])
    lines += ['', 'Selected method by outer fold / target:']
    for item in details:
        lines.append(f'  {item["fold"]} | {item["target"]}: '
                     f'{item["chronological_meta_selection"]["selected_model"]}')
    lines+=['','Interpretation: A selected model is not necessarily a fusion. Earlier-period training decides.',
            'The 2015–18 validation sample was already examined repeatedly. Avoid independent-generalization claims.',
            'Source code and separate verifier shipped in the ZIP; archive input hashes recorded.']
    (output/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:9]),flush=True)
    return output


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True)
    p.add_argument('--output')
    p.add_argument('--master');p.add_argument('--splits');p.add_argument('--reviews')
    p.add_argument('--review-movie-key');p.add_argument('--master-key');p.add_argument('--review-map')
    p.add_argument('--min-reviews',type=int,default=5)
    p.add_argument('--max-reviews',type=int,default=0)
    p.add_argument('--max-chars',type=int,default=0)
    p.add_argument('--vocab',type=int,default=20000)
    p.add_argument('--min-df',type=int,default=3)
    p.add_argument('--review-alpha',type=float,default=10.0)
    p.add_argument('--rf-trees',type=int,default=600)
    p.add_argument('--rf-seeds',type=lambda s:[int(v) for v in s.split(',')],default=SEEDS)
    p.add_argument('--hgb-iter',type=int,default=300)
    p.add_argument('--hgb-min-leaf',type=int,default=30)
    p.add_argument('--jobs',type=int,default=-1)
    p.add_argument('--stack-alpha',type=float,default=10.0)
    p.add_argument('--min-gain-pct',type=float,default=.01)
    p.add_argument('--min-inner-train',type=int,default=60)
    p.add_argument('--min-inner-eval',type=int,default=15)
    p.add_argument('--bootstrap',type=int,default=3000)
    p.add_argument('--seed',type=int,default=20261118)
    p.add_argument('--skip-validation',action='store_true')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--quick-per-year',type=int,default=8)
    a=p.parse_args(argv)
    if a.quick:
        a.rf_trees=min(a.rf_trees,8);a.rf_seeds=a.rf_seeds[:1]
        a.hgb_iter=min(a.hgb_iter,20)
        a.hgb_min_leaf=min(a.hgb_min_leaf,5)
        a.vocab=min(a.vocab,500);a.min_df=1
        a.min_inner_train=15;a.min_inner_eval=5;a.bootstrap=min(a.bootstrap,200)
    if a.rf_trees<1 or a.min_df<1 or a.vocab<1 or not a.rf_seeds or a.bootstrap<10:
        p.error('Invalid model parameters; check tree count, min_df, vocabulary, seeds, bootstrap')
    return a


if __name__=='__main__':
    import sys,traceback
    try:run(parse_args())
    except Exception as err:
        print(f'FAILED ({type(err).__name__}): {err}',file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
