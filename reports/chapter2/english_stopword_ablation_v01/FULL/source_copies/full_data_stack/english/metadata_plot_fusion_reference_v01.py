#!/usr/bin/env python3
"""DMC Priority 1: two-target structured-metadata + plot TF-IDF fusion.

Strictly historical train -> later evaluation. Source plot descriptions are
retrospective/unknown prerelease provenance; not an authenticated prerelease test.
The published metadata incumbent methods are reconstructed from documented
feature lists and hyperparameters; numerical parity with the original DMC
implementation is NOT presumed. This code is reproducible and self-contained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MASTER='data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
SPLITS='data/processed/phase1c_temporal_split_assignments_v01.parquet'
PLOTS='data/processed/chapter2_2_plot_corpus_v02.parquet'
OUT='reports/chapter2/priority1_metadata_plot_fusion_v01'
NUMERIC_FEATURES=[
    'release_year','runtime_minutes','genre_count','language_english','language_missing',
    'director_count','writer_count','principal_cast_count','release_month_sin','release_month_cos',
    'genre_action','genre_adventure','genre_animation','genre_anime','genre_biography',
    'genre_comedy','genre_crime','genre_documentary','genre_drama','genre_fantasy',
    'genre_history','genre_holiday','genre_horror','genre_kids_family','genre_lgbtq',
    'genre_music','genre_musical','genre_mystery_thriller','genre_romance','genre_sci_fi',
    'genre_sports','genre_sports_fitness','genre_war','genre_western',
    'rating_contents_count','rating_content_violence','rating_content_language',
    'rating_content_sexual','rating_content_nudity','rating_content_substance',
    'rating_content_frightening','rating_content_thematic','rating_content_peril',
    'director_prior_corpus_films_mean','director_prior_corpus_films_max',
    'director_share_with_prior_corpus_film','director_age_mean_years',
    'director_age_known_share','writer_prior_corpus_films_mean',
    'writer_prior_corpus_films_max','writer_share_with_prior_corpus_film',
    'writer_age_mean_years','writer_age_known_share',
    'principal_cast_prior_corpus_films_mean','principal_cast_prior_corpus_films_max',
    'principal_cast_share_with_prior_corpus_film','principal_cast_age_mean_years',
    'principal_cast_age_known_share','us_theatrical_release_day_of_year_sin',
    'us_theatrical_release_day_of_year_cos',
]
CATEGORICAL=['mpa_rating_group','tmdb_release_pattern','language_base']
ALL_63=NUMERIC_FEATURES+CATEGORICAL
assert len(ALL_63)==63 and len(set(ALL_63))==63
TARGETS=['critic_score','audience_score']
SEEDS=[163,271,397,503,617,733,859,977,1091,1213]
# These backtests are confined to official training films. BT5 is restricted
# to training-designated rows rather than inadvertently using validation rows.
HISTORICAL=[('BT2','1999-12-31','2000-01-01','2004-12-31'),
            ('BT3','2004-12-31','2005-01-01','2008-12-31'),
            ('BT4','2008-12-31','2009-01-01','2011-12-31'),
            ('BT5','2011-12-31','2012-01-01','2015-06-11')]
HGB_BY_FOLD={'BT2':(63,30),'BT3':(31,30),'BT4':(31,30),'BT5':(31,30),
             'PHASE1C_VALIDATION_EXPOSED':(31,30)}


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def write_json(data, path):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,
                               default=lambda obj: obj.item() if isinstance(obj,np.generic) else str(obj))+'\n',encoding='utf-8')


def read_table(path,columns=None):
    path=Path(path)
    if not path.exists(): raise FileNotFoundError(path)
    if path.suffix.lower()=='.parquet':return pd.read_parquet(path,columns=columns)
    if path.name.lower().endswith(('.csv','.csv.gz')):return pd.read_csv(path,usecols=columns,low_memory=False)
    raise ValueError(f'Unsupported table extension: {path}')


def clean_ids(df, label):
    if 'film_id' not in df.columns:raise ValueError(f'{label} lacks film_id')
    d=df.copy()
    if d.film_id.isna().any():raise ValueError(f'{label} contains null film IDs')
    d['film_id']=d.film_id.astype(str).str.strip()
    if (d.film_id=='').any() or d.film_id.duplicated().any():
        raise ValueError(f'{label} contains blank/duplicated film IDs')
    return d


def normalize_splits(df):
    d=clean_ids(df,'official splits')
    aliases=['split','split_assignment','temporal_split','phase1c_split','data_split','partition','subset']
    present=[a for a in aliases if a in d.columns]
    if not present:raise ValueError('Official split file has no recognized split assignment column')
    d=d[['film_id',present[0]]].rename(columns={present[0]:'split'})
    d['split']=d['split'].astype(str).str.strip().str.lower()
    if not set(d.split.unique()).issubset({'train','validation','test'}):
        raise ValueError(f'Unrecognized split labels: {sorted(d.split.unique())}')
    return d


def load_join(master_path, split_path, plot_path, text_column='description_text'):
    master=clean_ids(read_table(master_path),'canonical master')
    splits=normalize_splits(read_table(split_path))
    if set(master.film_id)!=set(splits.film_id):raise ValueError('Master and official splits must have identical film IDs')
    # Historical fixes: authoritative Phase1C split overrides any master split.
    master=master.drop(columns=[c for c in master.columns if c in ('split','split_assignment','temporal_split')],errors='ignore')
    d=master.merge(splits,on='film_id',how='inner',validate='one_to_one')
    required=['release_date_theaters']+TARGETS+ALL_63
    missing=[c for c in required if c not in d.columns]
    if missing:raise ValueError('Missing canonical features: '+', '.join(missing))
    if d[TARGETS].isna().any().any():raise ValueError('Canonical score targets have missing values')
    d['release_date_theaters']=pd.to_datetime(d['release_date_theaters'],errors='coerce')
    if d.release_date_theaters.isna().any():raise ValueError('Missing/unparseable theatrical release dates')
    if (d[TARGETS].apply(pd.to_numeric,errors='coerce').lt(0) |
        d[TARGETS].apply(pd.to_numeric,errors='coerce').gt(100)).any().any():
        raise ValueError('Scores outside [0,100]')
    plots=clean_ids(read_table(plot_path),'Chapter2.2 plot corpus')
    if text_column not in plots:raise ValueError(f'Missing text column: {text_column}')
    # Exclude final test IDs BEFORE working with plot text. Never export source text.
    development=d.loc[d.split.isin(('train','validation'))].copy()
    p=plots.loc[plots.film_id.isin(set(development.film_id))].copy()
    p['plot_document']=p[text_column].fillna('').astype(str).str.strip()
    p=p.loc[(p.plot_document.str.len()>0) & (~p.plot_document.str.lower().isin(('nan','none','null')))]
    extra=['description_source'] if 'description_source' in p else []
    p=p[['film_id','plot_document']+extra]
    match=development.merge(p,on='film_id',how='inner',validate='one_to_one')
    if match.empty:raise ValueError('No matched film plots with nonempty text')
    if match.split.eq('test').any():raise ValueError('Final test leaked into matched data')
    return d,match


def metrics(y,pred):
    return {'mae':float(mean_absolute_error(y,pred)),
            'rmse':float(mean_squared_error(y,pred)**.5),
            'r2':float(r2_score(y,pred))}


def eligible_features(train,target):
    fs=ALL_63 if target=='critic_score' else [f for f in ALL_63 if f!='release_year']
    fs=[f for f in fs if train[f].notna().any()]
    if not fs:raise ValueError('No metadata features available in this training fold')
    return fs


def prep_matrix(train,eval,features):
    a=train[features].copy();b=eval[features].copy()
    for col in features:
        if col in CATEGORICAL:
            a[col]=a[col].astype('object').where(a[col].notna(),None)
            b[col]=b[col].astype('object').where(b[col].notna(),None)
            # Convert present categories to strings, avoid conflicting numeric types.
            a[col]=a[col].apply(lambda v:str(v) if v is not None else None)
            b[col]=b[col].apply(lambda v:str(v) if v is not None else None)
        else:
            a[col]=pd.to_numeric(a[col],errors='coerce')
            b[col]=pd.to_numeric(b[col],errors='coerce')
    return a,b


def make_preproc(features):
    nums=[c for c in features if c not in CATEGORICAL]
    cats=[c for c in features if c in CATEGORICAL]
    ts=[]
    if nums:ts.append(('numeric',SimpleImputer(strategy='median'),nums))
    if cats:
        ts.append(('categorical',Pipeline([
            ('fill',SimpleImputer(strategy='constant',fill_value='__MISSING__')),
            ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats))
    return ColumnTransformer(ts,remainder='drop',sparse_threshold=0)


def metadata_pred(train,eval,target,fold,trees,seeds,n_jobs,hgb_iter=300):
    fs=eligible_features(train,target)
    xtr,xev=prep_matrix(train,eval,fs)
    ytr=train[target].to_numpy(float)
    if target=='critic_score':
        leaves,min_leaf=HGB_BY_FOLD.get(fold,(31,30))
        model=Pipeline([('preprocess',make_preproc(fs)),
                        ('estimator',HistGradientBoostingRegressor(
                            loss='absolute_error',learning_rate=.05,max_iter=hgb_iter,
                            max_leaf_nodes=leaves,min_samples_leaf=min_leaf,
                            l2_regularization=1.0,early_stopping=False,random_state=163))])
        model.fit(xtr,ytr)
        return model.predict(xev),{'algorithm':'HGBT','feature_count':len(fs),
             'hgb_max_leaf_nodes':leaves,'hgb_min_samples_leaf':min_leaf,
             'implementation':'reconstructed documented settings; numeric parity with incumbent not guaranteed'}
    preds=[]
    for seed in seeds:
        model=Pipeline([('preprocess',make_preproc(fs)),
                        ('estimator',RandomForestRegressor(
                            n_estimators=trees,max_depth=12,min_samples_leaf=5,max_features=0.5,
                            random_state=seed,n_jobs=n_jobs,bootstrap=True))])
        model.fit(xtr,ytr)
        preds.append(model.predict(xev))
    return np.mean(preds,axis=0),{'algorithm':'RF-62','feature_count':len(fs),
                   'trees_per_seed':trees,'seeds':seeds,
                   'implementation':'reconstructed documented settings; numeric parity with incumbent not guaranteed'}


def plot_pred(train,eval,target,max_features,min_df):
    vec=TfidfVectorizer(lowercase=True,strip_accents='unicode',
                        analyzer='char_wb',ngram_range=(3,5),min_df=min_df,
                        max_df=.95,max_features=max_features,sublinear_tf=True)
    tr=vec.fit_transform(train.plot_document.tolist())
    ev=vec.transform(eval.plot_document.tolist())
    model=Ridge(alpha=10.0,solver='lsqr')
    model.fit(tr,train[target].to_numpy(float))
    pred=model.predict(ev)
    return pred,{'algorithm':'char_wb_3to5_TFIDF_Ridge','vocabulary_size':int(tr.shape[1]),
                 'ridge_alpha':10.0,'train_nonzeros':int(tr.nnz),
                 'max_features':max_features,'min_df':min_df}


def make_inner_folds(train, outer_min_train, inner_folds=3, min_eval=15):
    """Three expanding years-only folds contained in outer training period."""
    end_year=int(train.release_date_theaters.dt.year.max())
    folds=[]
    # Latest 15 years split into 3 five-year holdouts. Each has only past-year training.
    for i in range(inner_folds):
        low=end_year-(inner_folds-i)*5+1
        high=low+4
        t=train.loc[train.release_date_theaters.dt.year<low].copy()
        e=train.loc[train.release_date_theaters.dt.year.between(low,high)].copy()
        if len(t)>=outer_min_train and len(e)>=min_eval:
            folds.append((f'inner_{i+1}_{low}_{high}',t,e))
    if len(folds)<2:raise ValueError(f'Not enough historical data for >=2 inner folds: {[(x,len(t),len(e)) for x,t,e in folds]}')
    return folds


def select_weight(inner_df,min_gain_pct=.01):
    y=inner_df.actual.to_numpy(float)
    m=inner_df.pred_metadata.to_numpy(float)
    p=inner_df.pred_plot.to_numpy(float)
    grid=np.round(np.arange(0,1.0001,.05),3)
    scores={float(w):float(mean_absolute_error(y,(1-w)*m+w*p)) for w in grid}
    best=min(grid,key=lambda w:(scores[float(w)],float(w)))
    baseline=scores[0.0]
    gain=baseline-scores[float(best)]
    # Zero weight if improvement <1% of metadata-only baseline. The threshold is predeclared.
    chosen=float(best) if gain>=(min_gain_pct*baseline) else 0.0
    return {'best_unrestricted_weight':float(best),'chosen_weight':chosen,
            'metadata_inner_mae':baseline,'best_inner_mae':scores[float(best)],
            'guardrail_min_gain_pct':min_gain_pct,'improvement_points':gain,
            'n_inner_film_predictions':len(inner_df),
            'grid_scores':{str(k):v for k,v in scores.items()}}


def unique_eval_ids(df):
    if df.film_id.duplicated().any():raise ValueError('Evaluation film IDs must be unique')
    return set(df.film_id)


def model_outer(train,ev,target,fold, args,cache_dir):
    if not (train.release_date_theaters.max()<ev.release_date_theaters.min()):
        raise ValueError(f'Chronology violation in {fold}: train must precede evaluation')
    if not set(train.split.unique()).issubset({'train'}):raise ValueError('Training rows must have official split=train')
    if ev.split.eq('test').any():raise ValueError('Final test evaluation prohibited')
    if fold!='PHASE1C_VALIDATION_EXPOSED' and not ev.split.eq('train').all():
        raise ValueError('Historical backtest must only use official training films')
    print(f'  {fold} | {target}: training {len(train):,}, evaluation {len(ev):,}',flush=True)
    inner_parts=[]
    inner_specs=[]
    inner_windows=make_inner_folds(train,args.min_inner_train, min_eval=args.min_inner_eval)
    for label,t,e in inner_windows:
        m,md=metadata_pred(t,e,target,fold,args.rf_trees,args.rf_seeds,args.jobs,args.hgb_max_iter)
        p,pdct=plot_pred(t,e,target,args.max_features,args.min_df)
        inner_parts.append(pd.DataFrame({'film_id':e.film_id.values,'actual':e[target].values,
                                         'pred_metadata':m,'pred_plot':p,'inner_fold':label}))
        inner_specs.append({'inner_fold':label,'train_rows':len(t),'evaluation_rows':len(e),
                            'train_end':str(t.release_date_theaters.max().date()),
                            'eval_start':str(e.release_date_theaters.min().date()),
                            'eval_end':str(e.release_date_theaters.max().date())})
    inner=pd.concat(inner_parts,ignore_index=True)
    if inner.film_id.duplicated().any():raise ValueError('Inner folds overlap on film ID')
    choice=select_weight(inner,args.min_gain_pct)
    m,md=metadata_pred(train,ev,target,fold,args.rf_trees,args.rf_seeds,args.jobs,args.hgb_max_iter)
    p,pdct=plot_pred(train,ev,target,args.max_features,args.min_df)
    w=choice['chosen_weight'];f=(1-w)*m+w*p
    pred=ev[['film_id','split','release_date_theaters',target]].copy()
    pred=pred.rename(columns={target:'actual'})
    pred['target']=target;pred['fold']=fold
    pred['pred_metadata']=m;pred['pred_plot']=p;pred['pred_fusion']=f
    pred['pred_equal_blend']=(m+p)/2
    pred['chosen_plot_weight']=w
    pred['train_n']=len(train);pred['eval_n']=len(ev)
    for name in ['metadata','plot','fusion','equal_blend']:
        pred[f'abs_err_{name}']=(pred.actual-pred[f'pred_{name}']).abs()
    summary={'fold':fold,'target':target,'train_films':len(train),'eval_films':len(ev),
             'training_end':str(train.release_date_theaters.max().date()),
             'evaluation_start':str(ev.release_date_theaters.min().date()),
             'evaluation_end':str(ev.release_date_theaters.max().date()),
             'inner_selection':choice,'inner_windows':inner_specs,
             'metadata_spec':md,'plot_spec':pdct,
             'metrics':{model:metrics(pred.actual,pred[f'pred_{model}']) for model in ['metadata','plot','fusion','equal_blend']},
             'fusion_minus_metadata_mae':float(pred.abs_err_fusion.mean()-pred.abs_err_metadata.mean())}
    cache_dir.mkdir(parents=True,exist_ok=True)
    pred.to_csv(cache_dir/f'predictions_{fold}_{target}.csv',index=False)
    inner.to_csv(cache_dir/f'inner_oof_{fold}_{target}.csv',index=False)
    write_json(summary,cache_dir/f'summary_{fold}_{target}.json')
    return pred,summary


def bootstrap(diff,reps,seed):
    rng=np.random.default_rng(seed)
    diff=np.asarray(diff,dtype=float)
    out=[]
    for _ in range(reps):out.append(float(np.mean(diff[rng.integers(0,len(diff),size=len(diff))])))
    q=np.quantile(out,[.025,.5,.975])
    return {'n_films':len(diff),'point_advantage_metadata_mae_minus_fusion_mae':float(np.mean(diff)),
            'percentile_2p5':float(q[0]),'median':float(q[1]),'percentile_97p5':float(q[2]),
            'repetitions':reps,'note':'Conditional bootstrap on fixed outer-fold predictions; earlier selection and shared training histories not included'}


def save_figures(pred,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for target in TARGETS:
        d=pred.loc[pred.target==target]
        for model in ['metadata','plot','fusion','equal_blend']:
            rows.append({'target':target,'model':model,'mae':float(d[f'abs_err_{model}'].mean())})
    chart=pd.DataFrame(rows)
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=False)
    for ax,target in zip(axs,TARGETS):
        subset=chart[chart.target==target]
        bars=ax.bar(subset.model,subset.mae)
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set(ylabel='MAE (RT score points)',title=target.replace('_',' ').title())
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.tick_params(axis='x',rotation=20)
    fig.suptitle('Matched film metadata + plot-text comparison: historical folds')
    fig.tight_layout();fig.savefig(output/'01_historical_model_MAE.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,target in zip(axs,TARGETS):
        d=pred.loc[pred.target==target]
        for model in ['metadata','plot','fusion']:
            ax.scatter(d.actual,d[f'pred_{model}'],s=9,alpha=.14,label=model,rasterized=True)
        ax.plot([0,100],[0,100],'k--',linewidth=1)
        ax.set(xlim=(0,100),ylim=(-10,110),title=target.replace('_',' ').title(),
               xlabel='Observed score',ylabel='Predicted score')
        ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.suptitle('Chronological evaluation: predictions versus observed RT scores')
    fig.tight_layout();fig.savefig(output/'02_historical_actual_vs_predicted.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,target in zip(axs,TARGETS):
        d=pred.loc[pred.target==target]
        for fold,sub in d.groupby('fold',sort=False):
            ms=[sub.abs_err_metadata.mean(),sub.abs_err_plot.mean(),sub.abs_err_fusion.mean()]
            ax.plot(['metadata','plot','fusion'],ms,marker='o',label=fold)
        ax.set(title=target.replace('_',' ').title(),ylabel='MAE by fold',xlabel='Model')
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Fold-by-fold model performance: are fusion gains consistent?')
    fig.tight_layout();fig.savefig(output/'03_fold_level_MAE.png',dpi=180);plt.close(fig)


def verify_predictions(pred,summary,official_splits):
    if not len(pred):raise AssertionError('Empty prediction table')
    if pred[['target','fold','film_id']].duplicated().any():raise AssertionError('Duplicate prediction row')
    if pred.split.eq('test').any():raise AssertionError('Final test prediction detected')
    official=official_splits.set_index('film_id')['split'].to_dict()
    if any(official[fid]!=split for fid,split in zip(pred.film_id,pred.split)):
        raise AssertionError('Prediction split disagrees with official assignments')
    if any(not np.isfinite(pred[c]).all() for c in ['actual','pred_metadata','pred_plot','pred_fusion']):
        raise AssertionError('Nonfinite predictions')
    if not np.allclose(pred.pred_fusion, (1-pred.chosen_plot_weight)*pred.pred_metadata+
                      pred.chosen_plot_weight*pred.pred_plot,atol=1e-9):
        raise AssertionError('Fusion predictions do not reconcile')
    for c in ['metadata','plot','fusion']:
        if not np.allclose((pred.actual-pred[f'pred_{c}']).abs(),pred[f'abs_err_{c}'],atol=1e-9):
            raise AssertionError('Absolute-error reconciliation failed')
    for name,g in pred.groupby('target'):
        if name not in TARGETS:raise AssertionError('Unexpected target')
    return {'status':'PASS_INDEPENDENT_PREDICTION_AUDIT','predictions':len(pred),
            'unique_film_target_fold_rows':int(len(pred)),
            'final_test_predictions':0,'errors_reconciled':True,
            'official_split_labels_verified':True,
            'fusion_weights_reconciled':True}


def run(args):
    repo=Path(args.repo).expanduser().resolve()
    out=(Path(args.output) if args.output else repo/(OUT+('_QUICK' if args.quick else ''))).resolve()
    out.mkdir(parents=True,exist_ok=True)
    paths={'master':Path(args.master) if args.master else repo/MASTER,
           'splits':Path(args.splits) if args.splits else repo/SPLITS,
           'plots':Path(args.plots) if args.plots else repo/PLOTS}
    manifest={'version':'v0.1','status':'STARTED','created_utc':datetime.now(timezone.utc).isoformat(),
              'input_paths':{k:str(v) for k,v in paths.items()},
              'input_sha256':{k:sha256(v) for k,v in paths.items()},
              'study_type':'HISTORICAL_INFORMATION_FUSION_PLOT_PROVENANCE_UNVERIFIED',
              'strictly_prerelease_verified':False,
              'targets':TARGETS,
              'quick_smoke_test':bool(args.quick),
              'warnings':['Plot text is archival; its actual prerelease existence is NOT authenticated.',
                          'Metadata incumbent pipeline is reconstructed from documented settings. Numerical parity with prior frozen models is not asserted.',
                          'Historical BT2-BT5 evaluations use official train rows only; Phase1C validation is exposed and diagnostic.',
                          'No Phase1C final test labels, texts, predictions or performance are used.']}
    master,joined=load_join(paths['master'],paths['splits'],paths['plots'],args.text_column)
    official=normalize_splits(read_table(paths['splits']))
    manifest['coverage']={'canonical_films':len(master),
                          'matched_nonempty_plot_films_train':int(joined.split.eq('train').sum()),
                          'matched_nonempty_plot_films_validation':int(joined.split.eq('validation').sum()),
                          'excluded_final_test_films':int(master.split.eq('test').sum()),
                          'plot_source_counts':joined.description_source.fillna('MISSING').value_counts().to_dict() if 'description_source' in joined else 'not available'}
    # Only the historically labeled official training films are used in the backtests.
    alltr=joined.loc[joined.split.eq('train')].sort_values(['release_date_theaters','film_id']).copy()
    allva=joined.loc[joined.split.eq('validation')].sort_values(['release_date_theaters','film_id']).copy()
    tasks=[]
    for name,train_end,eval_start,eval_end in HISTORICAL:
        tr=alltr.loc[alltr.release_date_theaters<=pd.Timestamp(train_end)].copy()
        ev=alltr.loc[alltr.release_date_theaters.between(pd.Timestamp(eval_start),pd.Timestamp(eval_end))].copy()
        if args.quick and name!='BT5':continue
        if len(tr)>=args.min_outer_train and len(ev)>=args.min_outer_eval:
            tasks.append((name,tr,ev))
    if not args.quick and not tasks:raise ValueError('No valid historical folds')
    if not args.skip_validation:
        if not len(allva):raise ValueError('No official validation records with nonempty plot')
        if alltr.release_date_theaters.max()>=allva.release_date_theaters.min():
            raise ValueError('Official train/validation dates overlap or invert')
        tasks.append(('PHASE1C_VALIDATION_EXPOSED',alltr,allva))
    if not tasks:raise ValueError('No backtest or validation tasks')
    print('DMC PRIORITY #1: METADATA + PLOT FUSION v0.1',flush=True)
    print('Excluded official final-test films:',int(master.split.eq('test').sum()),flush=True)
    print('Tasks:',[(f,len(t),len(e)) for f,t,e in tasks],flush=True)
    # Durable resumption of complete fold/target units. All parameters and input
    # hashes are locked to the output directory; changing them requires a NEW
    # output directory, preventing stale cache reuse.
    run_signature={'input_sha256':manifest['input_sha256'],
                   'quick':args.quick,'rf_trees':args.rf_trees,'rf_seeds':args.rf_seeds,
                   'hgb_max_iter':args.hgb_max_iter,'max_features':args.max_features,
                   'min_df':args.min_df,'min_gain_pct':args.min_gain_pct,
                   'inner_min_train':args.min_inner_train,'inner_min_eval':args.min_inner_eval,
                   'tasks':[[fold,len(tr),len(ev)] for fold,tr,ev in tasks],
                   'model_version':'priority1_v01'}
    sig_path=out/'run_signature.json'
    if sig_path.exists():
        prior=json.loads(sig_path.read_text(encoding='utf-8'))
        if prior!=run_signature:
            raise ValueError(f'Resumption signature differs: {sig_path}. '
                             'Use a new --output directory; never mix different runs.')
    else:
        write_json(run_signature,sig_path)
    write_json(manifest,out/'analysis_summary.json')
    allp=[];alls=[]
    for fold,tr,ev in tasks:
        for target in TARGETS:
            cache=out/'model_details'
            cached_pred=cache/f'predictions_{fold}_{target}.csv'
            cached_summary=cache/f'summary_{fold}_{target}.json'
            if cached_pred.exists() and cached_summary.exists():
                try:
                    p=pd.read_csv(cached_pred,low_memory=False)
                    s=json.loads(cached_summary.read_text(encoding='utf-8'))
                    if len(p)!=len(ev) or set(p.film_id)!=set(ev.film_id) or s['target']!=target or s['fold']!=fold:
                        raise ValueError('Invalid cached fold population')
                    if not np.allclose(p.pred_fusion,(1-p.chosen_plot_weight)*p.pred_metadata+
                                       p.chosen_plot_weight*p.pred_plot,atol=1e-9):
                        raise ValueError('Invalid cached fusion predictions')
                    print(f'  RESUME cached: {fold} | {target} | {len(p):,} films',flush=True)
                except (ValueError,KeyError,TypeError,AssertionError) as exc:
                    raise RuntimeError(f'Cached output invalid; inspect or use a new output dir: {cached_pred}') from exc
            else:
                if cached_pred.exists() or cached_summary.exists():
                    print(f'  Partial cache for {fold}/{target}; recomputing.',flush=True)
                p,s=model_outer(tr,ev,target,fold,args,cache)
            allp.append(p);alls.append(s)
    predictions=pd.concat(allp,ignore_index=True)
    predictions.to_csv(out/'paired_predictions.csv',index=False)
    write_json({'folds':alls},out/'fold_summaries.json')
    pv=predictions[predictions.fold!='PHASE1C_VALIDATION_EXPOSED'].copy()
    v=predictions[predictions.fold=='PHASE1C_VALIDATION_EXPOSED'].copy()
    rows=[];bootstrap_rows=[]
    for population,tab in [('historical_training_outer_folds',pv),
                            ('exposed_phase1c_validation',v)]:
        if len(tab)==0:continue
        for target in TARGETS:
            subset=tab[tab.target==target]
            if len(subset)==0:continue
            for model in ['metadata','plot','fusion','equal_blend']:
                rows.append({'population':population,'target':target,'model':model,
                             'n':len(subset),**metrics(subset.actual,subset[f'pred_{model}'])})
            diff=subset.abs_err_metadata.to_numpy()-subset.abs_err_fusion.to_numpy()
            bootstrap_rows.append({'population':population,'target':target,
                                   **bootstrap(diff,args.bootstrap,20261112+(0 if target=='critic_score' else 1))})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out/'paired_bootstrap.csv',index=False)
    write_json(verify_predictions(predictions,manifest,official),out/'verification_summary.json')
    if not pv.empty:save_figures(pv,out)
    manifest['completed_utc']=datetime.now(timezone.utc).isoformat()
    manifest['status']='PASS_QUICK_SMOKE_ONLY' if args.quick else 'PASS_EXPLORATORY_HISTORICAL_AND_EXPOSED_VALIDATION'
    manifest['model_details']='fold_summaries.json'
    manifest['metrics']=rows
    manifest['paired_bootstrap']=bootstrap_rows
    manifest['historical_folds_executed']=sorted(pv.fold.unique().tolist())
    manifest['exposed_phase1c_validation_evaluated']=bool(len(v))
    manifest['final_test_evaluated']=False
    write_json(manifest,out/'analysis_summary.json')
    with (out/'summary.txt').open('w',encoding='utf-8') as f:
        f.write('DMC PRIORITY #1 — METADATA + PLOT-TEXT FUSION v0.1\n')
        f.write('STATUS: '+manifest['status']+'\n')
        f.write('NOT A CERTIFIED PRERELEASE FORECAST. TMDb/OMDb plot descriptions have unknown historical availability.\n')
        f.write('PUBLISHED METADATA INCUMBENT SETTINGS RECONSTRUCTED; NUMERICAL PARITY NOT ESTABLISHED.\n')
        f.write('NO FINAL-TEST EVALUATION. Already exposed Phase 1C validation: descriptive only.\n\n')
        f.write(pd.DataFrame(rows).round(4).to_string(index=False)+'\n\n')
        f.write('Paired bootstrap: metadata MAE minus guarded fusion MAE (positive favors fusion).\n')
        f.write(pd.DataFrame(bootstrap_rows).round(4).to_string(index=False)+'\n')
        f.write('Fusion weight was selected ONLY from earlier inner expanding historical folds.\n')
    print('SUCCESS:',out,flush=True)
    print((out/'summary.txt').read_text(encoding='utf-8')[:3200],flush=True)
    return out


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--master',type=Path)
    p.add_argument('--splits',type=Path)
    p.add_argument('--plots',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--text-column',default='description_text')
    p.add_argument('--rf-trees',type=int,default=600)
    p.add_argument('--hgb-max-iter',type=int,default=300)
    p.add_argument('--rf-seeds',type=lambda s:[int(x) for x in s.split(',')],default=SEEDS)
    p.add_argument('--jobs',type=int,default=-1)
    p.add_argument('--min-df',type=int,default=3)
    p.add_argument('--max-features',type=int,default=25000)
    p.add_argument('--min-gain-pct',type=float,default=.01)
    p.add_argument('--bootstrap',type=int,default=3000)
    p.add_argument('--min-inner-train',type=int,default=80)
    p.add_argument('--min-inner-eval',type=int,default=15)
    p.add_argument('--min-outer-train',type=int,default=150)
    p.add_argument('--min-outer-eval',type=int,default=25)
    p.add_argument('--skip-validation',action='store_true')
    p.add_argument('--quick',action='store_true')
    a=p.parse_args(argv)
    if a.quick:
        a.rf_trees=12;a.rf_seeds=[163];a.hgb_max_iter=30;a.min_df=1;a.max_features=500
        a.bootstrap=100;a.min_inner_train=20;a.min_inner_eval=5
        a.min_outer_train=40;a.min_outer_eval=5
    if a.rf_trees<=0 or not a.rf_seeds or a.bootstrap<100:raise ValueError('Bad tree/seed/bootstrap settings')
    return a


if __name__=='__main__':
    try:run(parse_args())
    except Exception as e:
        print(f'FAILED ({type(e).__name__}): {e}',file=sys.stderr,flush=True)
        raise
