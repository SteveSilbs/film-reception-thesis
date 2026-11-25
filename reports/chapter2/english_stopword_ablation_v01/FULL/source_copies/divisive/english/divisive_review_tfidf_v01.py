#!/usr/bin/env python3
"""DMC Chapter 2: critic-review TF-IDF terms associated with RT critic/audience disagreement.

Two separate regression targets:
  signed_gap   = audience_score - critic_score (positive: audience-favored)
  absolute_gap = abs(signed_gap)              (higher: larger disagreement)

Global descriptive term ranking uses a full-cohort Ridge model. A selected
film's local term contributions instead use its *outer out-of-fold* Ridge
model, ensuring that film's scores and review text were withheld from both
TF-IDF vocabulary fitting and regression training. All inputs are post-release
review excerpts, making these results RETROSPECTIVE, never prerelease or causal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

from cross_corpus_analysis import (
    MASTER_REL, RAW_REVIEW_REL, aggregate_review_text, clean_ids, read_table,
    resolve_column, resolve_master_archive_map, sha256_file, save_json,
)

TARGETS = ('signed_gap', 'absolute_gap')
VERSION = 'v0.1'
OUT_REL = 'reports/chapter2/divisive_review_tfidf_features_v01'


def validate_and_derive(frame: pd.DataFrame, min_reviews: int = 5) -> pd.DataFrame:
    """Film-level, exact-identifier data only. No target values can be imputed."""
    d = clean_ids(frame, 'film-level corpus')
    for col in ('critic_score', 'audience_score', 'document', 'reviews_in_document'):
        if col not in d: raise ValueError(f'Missing required film-level column: {col}')
    for col in ('critic_score','audience_score'):
        d[col] = pd.to_numeric(d[col], errors='coerce')
        if not d[col].notna().all() or not d[col].between(0,100).all():
            raise ValueError(f'{col}: missing or outside 0..100')
    d['signed_gap'] = d['audience_score'] - d['critic_score']
    d['absolute_gap'] = d['signed_gap'].abs()
    d['reviews_in_document'] = pd.to_numeric(d['reviews_in_document'],errors='coerce')
    if d['reviews_in_document'].isna().any() or (d['reviews_in_document'] < 0).any():
        raise ValueError('Invalid nonnegative review counts')
    d['document'] = d['document'].fillna('').astype(str).str.strip()
    eligible = d.loc[(d.reviews_in_document >= min_reviews) & d.document.ne('')].copy()
    if len(eligible) < 9:
        raise ValueError(f'Only {len(eligible)} eligible films (minimum nine); inspect review matching or lower minimum support')
    return eligible.sort_values('film_id').reset_index(drop=True)


def title_column(frame: pd.DataFrame) -> str | None:
    for col in ('title','film_title','movie_title','primaryTitle','primary_title','original_title','name'):
        if col in frame.columns: return col
    return None


def select_film(d: pd.DataFrame, film_id: str | None, film_title: str | None) -> tuple[int,str]:
    if film_id and film_title: raise ValueError('Specify only one of --film-id and --film-title')
    if film_id:
        subset = d.index[d.film_id.astype(str) == film_id].tolist()
        if len(subset) != 1: raise ValueError(f'Film ID {film_id!r} is not eligible or is absent. See eligible_films.csv')
        return int(subset[0]), 'USER_FILM_ID'
    if film_title:
        col = title_column(d)
        if not col: raise ValueError('No film title column available; use --film-id and eligible_films.csv')
        matches = d.index[d[col].fillna('').astype(str).str.casefold().str.strip() == film_title.casefold().strip()].tolist()
        if len(matches) != 1:
            raise ValueError(f'Exact film title {film_title!r} matches {len(matches)} eligible films; use --film-id instead')
        return int(matches[0]), 'USER_EXACT_FILM_TITLE'
    # Illustrative example only; selected after seeing observed outcomes.
    idx = int(d['absolute_gap'].to_numpy(float).argmax())
    return idx, 'AUTO_MAX_OBSERVED_ABSOLUTE_GAP_DESCRIPTIVE_ONLY'


def make_vectorizer(max_features: int, min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, strip_accents='unicode',
        ngram_range=(1,2), min_df=min_df, max_df=.95,
        max_features=max_features, sublinear_tf=True, stop_words="english")


def train_ridge(d: pd.DataFrame, alpha: float, max_features: int, min_df: int):
    vec=make_vectorizer(max_features,min_df)
    x=vec.fit_transform(d.document.tolist())
    reg=Ridge(alpha=alpha,solver='lsqr')
    reg.fit(x,d[list(TARGETS)].to_numpy(float))
    coef=np.asarray(reg.coef_,float)
    if coef.shape != (2,x.shape[1]):
        raise AssertionError(f'Unexpected target coefficients shape {coef.shape}')
    return vec,reg,x


def decade_stratified_splits(d, folds: int, seed: int):
    if 'release_date_theaters' in d.columns:
        yrs = pd.to_datetime(d.release_date_theaters,errors='coerce').dt.year
    elif 'release_year' in d.columns:
        yrs = pd.to_numeric(d.release_year,errors='coerce')
    else:
        yrs = pd.Series(np.nan,index=d.index)
    decade = (yrs//10*10).astype('Int64')
    labels=decade.fillna(-1).astype(str)
    cnt=labels.value_counts()
    if len(cnt)>1 and int(cnt.min())>=folds:
        splitter=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
        return list(splitter.split(np.zeros(len(d)),labels)), 'decade_stratified_shuffled'
    return list(KFold(n_splits=folds,shuffle=True,random_state=seed).split(d)), 'shuffled_kfold'


def metrics(y, p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    return {'mae':float(mean_absolute_error(y,p)),
            'rmse':float(np.sqrt(mean_squared_error(y,p))),
            'r2':float(r2_score(y,p))}


def local_contributions(vec,reg,doc: str,target_i: int) -> tuple[pd.DataFrame, float, float]:
    row=vec.transform([doc]).tocsr()
    terms=vec.get_feature_names_out()
    coef=np.asarray(reg.coef_[target_i],float)
    intercept=float(np.asarray(reg.intercept_,float)[target_i])
    ix=row.indices
    contributions=coef[ix]*row.data
    pred=float(np.asarray(reg.predict(row))[0,target_i])
    total=intercept+float(contributions.sum())
    if not np.isclose(total,pred,atol=1e-5,rtol=1e-6):
        raise AssertionError(f'Local contribution reconciliation failed: {total} != {pred}')
    out=pd.DataFrame({'feature':terms[ix], 'tfidf_value':row.data,
                      'ridge_coefficient':coef[ix],
                      'contribution_points':contributions})
    out['absolute_contribution_points']=out['contribution_points'].abs()
    return out,pred,intercept


def all_global_terms(vec,reg,x) -> pd.DataFrame:
    terms=vec.get_feature_names_out()
    dfreq=np.diff(x.tocsc().indptr)
    return pd.DataFrame({'feature':terms,'film_document_frequency':dfreq.astype(int),
                'signed_gap_coefficient':np.asarray(reg.coef_[0],float),
                'absolute_gap_coefficient':np.asarray(reg.coef_[1],float)})


def top_terms(frame: pd.DataFrame,coef_col: str, direction: str,
              n: int, support: int) -> pd.DataFrame:
    subset=frame.loc[frame.film_document_frequency >= support].copy()
    if direction == 'positive':
        subset=subset[subset[coef_col]>0].sort_values(coef_col,ascending=False)
    elif direction == 'negative':
        subset=subset[subset[coef_col]<0].sort_values(coef_col,ascending=True)
    else: raise ValueError('Invalid direction')
    return subset.head(n).reset_index(drop=True)


def local_top(local:pd.DataFrame,target:str,n=10):
    if target=='absolute_gap':
        positive=local.loc[local.contribution_points>0].nlargest(n,'contribution_points')
        if not positive.empty:
            return positive.reset_index(drop=True)
        # A film can have zero positive absolute-gap contributions: show the
        # largest-magnitude reducing terms instead, never fabricate positives.
        return local.nlargest(n,'absolute_contribution_points').reset_index(drop=True)
    return local.nlargest(n,'absolute_contribution_points').reset_index(drop=True)


def chart_horizontal(d:pd.DataFrame, value_col:str, label:str, path:Path,
                    title:str, color:str|None=None, signed:bool=False, footnote:str=''):
    if d.empty:
        raise ValueError(f'No eligible features to plot: {title}')
    vals=d[value_col].to_numpy(float)
    names=d[label].astype(str).to_list()
    yy=np.arange(len(vals))
    fig,ax=plt.subplots(figsize=(12,7.0 if len(vals)>=8 else 5.0),dpi=160)
    colors=([('#2671a8' if v>=0 else '#c05637') for v in vals] if signed else color or '#28789b')
    ax.barh(yy,vals,color=colors)
    ax.set_yticks(yy,names,fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0,color='#444444',linewidth=.8)
    ax.grid(axis='x',alpha=.2)
    ax.set_axisbelow(True)
    ax.set_title(title,fontsize=13,pad=14)
    ax.set_xlabel('Score points contributed' if value_col=='contribution_points'
                   else 'Ridge coefficient (score points per unit TF-IDF)',fontsize=11)
    far=max(np.abs(vals).max(),.01)
    ax.set_xlim(min(0,vals.min())-.20*far,max(0,vals.max())+.35*far)
    for i,v in enumerate(vals):
        ax.text(v+(0.02*far if v>=0 else -0.02*far),i,f'{v:+.3f}',va='center',
                ha='left' if v>=0 else 'right',fontsize=9)
    if footnote:
        fig.text(.52,.01,footnote,ha='center',fontsize=8.2,color='#444444')
    fig.subplots_adjust(left=.26,right=.97,top=.88,bottom=.13)
    fig.savefig(path,bbox_inches='tight',facecolor='white')
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_oof(oof:pd.DataFrame,path:Path):
    fig,axs=plt.subplots(1,2,figsize=(13,5.2),dpi=140)
    for ax,(target,name) in zip(axs, [('signed_gap','Signed gap (Audience − Critic)'),
                                        ('absolute_gap','Absolute disagreement')]):
        obs=oof[target].to_numpy(float)
        pred=oof[f'oof_{target}_pred'].to_numpy(float)
        ax.scatter(obs,pred,s=7,alpha=.17,rasterized=True)
        lo=min(float(obs.min()),float(pred.min()));hi=max(float(obs.max()),float(pred.max()))
        ax.plot([lo,hi],[lo,hi],linestyle='--',color='#666666',linewidth=1)
        ax.set(xlabel=f'Actual {name} (points)',ylabel='Out-of-fold predicted score',title=name)
        ax.grid(alpha=.15)
    fig.suptitle('TF-IDF Ridge: nonchronological out-of-fold diagnostics')
    fig.tight_layout()
    fig.savefig(path,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def load_real_files(args,out:Path):
    repo=Path(args.repo).expanduser().resolve()
    master=Path(args.master).expanduser() if args.master else repo/MASTER_REL
    review=Path(args.reviews).expanduser() if args.reviews else repo/RAW_REVIEW_REL
    m=clean_ids(read_table(master),'canonical master')
    for col in ('critic_score','audience_score'):
        if col not in m: raise ValueError('Missing '+col+' in master')
    cols=list(pd.read_csv(review,nrows=0).columns)
    shell=pd.DataFrame(columns=cols)
    key=resolve_column(shell,args.review_movie_key or None,
                       ['id','film_id','rt_movie_id','movie_id','rotten_tomatoes_id'], 'review movie identifier')
    text_col=resolve_column(shell,None,['reviewText','review_text','text','review'],'critic-review excerpt')
    review_id=resolve_column(shell,None,['reviewId','review_id'],'unique review identifier')
    keymap,audit=resolve_master_archive_map(m,review,key,args.master_review_key or None,
            Path(args.review_map) if args.review_map else None,out)
    corpus,review_audit=aggregate_review_text(review,keymap,set(m.film_id),out,
                      key,text_col,review_id,0,0)
    keep=['film_id','document','reviews_in_document']
    d=m.merge(corpus[keep],on='film_id',how='left',validate='one_to_one')
    d['document']=d.document.fillna('')
    d['reviews_in_document']=d.reviews_in_document.fillna(0).astype(int)
    files={'master':{'path':str(master),'sha256':sha256_file(master)},
           'reviews':{'path':str(review),'sha256':sha256_file(review)}}
    if args.review_map:
        files['review_map']={'path':str(args.review_map),'sha256':sha256_file(Path(args.review_map))}
    return d, {'source_files':files,'review_mapping_audit':audit,
               'review_aggregation_audit':review_audit,'canonical_films':len(m)}


def run_analysis(d:pd.DataFrame, out:Path, args, load_audit:dict|None=None) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    d=validate_and_derive(d,args.min_reviews)
    if args.min_doc_freq<1: raise ValueError('--min-doc-freq must be >=1')
    if len(d)<args.cv_folds*3: raise ValueError('Too few films for cross-validation; use more films or fewer folds')
    idx,selected_reason=select_film(d,args.film_id,args.film_title)
    film=d.iloc[idx]
    tc=title_column(d)
    name=str(film[tc]) if tc and pd.notna(film[tc]) else str(film.film_id)
    lookup=['film_id','critic_score','audience_score','signed_gap','absolute_gap','reviews_in_document']
    if tc: lookup.insert(1,tc)
    d[lookup].to_csv(out/'eligible_films.csv',index=False)
    print(f'Eligible films: {len(d):,}; selected local example: {name} ({film.film_id})',flush=True)

    splits,split_method=decade_stratified_splits(d,args.cv_folds,args.seed)
    oof=np.full((len(d),2),np.nan)
    selection_fold=None
    local_result={}; fold_term_coeffs=[]
    for k,(train_idx,eval_idx) in enumerate(splits,1):
        tr=d.iloc[train_idx];te=d.iloc[eval_idx]
        vec,reg,_=train_ridge(tr,args.alpha,args.vocab,args.min_df)
        p=np.asarray(reg.predict(vec.transform(te.document.tolist())),float)
        oof[eval_idx]=p
        fold_term_coeffs.append({'signed_gap':dict(zip(vec.get_feature_names_out(),reg.coef_[0].tolist())),
                                 'absolute_gap':dict(zip(vec.get_feature_names_out(),reg.coef_[1].tolist()))})
        if idx in eval_idx:
            selection_fold=k
            if int(idx) in set(map(int,train_idx)): raise AssertionError('Selected film leaked into fit')
            for t_i,target in enumerate(TARGETS):
                contributions,pred,intercept=local_contributions(vec,reg,str(film.document),t_i)
                local_result[target]={'all':contributions,'predicted':pred,'intercept':intercept,
                                      'sum_all_term_contributions':float(contributions.contribution_points.sum())}
        print(f'  Completed outer fold {k}/{len(splits)}: train={len(tr):,}, evaluation={len(te):,}',flush=True)
    if not np.isfinite(oof).all() or selection_fold is None:raise AssertionError('OOF coverage or local-film assignment failed')
    outpred=d[lookup].copy()
    for i,t in enumerate(TARGETS):outpred[f'oof_{t}_pred']=oof[:,i]
    outpred.to_csv(out/'film_oof_predictions.csv',index=False)

    # Global ranking is descriptive and refits on all eligible films; unlike local
    # explanations this ranking is intentionally not a held-out selection test.
    vec,reg,x=train_ridge(d,args.alpha,args.vocab,args.min_df)
    allterms=all_global_terms(vec,reg,x)
    allterms['signed_gap_fold_coefficient_sign_agreement']=np.nan
    allterms['absolute_gap_fold_coefficient_sign_agreement']=np.nan
    for t in TARGETS:
        fld=fold_term_coeffs
        sign_agreement=[];support_folds=[]
        for term,coef in zip(allterms.feature,allterms[f'{t}_coefficient']):
            vals=[f[t][term] for f in fld if term in f[t]]
            support_folds.append(len(vals))
            sign_agreement.append(float(np.mean(np.sign(vals)==np.sign(coef))) if vals else np.nan)
        allterms[f'{t}_fold_coefficient_sign_agreement']=sign_agreement
        allterms[f'{t}_fold_vocabulary_presence_count']=support_folds
    allterms.to_csv(out/'global_term_coefficients.csv',index=False)
    main={
        'global_top10_absolute_gap':top_terms(allterms,'absolute_gap_coefficient','positive',10,args.min_doc_freq),
        'global_top10_audience_favored':top_terms(allterms,'signed_gap_coefficient','positive',10,args.min_doc_freq),
        'global_top10_critic_favored':top_terms(allterms,'signed_gap_coefficient','negative',10,args.min_doc_freq),
        'film_top10_absolute_gap':local_top(local_result['absolute_gap']['all'],'absolute_gap'),
        'film_top10_signed_gap':local_top(local_result['signed_gap']['all'],'signed_gap'),
    }
    for f,frame in main.items():
        frame.to_csv(out/(f+'.csv'),index=False)
    for t in TARGETS:
        local_result[t]['all'].to_csv(out/f'film_all_{t}_contributions.csv',index=False)
    # When none of the observed features increases predicted Absolute Gap,
    # explicitly show reducing rather than inventing an increasing feature.
    local_abs=main['film_top10_absolute_gap']
    increases=bool((local_abs.contribution_points>0).any())
    chart_horizontal(local_abs,'contribution_points','feature',
                     out/'04_selected_film_absolute_gap_terms.png',
                     f'{name}: phrases {"increasing" if increases else "reducing"} predicted Absolute Gap',
                     signed=not increases,
                     footnote='Held-out-fold model | contribution = TF-IDF value × coefficient; top 10 only')
    chart_horizontal(main['film_top10_signed_gap'],'contribution_points','feature',
                     out/'05_selected_film_signed_gap_terms.png',
                     f'{name}: review phrases influencing predicted Signed Gap',signed=True,
                     footnote='Blue: Audience-favored (+) | Orange: Critic-favored (−) | held-out-film weights')
    chart_horizontal(main['global_top10_absolute_gap'],'absolute_gap_coefficient','feature',
                     out/'01_corpus_top10_divisive_terms.png',
                     'Critic-review terms associated with larger |Audience − Critic|',
                     footnote=f'All {len(d):,} eligible films | minimum {args.min_doc_freq} films containing term | retrospective')
    chart_horizontal(main['global_top10_audience_favored'],'signed_gap_coefficient','feature',
                     out/'02_corpus_top10_audience_favored_terms.png',
                     'Review terms associated with Audience Score > Critic Score',
                     footnote='Positive coefficient predicts a more audience-favored signed gap')
    chart_horizontal(main['global_top10_critic_favored'],'signed_gap_coefficient','feature',
                     out/'03_corpus_top10_critic_favored_terms.png',
                     'Review terms associated with Critic Score > Audience Score',signed=True,
                     footnote='Negative coefficient predicts a more critic-favored signed gap')
    plot_oof(outpred,out/'06_oof_gap_reconstruction.png')

    model_metrics={}
    for i,t in enumerate(TARGETS):
        y=d[t].to_numpy(float)
        model_metrics[t]={
            'tfidf_ridge_oof':metrics(y,oof[:,i]),
            'training_fold_median_baseline_oof':None
        }
    # Recompute aligned training-median baseline in original row order.
    for i,t in enumerate(TARGETS):
        baseline=np.full(len(d),np.nan)
        for tr,ev in splits: baseline[ev]=float(d.iloc[tr][t].median())
        model_metrics[t]['training_fold_median_baseline_oof']=metrics(d[t],baseline)

    report={
        'status':'PASS_DESCRIPTIVE_TFIDF_DISAGREEMENT_ANALYSIS',
        'version':VERSION, 'generated_utc':datetime.now(timezone.utc).isoformat(),
        'study':'nonchronological_retropective_post_release_association',
        'canonical_source_population':load_audit or {},
        'eligible_films':len(d),
        'eligible_review_excerpts_total':int(d.reviews_in_document.sum()),
        'configuration':{'min_reviews':args.min_reviews,'min_doc_freq_global_term':args.min_doc_freq,
            'tfidf_ngram_range':[1,2],'tfidf_max_features':args.vocab,'tfidf_min_df':args.min_df,
            'tfidf_max_df':.95,'tfidf_sublinear_tf':True,'ridge_alpha':args.alpha,
            'cv_folds':args.cv_folds,'cv_seed':args.seed,'split_method':split_method,
            'signed_gap_definition':'audience_score - critic_score',
            'absolute_gap_definition':'abs(signed_gap)'},
        'global_feature_count':len(allterms),
        'global_ranking':'full-corpus Ridge coefficients, support filtered; exploratory, no coefficient p-values',
        'cv_performance':model_metrics,
        'selected_film':{'film_id':str(film.film_id),'film_title':name,
            'selection_reason':selected_reason,'outer_fold':selection_fold,
            'was_excluded_from_local_training':True,
            'observed_critic_score':float(film.critic_score),
            'observed_audience_score':float(film.audience_score),
            'observed_signed_gap':float(film.signed_gap),
            'observed_absolute_gap':float(film.absolute_gap),
            'reviews_in_document':int(film.reviews_in_document),
            'no_positive_absolute_gap_term_present':not increases,
            'local_predictions':{t:{'predicted':local_result[t]['predicted'],
              'intercept':local_result[t]['intercept'],
              'all_term_contributions_sum':local_result[t]['sum_all_term_contributions'],
              'top10_contributions_sum':float(main['film_top10_'+t].contribution_points.sum())}
             for t in TARGETS}},
        'feature_tables':{key:len(tab) for key,tab in main.items()},
        'limitations':['Term coefficients are predictive associations, not causal effects or p-values.',
            'Correlated n-grams make coefficient ranks unstable across changes in corpus/model.',
            'Global term ranking uses the same retrospective corpus on which terms are selected.',
            'Local film contributions come only from the outer training fold, not fitted to selected film.',
            'Review excerpts can contain phrases related directly to the Rotten Tomatoes Critic Score.',
            'The source is critic-review excerpts, not full external review articles.',
            'Absolute Gap is disagreement magnitude; Signed Gap determines which group rated higher.',
            'The selected illustration defaults to the largest observed gap if no film is requested.',
            'Outer cross-validation is shuffled; test-period films are intentionally included and are not a fresh holdout.']
    }
    save_json(report,out/'analysis_summary.json')
    lines=[f'DMC Chapter 2 — TF-IDF language associated with critic/audience disagreement',
           f'Status: {report["status"]}',
           f'Eligible films: {len(d):,}; review excerpts: {int(d.reviews_in_document.sum()):,}',
           f'Selected film: {name} ({film.film_id}); selection: {selected_reason}',
           f'Actual: Critic {film.critic_score:.1f}, Audience {film.audience_score:.1f}; signed gap {film.signed_gap:+.1f}; absolute gap {film.absolute_gap:.1f}',
           f'Film explanation uses OUT-OF-FOLD trained model ({selection_fold}/{args.cv_folds})',
           'GLOBAL TOP 10 terms for ABSOLUTE GAP (association, not causal):']
    lines += [f'  {i:2d}. {v.feature}: coefficient {v.absolute_gap_coefficient:+.4f}, support {v.film_document_frequency} films' for i,v in enumerate(main['global_top10_absolute_gap'].itertuples(),1)]
    lines += ['LOCAL TOP 10 terms for the selected film (absolute-gap score point contributions):']
    lines += [f'  {i:2d}. {v.feature}: {v.contribution_points:+.4f} (tfidf={v.tfidf_value:.4f}; coef={v.ridge_coefficient:+.4f})' for i,v in enumerate(main['film_top10_absolute_gap'].itertuples(),1)]
    for t in TARGETS:
        lines.append(f'{t} OOF MAE: {model_metrics[t]["tfidf_ridge_oof"]["mae"]:.4f} vs median baseline {model_metrics[t]["training_fold_median_baseline_oof"]["mae"]:.4f}')
    lines += ['WARNING: Review language is post-release, correlated with Tomatometer construction, and not a causal or prerelease explanation.','The positive absolute-gap coefficient represents a larger predicted disagreement, not which side favors the film.']
    (out/'RESULTS_AND_INTERPRETATION.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--repo',required=True,help='Root of dmc-film-reception-thesis')
    p.add_argument('--master',default='',help='Override canonical master parquet')
    p.add_argument('--reviews',default='',help='Override raw Rotten Tomatoes critic reviews CSV')
    p.add_argument('--output',default='',help='Results directory')
    p.add_argument('--film-id',default='',help='Exact canonical film_id to explain')
    p.add_argument('--film-title',default='',help='Exact uniquely matching film title (not fuzzy)')
    p.add_argument('--master-review-key',default='',help='Master identifier column linking to review id')
    p.add_argument('--review-map',default='',help='Optional exact mapping CSV: film_id + raw movie id')
    p.add_argument('--review-movie-key',default='',help='Raw review archive movie identifier column')
    p.add_argument('--min-reviews',type=int,default=5)
    p.add_argument('--min-doc-freq',type=int,default=25,help='Minimum film document frequency for global ranking')
    p.add_argument('--vocab',type=int,default=20000)
    p.add_argument('--min-df',type=int,default=3)
    p.add_argument('--alpha',type=float,default=10.0)
    p.add_argument('--cv-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=20261119)
    args=p.parse_args(argv)
    if args.cv_folds<2 or args.min_df<1 or args.vocab<20 or args.min_reviews<1 or args.alpha<=0:
        p.error('Require folds>=2, min_df>=1, vocab>=20, min_reviews>=1, alpha>0')
    return args


def main(argv=None):
    args=parse_args(argv)
    repo=Path(args.repo).expanduser().resolve()
    out=Path(args.output) if args.output else repo/OUT_REL
    out.mkdir(parents=True,exist_ok=True)
    d,load_audit=load_real_files(args,out)
    report=run_analysis(d,out,args,load_audit)
    print('SUCCESS:',report['status'])
    print('Results:',out)
    print('Selected example:',report['selected_film']['film_title'])
    for t in TARGETS:
        print(t,'OOF MAE',round(report['cv_performance'][t]['tfidf_ridge_oof']['mae'],3))


if __name__=='__main__':main()
