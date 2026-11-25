#!/usr/bin/env python3
"""DMC Chapter 2 v0.2 — controlled retrospective review TF-IDF feature ablations.

This is an EXPLORATORY analysis on the already-used validation cohort. It cannot
claim independent prerelease prediction or establish causal word importance.
The official Phase 1C final test set is never scored or included in text assembly.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import heapq
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from cross_corpus_analysis import (
    MASTER_REL, SPLITS_REL, PLOT_REL, RAW_REVIEW_REL,
    aggregate_review_text, canonical_inputs, read_table, resolve_master_archive_map,
    resolve_column, sha256_file, save_json, utc_now,
)
from matched_tfidf import load_plot_docs

OUT_REL = 'reports/chapter2/review_tfidf_feature_ablation_v02'
PREVIOUS_REL = 'reports/chapter2/matched_review_vs_plot_tfidf_v01'

# Exploratory terms, chosen in part after reviewing earlier fitted coefficients.
# NOT an independent, prespecified importance test. Exact tokens and all 1-2 grams
# containing them will be dropped from the frozen baseline feature space.
MANUAL_EVALUATIVE = set('''
    good great best wonderful brilliant excellent superb masterpiece amazing
    impressive outstanding powerful beautiful witty entertaining fascinating classic
    funny hilarious moving terrific remarkable delightful charming compelling
    engaging memorable magnificent exquisite perfect flawless exceptional
    bad worst awful terrible horrible atrocious dreadful dull bland boring
    unfunny lame stupid inept poorly fails failed failure mess disastrous
    disappointing tedious mediocre weak predictable incoherent ridiculous
    lifeless dreadful unwatchable forgettable insipid tedious
'''.split())
GENRE = set('''
    documentary documentaries comedy comedies drama dramas horror thriller
    thrillers action romance romantic animated animation musical musicals
    western westerns science fiction sci sci-fi fantasy fantasies crime
    noir biopic biographical war historical adventure adventures family
'''.split())
ALL_CONDITIONS = [
    'baseline_full', 'without_manual_eval', 'without_vader_lexicon',
    'without_genre', 'without_numeric', 'without_stopwords',
    'unigrams_only','bigrams_only',
    'cap_5','cap_10','cap_20','cap_50',
    'review_count_only','baseline_plus_log_count',
]
CAPS=(5,10,20,50)


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--repo-root',type=Path,required=True)
    p.add_argument('--master',type=Path)
    p.add_argument('--splits',type=Path)
    p.add_argument('--plot-corpus',type=Path)
    p.add_argument('--review-corpus',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--master-review-key')
    p.add_argument('--review-map',type=Path)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--quick-train',type=int,default=120)
    p.add_argument('--quick-validation',type=int,default=45)
    p.add_argument('--cv-folds',type=int,default=3)
    p.add_argument('--bootstrap-repetitions',type=int,default=2000)
    p.add_argument('--seed',type=int,default=20261112)
    p.add_argument('--max-features',type=int,default=20000)
    p.add_argument('--min-df',type=int,default=3)
    p.add_argument('--ridge-alpha',type=float,default=10.)
    p.add_argument('--no-baseline-parity-check',action='store_true',
                   help='Use only if prior matched v0.1 results are absent or deliberately changed')
    p.add_argument('--manual-lexicon',type=Path,help='Optional one-token-per-line lexicon; overrides bundled exploratory list')
    return p.parse_args(argv)


def vectorizer(ngram=(1,2),min_df=3,max_features=20000):
    return TfidfVectorizer(lowercase=True, strip_accents='unicode',
       ngram_range=ngram, min_df=min_df, max_df=.95,
       max_features=max_features, sublinear_tf=True, stop_words="english")


def get_vader_words():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    lex=SentimentIntensityAnalyzer().lexicon
    return {str(x).lower() for x in lex if re.fullmatch(r'[a-z]+',str(x).lower())}


def term_mask(words:np.ndarray,kind:str,manual:set[str],vader:set[str]):
    if kind=='without_manual_eval': stop=manual
    elif kind=='without_vader_lexicon': stop=vader
    elif kind=='without_genre': stop=GENRE
    elif kind=='without_stopwords': stop=set(ENGLISH_STOP_WORDS)
    elif kind=='without_numeric':
        return np.asarray([not any(c.isdigit() for c in term) for term in words],dtype=bool)
    else: raise ValueError(kind)
    return np.asarray([not bool(set(term.lower().split()) & stop) for term in words],dtype=bool)


def least_squares(train_x,val_x,y,alpha:float):
    model=Ridge(alpha=alpha,solver='lsqr')
    model.fit(train_x,y)
    return model.predict(val_x)


def standardized_count(train_counts,val_counts):
    tr=np.log1p(np.asarray(train_counts,dtype=float))
    va=np.log1p(np.asarray(val_counts,dtype=float))
    mu=tr.mean();sd=tr.std()
    if sd<1e-12: sd=1.
    return sparse.csr_matrix(((tr-mu)/sd).reshape(-1,1)),sparse.csr_matrix(((va-mu)/sd).reshape(-1,1))


def model_predictions(tr:pd.DataFrame,va:pd.DataFrame, *,min_df:int,max_features:int,
                      alpha:float, manual:set[str],vader:set[str], verbose=False):
    """Every TF-IDF vocabulary and IDF is fitted only on `tr` (a fold or all training films).

    Feature removals mask a train-fitted, frozen TF-IDF representation and refit Ridge.
    Unigrams/bigrams and capped-text experiments fit their own train-only vectorizers.
    """
    y=tr.critic_score.to_numpy(float)
    vect=vectorizer((1,2),min_df,max_features)
    X=vect.fit_transform(tr.review_document.tolist())
    V=vect.transform(va.review_document.tolist())
    vocab=vect.get_feature_names_out()
    result={}; metadata={}
    result['baseline_full']=least_squares(X,V,y,alpha)
    metadata['baseline_full']={'vocabulary_size':len(vocab),'training_nnz':int(X.nnz)}
    for kind in ('without_manual_eval','without_vader_lexicon','without_genre','without_numeric','without_stopwords'):
        mask=term_mask(vocab,kind,manual,vader)
        if mask.sum()<1: raise ValueError(f'Ablation {kind} removed every vocabulary term')
        result[kind]=least_squares(X[:,mask],V[:,mask],y,alpha)
        metadata[kind]={'vocabulary_size':int(mask.sum()),'removed_terms':int((~mask).sum()),
                        'baseline_vocabulary_terms':len(vocab),
                        'method':'Frozen train-fitted TF-IDF columns removed; Ridge refitted; no renormalization'}
        if verbose: print(f'  {kind}: removed {(~mask).sum():,} terms',flush=True)
    for kind,ngram in [('unigrams_only',(1,1)),('bigrams_only',(2,2))]:
        v=vectorizer(ngram,min_df,max_features)
        tx=v.fit_transform(tr.review_document.tolist()); vx=v.transform(va.review_document.tolist())
        result[kind]=least_squares(tx,vx,y,alpha)
        metadata[kind]={'vocabulary_size':int(tx.shape[1]),'ngram_range':list(ngram)}
    for cap in CAPS:
        kind=f'cap_{cap}'
        v=vectorizer((1,2),min_df,max_features)
        tx=v.fit_transform(tr[kind].tolist()); vx=v.transform(va[kind].tolist())
        result[kind]=least_squares(tx,vx,y,alpha)
        metadata[kind]={'vocabulary_size':int(tx.shape[1]),'max_excerpts_per_film':cap,
                        'selection':'Lowest salted SHA-256 hash of distinct review IDs'}
    ct,cv=standardized_count(tr.reviews_in_document,va.reviews_in_document)
    result['review_count_only']=least_squares(ct,cv,y,alpha)
    result['baseline_plus_log_count']=least_squares(sparse.hstack([X,ct],format='csr'),
          sparse.hstack([V,cv],format='csr'),y,alpha)
    metadata['review_count_only']={'feature':'training-standardized log(1+number of reviews)'}
    metadata['baseline_plus_log_count']={'features':'Full TF-IDF plus standardized log(1+number of reviews)'}
    assert set(result)==set(ALL_CONDITIONS)
    return result, metadata


def cap_documents(review_path:Path,mapping:dict[str,str],allowed:set[str],
                  review_counts:pd.DataFrame,seed:int):
    """Second CSV scan; choose nested reproducible cap samples without raw row-order bias.

    Full baseline uses the *original matched v0.1* aggregation function separately,
    to preserve exact text, deduplication rules and regression parity.
    """
    required={'film_id','reviews_in_document'}
    assert required.issubset(review_counts.columns)
    maxcap=max(CAPS)
    heaps=defaultdict(list)
    seen=set()
    valid_n=defaultdict(int)
    cols=['id','reviewId','reviewText']
    for chunk in pd.read_csv(review_path,usecols=cols,
                             dtype={'id':'string','reviewId':'string'},chunksize=125000,low_memory=False):
        for movie,rid,text in chunk.itertuples(index=False,name=None):
            if pd.isna(movie):continue
            fid=mapping.get(str(movie).strip())
            if fid not in allowed or pd.isna(text):continue
            txt=str(text).strip()
            if not txt:continue
            if pd.isna(rid): raise ValueError('Blank reviewId on development film')
            rid=str(rid).strip()
            if not rid: raise ValueError('Blank reviewId on development film')
            if rid in seen: continue  # full upstream extractor rejects conflicting duplicates
            seen.add(rid)
            valid_n[fid]+=1
            salt=f'{seed}:{rid}'.encode('utf-8')
            key=int.from_bytes(hashlib.sha256(salt).digest()[:8],'big')
            # max-heap of smallest hashes, deterministic secondary order by review ID
            h=heaps[fid]
            elem=(-key,rid,txt)
            if len(h)<maxcap:heapq.heappush(h,elem)
            elif elem[0]>h[0][0]:heapq.heapreplace(h,elem)
    mismatches=[]
    expected=review_counts.set_index('film_id')['reviews_in_document'].to_dict()
    for fid in sorted(allowed):
        if valid_n[fid]!=int(expected[fid]):
            mismatches.append((fid,valid_n[fid],int(expected[fid])))
    if mismatches:
        raise ValueError(f'Review cap source parity failed for {len(mismatches)} films; examples={mismatches[:3]}')
    rows=[]
    for fid in sorted(allowed):
        # Sort by smallest hash first. Hash collision is resolved by review ID, rare.
        ordered=sorted(heaps[fid],key=lambda x:(-x[0],x[1]))
        row={'film_id':fid}
        for cap in CAPS:
            row[f'cap_{cap}']=' '.join(x[2] for x in ordered[:cap])
            row[f'cap_{cap}_n']=min(cap,int(expected[fid]))
        rows.append(row)
    return pd.DataFrame(rows),{'review_ids_for_allowed_films':len(seen),
        'review_counts_identical_to_original_aggregator':True,
        'number_of_films':len(rows),'method':'nested salted-SHA256 review-ID samples',
        'max_stored_excerpts_per_film':maxcap,'salt_seed':seed}


def all_metrics(y,pred):
    y=np.asarray(y,float);pred=np.asarray(pred,float)
    return dict(mae=float(mean_absolute_error(y,pred)),
        rmse=float(np.sqrt(mean_squared_error(y,pred))),r2=float(r2_score(y,pred)),
        pearson_r=float(np.corrcoef(y,pred)[0,1]) if np.std(pred)>1e-12 else None)


def paired_intervals(y,baseline,others,B:int,seed:int):
    rng=np.random.default_rng(seed)
    base=np.abs(np.asarray(y)-np.asarray(baseline))
    results=[]
    for kind,pred in others.items():
        delta=np.abs(np.asarray(y)-np.asarray(pred))-base
        # Positive ablation MAE difference => baseline was better; importance proxy.
        draws=np.empty(B)
        for b in range(B):
            draws[b]=delta[rng.integers(0,len(delta),len(delta))].mean()
        lo,hi=np.quantile(draws,[0.025,0.975])
        results.append(dict(condition=kind,delta_mae_vs_baseline=float(delta.mean()),
            percentile_2p5=float(lo),percentile_97p5=float(hi),
            bootstrap_repetitions=B,films_condition_better=int((delta<0).sum()),
            films_baseline_better=int((delta>0).sum()),ties=int((delta==0).sum()),
            interpretation='Exploratory, conditional validation bootstrap, not confirmatory feature importance'))
    return pd.DataFrame(results)


def plot_results(metrics,ci,cvmetrics,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.size']=10
    delta=ci.sort_values('delta_mae_vs_baseline').copy()
    fig,ax=plt.subplots(figsize=(10,7.5))
    y=np.arange(len(delta))
    errlo=delta.delta_mae_vs_baseline-delta.percentile_2p5
    errhi=delta.percentile_97p5-delta.delta_mae_vs_baseline
    ax.errorbar(delta.delta_mae_vs_baseline,y,xerr=np.vstack([errlo,errhi]),
        fmt='o',capsize=3)
    ax.axvline(0,ls='--',lw=1,color='black')
    ax.set_yticks(y,delta.condition)
    ax.set_xlabel('Validation MAE minus full-baseline MAE (positive: baseline better)')
    ax.set_title('TF-IDF feature ablations: paired validation error differences\n2.5–97.5% film-bootstrap percentiles (exploratory)')
    ax.grid(axis='x',alpha=.2);fig.tight_layout()
    fig.savefig(out/'01_feature_ablation_delta_MAE.png',dpi=200);plt.close(fig)

    d=metrics.set_index('condition')['mae']
    fig,ax=plt.subplots(figsize=(8.5,5.5))
    labels=['5','10','20','50','All']
    vals=[d[f'cap_{x}'] for x in CAPS]+[d['baseline_full']]
    ax.plot(labels,vals,marker='o')
    ax.set(xlabel='Maximum review excerpts per film',ylabel='Validation MAE (lower better)',
        title='Within-film review-text cap experiment (identical films)')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'02_review_count_caps.png',dpi=200);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,5))
    keys=['unigrams_only','bigrams_only','baseline_full']
    bars=ax.bar(['1-grams','2-grams','1–2 grams'],[d[x] for x in keys])
    ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set(ylabel='Validation MAE',title='Word n-gram feature structure (same film IDs)')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
    fig.savefig(out/'03_unigram_bigram_comparison.png',dpi=200);plt.close(fig)

    cv=cvmetrics.groupby('condition',as_index=False)['fold_mae'].agg(['mean','std']).reset_index()
    cv=cv.sort_values('mean',ascending=True)
    fig,ax=plt.subplots(figsize=(10,6.5))
    ax.barh(cv['condition'],cv['mean'],xerr=cv['std'])
    ax.invert_yaxis();ax.set(xlabel='Training-only cross-validation MAE',
        title='Model ablations on training films only (CV mean ± fold SD)')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);fig.tight_layout()
    fig.savefig(out/'04_train_only_CV_MAE.png',dpi=200);plt.close(fig)


def verify_baseline(out,repo,train,val,preds,paths,skip=False,tol=1e-5):
    prior=repo/PREVIOUS_REL
    prior_s=prior/'analysis_summary.json'
    prior_p=prior/'matched_validation_predictions.csv'
    audit={'prior_summary_found':prior_s.is_file(),'prior_predictions_found':prior_p.is_file(),
           'baseline_parity_check_skipped':skip}
    if skip: return audit
    if not prior_s.is_file() or not prior_p.is_file():
        raise FileNotFoundError('Prior matched experiment missing. Run DMC_Chapter2_Matched_Corpus_TFIDF_v01 first, '
        'or pass -NoBaselineParityCheck only if you knowingly waive exact baseline reproducibility.')
    ps=json.loads(prior_s.read_text(encoding='utf-8'))
    if ps.get('status')!='PASS_COMPLETE':raise ValueError('Prior matched experiment status not PASS_COMPLETE')
    for name in ('master','official_splits','plots','review_archive'):
        if ps['input_sha256'][name]!=sha256_file(paths[name]):
            raise ValueError('Baseline source file differs from previous experiment: '+name)
    expected_train=ps['matched_train_ids_sha256'];expected_val=ps['matched_validation_ids_sha256']
    hash_list=lambda x:hashlib.sha256('\n'.join(x).encode()).hexdigest()
    if hash_list(train.film_id.tolist())!=expected_train or hash_list(val.film_id.tolist())!=expected_val:
        raise ValueError('Matched film population differs from v0.1; baseline parity FAIL')
    p=pd.read_csv(prior_p,usecols=['film_id','predicted_review'])
    m=preds[['film_id','baseline_full']].merge(p,on='film_id',validate='one_to_one')
    if len(m)!=len(val): raise ValueError('Matched baseline prediction film ID parity FAIL')
    maxdiff=float(np.max(np.abs(m['baseline_full']-m['predicted_review'])))
    audit.update({'max_abs_prediction_difference':maxdiff,'same_film_ids':True,
                  'source_hashes_match_prior':True,
                  'strict_baseline_reproduced':maxdiff<=tol})
    if maxdiff>tol:
        raise ValueError(f'Full baseline not reproduced: max prediction change {maxdiff:.7g} > {tol}. '
                         'Do not interpret ablations until resolved.')
    return audit


def execute(args):
    repo=args.repo_root.expanduser().resolve()
    out=(args.output or repo/(OUT_REL+('_QUICK' if args.quick else ''))).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    paths={'master':args.master or repo/MASTER_REL,
           'official_splits':args.splits or repo/SPLITS_REL,
           'plots':args.plot_corpus or repo/PLOT_REL,
           'review_archive':args.review_corpus or repo/RAW_REVIEW_REL}
    report={'status':'RUNNING','version':'v0.2','utc_started':utc_now(),
            'purpose':'RETROSPECTIVE_EXPLORATORY_FEATURE_ABLATIONS_NOT_PRERELEASE_PREDICTION',
            'quick_smoke_test':bool(args.quick),'input_files':{k:str(v) for k,v in paths.items()}}
    save_json(report,out/'analysis_summary.json')
    try:
        manual=set(MANUAL_EVALUATIVE)
        if args.manual_lexicon:
            manual={s.strip().lower() for s in args.manual_lexicon.read_text(encoding='utf8').splitlines()
                    if s.strip() and not s.lstrip().startswith('#')}
            if any(not re.fullmatch(r'[a-z]+',s) for s in manual):
                raise ValueError('Manual lexicon must contain one lowercase word per line')
        vader=get_vader_words()
        report['manual_evaluative_lexicon']=sorted(manual)
        report['vader_lexicon_size_all']=len(vader)
        report['model_alpha']=args.ridge_alpha
        report['max_features']=args.max_features
        report['min_df']=args.min_df
        report['seed']=args.seed
        if args.cv_folds<2 or args.cv_folds>5:raise ValueError('CV folds must be 2–5')
        if args.bootstrap_repetitions<20:raise ValueError('Bootstrap repetitions must be >=20')
        master,splits=canonical_inputs(paths['master'],paths['official_splits'])
        dev=master.drop(columns=['split'],errors='ignore').merge(splits,on='film_id',validate='one_to_one')
        if len(dev)!=len(master):raise ValueError('Master/split ID parity failure')
        plot=load_plot_docs(paths['plots'],master,splits)
        plot=plot[plot.split.isin(['train','validation'])].copy()
        header=pd.read_csv(paths['review_archive'],nrows=0).columns.tolist()
        for c in ('id','reviewId','reviewText'):
            if c not in header:raise ValueError('Raw review archive missing expected '+c)
        mapping,map_audit=resolve_master_archive_map(master,paths['review_archive'],
            'id',args.master_review_key,args.review_map,out)
        report['mapping_audit']=map_audit
        allowed=set(plot.film_id)
        reviews,rev_audit=aggregate_review_text(paths['review_archive'],mapping,allowed,out,
            'id','reviewText','reviewId',0,0)
        report['review_aggregation_audit']=rev_audit
        d=dev.loc[dev.split.isin(['train','validation']),['film_id','critic_score','split']]
        matched=d.merge(plot.drop(columns=['split']),on='film_id',validate='one_to_one')
        matched=matched.merge(reviews[['film_id','document','reviews_in_document']],on='film_id',validate='one_to_one')
        matched=matched.rename(columns={'document':'review_document'})
        matched=matched[matched.critic_score.notna()].copy()
        train=matched[matched.split=='train'].sort_values('film_id').copy()
        val=matched[matched.split=='validation'].sort_values('film_id').copy()
        if args.quick:
            train=train.head(args.quick_train).copy()
            val=val.head(args.quick_validation).copy()
        if len(train)<args.cv_folds*3 or len(val)<5:raise ValueError('Insufficient matched records')
        ids=set(train.film_id)|set(val.film_id)
        if len(ids)!=len(train)+len(val):raise ValueError('Train/val overlap detected')
        testids=set(splits.loc[splits.split=='test','film_id'])
        if ids&testids:raise ValueError('Final test ID detected in matched subset')
        print(f'Matched films: train={len(train):,}, validation={len(val):,}; test evaluated=0',flush=True)
        # Run cap assembler against only these selected films to avoid extra memory.
        caps,cap_audit=cap_documents(paths['review_archive'],mapping,ids,
               matched.loc[matched.film_id.isin(ids),['film_id','reviews_in_document']],args.seed)
        report['cap_selection_audit']=cap_audit
        train=train.merge(caps,on='film_id',validate='one_to_one')
        val=val.merge(caps,on='film_id',validate='one_to_one')
        params=dict(min_df=1 if args.quick else args.min_df,
                    max_features=min(2000,args.max_features) if args.quick else args.max_features,
                    alpha=args.ridge_alpha,manual=manual,vader=vader)
        report['input_sha256']={k:sha256_file(v) for k,v in paths.items()}
        report['matched_training_films']=len(train)
        report['matched_validation_films']=len(val)
        report['cv_folds']=args.cv_folds
        report['final_test_evaluated']=False
        report['validation_uses_prior_explored_cohort']=True
        report['conditions']=ALL_CONDITIONS
        report['parameters']=dict((k,v) for k,v in params.items() if k not in ('manual','vader'))
        save_json(report,out/'analysis_summary.json')
        cvrows=[]
        kf=KFold(n_splits=args.cv_folds,shuffle=True,random_state=args.seed)
        for fold,(ti,vi) in enumerate(kf.split(train),1):
            print(f'TRAIN ONLY CV fold {fold}/{args.cv_folds}...',flush=True)
            tt=train.iloc[ti];vv=train.iloc[vi]
            preds,_=model_predictions(tt,vv,**params)
            y=vv.critic_score.to_numpy(float)
            for name,pr in preds.items():
                cvrows.append(dict(fold=fold,condition=name,fold_n=len(vv),
                        fold_mae=float(mean_absolute_error(y,pr)),
                        fold_rmse=float(np.sqrt(mean_squared_error(y,pr)))))
        cvdf=pd.DataFrame(cvrows)
        cvdf.to_csv(out/'training_only_cv_fold_metrics.csv',index=False)
        cvs=cvdf.groupby('condition',as_index=False).agg(cv_mean_mae=('fold_mae','mean'),
             cv_sd_mae=('fold_mae','std'),cv_mean_rmse=('fold_rmse','mean'))
        cvs.sort_values('cv_mean_mae').to_csv(out/'training_only_cv_summary.csv',index=False)
        print('Fitting all fixed ablations on full training films; validating on fixed validation cohort...',flush=True)
        preds,meta=model_predictions(train,val,**params,verbose=True)
        y=val.critic_score.to_numpy(float)
        scored=val[['film_id','critic_score','reviews_in_document']].copy()
        for c in ('description_source',):
            if c in val:scored[c]=val[c].to_numpy()
        for c,v in preds.items():scored[c]=v
        scored.to_csv(out/'validation_predictions.csv',index=False)
        rows=[]
        for name in ALL_CONDITIONS:
            rows.append({'condition':name,'n':len(y),**all_metrics(y,preds[name]),
                         'delta_mae_vs_baseline':float(np.mean(np.abs(y-preds[name])-np.abs(y-preds['baseline_full'])))})
        metrics=pd.DataFrame(rows)
        metrics.to_csv(out/'validation_metrics.csv',index=False)
        ci=paired_intervals(y,preds['baseline_full'],
                    {k:v for k,v in preds.items() if k!='baseline_full'},
                    B=args.bootstrap_repetitions,seed=args.seed)
        ci.to_csv(out/'paired_ablation_percentiles.csv',index=False)
        caps_report=[]
        for c in CAPS:
            caps_report.append({'cap':c,'matched_val_films':len(val),
                'validation_films_having_at_least_cap_reviews':int((val.reviews_in_document>=c).sum()),
                'total_validation_excerpts_used':int(val[f'cap_{c}_n'].sum()),
                'mae_all_validation':float(metrics.set_index('condition').loc[f'cap_{c}','mae'])})
        pd.DataFrame(caps_report).to_csv(out/'review_cap_support.csv',index=False)
        groupdf=pd.DataFrame([dict(condition=k,**v) for k,v in meta.items()])
        groupdf.to_csv(out/'feature_group_audit.csv',index=False)
        if not args.quick:
            audit=verify_baseline(out,repo,train,val,scored,paths,
                                  skip=args.no_baseline_parity_check)
        else:audit={'baseline_parity_check_skipped':True,'quick_test':True}
        report['baseline_parity_audit']=audit
        plot_results(metrics,ci,cvdf,out)
        # Preserve no raw text or arbitrary review IDs in outputs.
        summary_lines=[
            f'DMC Review TF-IDF Feature Ablation v0.2 — {"PASS_QUICK_NONTHESIS" if args.quick else "PASS_COMPLETE"}',
            f'Train films={len(train):,}; validation films={len(val):,}; final-test films predicted=0',
            'Retrospective critical-reception reconstruction, NOT prerelease prediction.',
            f'Baseline MAE={float(metrics.loc[metrics.condition=="baseline_full","mae"].iloc[0]):.3f}',
            '', 'Training-only CV (lower MAE is better):',
        ]
        for row in cvs.sort_values('cv_mean_mae').itertuples(index=False):
            summary_lines.append(f'  {row.condition:<27} {row.cv_mean_mae:7.3f}')
        summary_lines += ['', 'Validation MAE relative to identical-film baseline (positive means removal worsened):']
        for row in metrics.sort_values('delta_mae_vs_baseline',ascending=False).itertuples(index=False):
            summary_lines.append(f'  {row.condition:<27} MAE {row.mae:7.3f}  delta {row.delta_mae_vs_baseline:+.3f}')
        summary_lines += ['', 'NOTE: Manual evaluative lexicon was selected after looking at earlier term rankings.',
             'NOTE: Reusing the already-explored validation population yields EXPLORATORY comparisons only.',
             'NOTE: Positive evaluation differences are not causal estimates of feature importance.',
             'NOTE: Review language overlaps the underlying Tomatometer scoring process.',
             'NOTE: Full baseline is compared to previous matched run when available.',
             'Previous canonical inputs were never modified.']
        (out/'summary.txt').write_text('\n'.join(summary_lines)+'\n',encoding='utf8')
        report['status']='PASS_QUICK_NONTHESIS' if args.quick else 'PASS_COMPLETE'
        report['validation_results']=metrics.to_dict('records')
        report['cv_results']=cvs.to_dict('records')
        report['feature_group_audit']=meta
        report['output_directory']=str(out)
        report['interpretation']='Exploratory feature ablation, NOT independent validation, and NOT prerelease prediction.'
        save_json(report,out/'analysis_summary.json')
        print('\n'.join(summary_lines),flush=True)
        return out
    except Exception as exc:
        report['status']='FAILED_REQUIRES_CORRECTION'
        report['error']=f'{type(exc).__name__}: {exc}'
        save_json(report,out/'analysis_summary.json')
        raise


if __name__=='__main__':
    execute(parse())
