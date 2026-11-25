#!/usr/bin/env python3
"""Matched-film retrospective TF-IDF comparison: Rotten Tomatoes review excerpts vs TMDb/OMDb plot descriptions.

Fit two independently vectorized TF-IDF/Ridge models on precisely the SAME
Phase 1C training-film IDs, evaluate on precisely the SAME validation-film IDs.
Final Phase 1C test films are never vectorized, fitted or evaluated.

Reviews may directly contribute to RT Tomatometer scores: the comparison is
retrospective reception reconstruction, NOT a prerelease forecasting test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cross_corpus_analysis import (
    MASTER_REL, SPLITS_REL, PLOT_REL, RAW_REVIEW_REL,
    canonical_inputs, read_table, clean_ids, sha256_file, save_json,
    resolve_column, resolve_master_archive_map, aggregate_review_text,
    regression_metrics, utc_now
)


DEFAULT_OUTPUT = 'reports/chapter2/matched_review_vs_plot_tfidf_v01'


def load_plot_docs(path: Path, master: pd.DataFrame, splits: pd.DataFrame,
                   text_col: str = 'description_text') -> pd.DataFrame:
    plots = clean_ids(read_table(path), 'Chapter 2.2 plot-description corpus')
    if text_col not in plots:
        raise ValueError(f'Plot-description column {text_col!r} missing; found {list(plots.columns)}')
    cols=['film_id',text_col]
    for c in ('description_source', 'has_text', 'decision', 'historically_prerelease_verified'):
        if c in plots.columns:
            cols.append(c)
    p=plots[cols].copy().rename(columns={text_col:'plot_document'})
    p['plot_document']=p['plot_document'].fillna('').astype(str).str.strip()
    p=p[p.plot_document.str.len()>0].copy()
    p=p.merge(splits,on='film_id',how='left',validate='one_to_one')
    if p['split'].isna().any():
        raise ValueError('Plot corpus has unknown/missing official Phase 1C split assignments')
    if not set(p.film_id).issubset(set(master.film_id)):
        raise ValueError('Plot corpus contains IDs absent from canonical master')
    return p


def fit_and_predict(d_train: pd.DataFrame,d_val: pd.DataFrame, *,
                    source: str, min_df: int, max_features: int, ridge_alpha: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    col='review_document' if source=='review' else 'plot_document'
    vec=TfidfVectorizer(lowercase=True, strip_accents='unicode',
                        ngram_range=(1,2),min_df=min_df,max_df=.95,
                        max_features=max_features, sublinear_tf=True,
                        stop_words="english")
    tr=vec.fit_transform(d_train[col].tolist())
    va=vec.transform(d_val[col].tolist())
    y_tr=d_train.critic_score.to_numpy(float)
    model=Ridge(alpha=ridge_alpha,solver='lsqr')
    model.fit(tr,y_tr)
    pred=model.predict(va)
    return pred,{'vocabulary_terms':tr.shape[1], 'training_matrix_shape':list(tr.shape),
                 'validation_matrix_shape':list(va.shape),
                 'training_nonzeros':int(tr.nnz),
                 'validation_nonzeros':int(va.nnz),
                 'ridge_alpha':ridge_alpha,
                 'tfidf_settings':{'ngram_range':[1,2], 'max_features':max_features,
                                   'min_df':min_df,'max_df':0.95,
                                   'sublinear_tf':True,'stop_words':None}},vec,model


def paired_bootstrap(y: np.ndarray, pred_review: np.ndarray, pred_plot: np.ndarray,
                     B: int=5000, seed: int=20261112,
                     permutations: int=10000) -> tuple[dict, np.ndarray]:
    if len(y)!=len(pred_review) or len(y)!=len(pred_plot):
        raise ValueError('Paired validation arrays must have identical length')
    if len(y)<5:
        raise ValueError('Insufficient paired validation films for resampling')
    rng=np.random.default_rng(seed)
    # Positive value indicates review-text TF-IDF has smaller MAE.
    diff=np.abs(y-pred_plot)-np.abs(y-pred_review)
    point=float(diff.mean())
    boot=np.empty(B, dtype=float)
    for i in range(B):
        idx=rng.integers(0,len(diff),size=len(diff))
        boot[i]=float(diff[idx].mean())
    lo,hi=np.quantile(boot,[.025,.975])
    # Paired sign-flip randomization. Under the sharp label-exchangeability null,
    # each pair's observed error contrast can reverse sign; two-sided p-value.
    # This is exploratory, and assumes film-level exchangeability.
    extreme=0
    abs_observed=abs(point)
    for _ in range(permutations):
        signs=rng.choice((-1.,1.),size=len(diff))
        random_delta=abs(float(np.mean(signs*diff)))
        extreme+=int(random_delta >= abs_observed-1e-14)
    randomization_p=(1+extreme)/(1+permutations)
    return {'n_common_validation_films':int(len(y)),
            'definition':'MAE(plot TF-IDF) minus MAE(review TF-IDF); positive favors review text',
            'point_improvement_points':point,
            'bootstrap_2p5':float(lo),'bootstrap_97p5':float(hi),
            'bootstrap_median':float(np.median(boot)),
            'bootstrap_repetitions':B,'randomization_p_two_sided':float(randomization_p),
            'randomization_repetitions':permutations,
            'random_seed':seed,
            'films_review_smaller_abs_error':int((diff>0).sum()),
            'films_plot_smaller_abs_error':int((diff<0).sum()),
            'films_tied_abs_error':int((diff==0).sum()),
            'interpretation':'Retrospective paired validation comparison, film-level bootstrap. Not prerelease prediction.'}, boot


def charts(pred:pd.DataFrame, boots:np.ndarray, out:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    y=pred.critic_score.to_numpy(float)
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.7),sharex=True,sharey=True)
    for ax,col,title in ((axs[0],'predicted_plot','Plot-description TF-IDF'),
                         (axs[1],'predicted_review','Critic-review TF-IDF')):
        ax.scatter(y,pred[col],s=12,alpha=.18,rasterized=True,edgecolors='none')
        ax.plot([0,100],[0,100],'k--',linewidth=1,label='Perfect agreement')
        ax.set(title=title,xlim=(-2,102),ylim=(-10,115),xlabel='Observed RT critic score')
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    axs[0].set_ylabel('Predicted RT critic score')
    fig.suptitle(f'Same {len(pred):,} validation films; separate models fitted on same training-film IDs')
    fig.tight_layout(); fig.savefig(out/'01_matched_actual_vs_predicted.png',dpi=210);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5))
    xs=['Training-mean baseline','Plot TF-IDF + Ridge','Review TF-IDF + Ridge']
    vals=[float(np.abs(pred.critic_score-pred.predicted_mean).mean()),
          float(np.abs(pred.critic_score-pred.predicted_plot).mean()),
          float(np.abs(pred.critic_score-pred.predicted_review).mean())]
    bars=ax.bar(xs,vals)
    ax.bar_label(bars,fmt='%.3f',padding=4)
    ax.set(ylabel='Mean absolute error (RT critic points; lower is better)',
           title=f'Matched validation MAE (N={len(pred):,})',ylim=(0,max(vals)*1.18))
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(out/'02_matched_validation_mae.png',dpi=210);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,5.5))
    ax.hist(boots,bins=50)
    ax.axvline(0,color='black',linestyle='--',linewidth=1,label='Equal MAE')
    ax.axvline(float(np.mean(pred.abs_err_plot-pred.abs_err_review)),
               linestyle='-',linewidth=1.6,label='Observed MAE advantage')
    low,high=np.quantile(boots,[.025,.975])
    ax.axvline(low,linestyle=':',label='2.5–97.5% bootstrap percentiles')
    ax.axvline(high,linestyle=':')
    ax.set(xlabel='Plot MAE minus review MAE (positive favors reviews)',
           ylabel='Bootstrap replicates',title='Paired film-level bootstrap: error difference')
    ax.grid(axis='y',alpha=.14);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'03_paired_bootstrap_mae_difference.png',dpi=210);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,5.8))
    ax.scatter(pred.abs_err_plot,pred.abs_err_review,s=12,alpha=.18,
               edgecolors='none',rasterized=True)
    ax.plot([0,100],[0,100],'k--',linewidth=1)
    ax.set(xlim=(0,105),ylim=(0,105),xlabel='Plot TF-IDF absolute error',
           ylabel='Review TF-IDF absolute error',
           title='Film-by-film error comparison (below diagonal: reviews better)')
    ax.grid(alpha=.16);fig.tight_layout()
    fig.savefig(out/'04_paired_film_absolute_errors.png',dpi=210);plt.close(fig)


def summarize_by_support(pred:pd.DataFrame)->pd.DataFrame:
    rows=[]
    for name,mask in [('all_common_validation',np.ones(len(pred),dtype=bool)),
                      ('reviews_ge_5',pred.reviews_in_document>=5),
                      ('reviews_ge_20',pred.reviews_in_document>=20),
                      ('reviews_ge_50',pred.reviews_in_document>=50)]:
        df=pred.loc[mask]
        if len(df)<5: continue
        y=df.critic_score.to_numpy(float)
        review=df.predicted_review.to_numpy(float)
        plot=df.predicted_plot.to_numpy(float)
        from sklearn.metrics import mean_absolute_error, r2_score
        rows.append({'group':name,'n':len(df),
                     'review_mae':float(mean_absolute_error(y,review)),
                     'plot_mae':float(mean_absolute_error(y,plot)),
                     'plot_minus_review_mae':float(mean_absolute_error(y,plot)-mean_absolute_error(y,review)),
                     'review_r2':float(r2_score(y,review)),
                     'plot_r2':float(r2_score(y,plot))})
    return pd.DataFrame(rows)


def compare(args) -> Path:
    repo=Path(args.repo_root).expanduser().resolve()
    default_output = DEFAULT_OUTPUT + ('_QUICK' if args.quick else '')
    out=(Path(args.output) if args.output else repo/default_output).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    paths={'master':Path(args.master) if args.master else repo/MASTER_REL,
           'official_splits':Path(args.splits) if args.splits else repo/SPLITS_REL,
           'plots':Path(args.plot_corpus) if args.plot_corpus else repo/PLOT_REL,
           'review_archive':Path(args.review_corpus) if args.review_corpus else repo/RAW_REVIEW_REL}
    summary={'version':'v0.1','status':'STARTED','created_utc':utc_now(),
             'quick_smoke_test':bool(args.quick),
             'source_files':{k:str(v) for k,v in paths.items()},
             'input_sha256':{k:sha256_file(v) for k,v in paths.items()},
             'purpose':'MATCHED_FILM_RETROSPECTIVE_RECONSTRUCTION_NOT_PRERELEASE_FORECAST'}
    save_json(summary,out/'analysis_summary.json')
    try:
        master,splits=canonical_inputs(paths['master'],paths['official_splits'])
        # The split assignments are authoritative, not any duplicate master column.
        dev=master.drop(columns=['split'], errors='ignore').merge(
            splits,on='film_id',how='inner',validate='one_to_one')
        if len(dev)!=len(master):
            raise ValueError('Official split merge must preserve every canonical master film')
        if set(dev.split.unique())!={'train','validation','test'}:
            raise ValueError('Expected train/validation/test partition in official splits')
        p=load_plot_docs(paths['plots'],master,splits,args.plot_text_column)
        plot_dev=p[p.split.isin(['train','validation'])].copy()
        archive_header=pd.read_csv(paths['review_archive'],nrows=0).columns.tolist()
        rev_key=resolve_column(pd.DataFrame(columns=archive_header),args.review_movie_column,
                        ['id','film_id','rt_movie_id','movie_id','rotten_tomatoes_id'],'review movie key')
        txt_col=resolve_column(pd.DataFrame(columns=archive_header),args.review_text_column,
                        ['reviewText','review_text','text','review'],'review text')
        rid_col=resolve_column(pd.DataFrame(columns=archive_header),args.review_id_column,
                        ['reviewId','review_id'],'review ID')
        mapping,id_info=resolve_master_archive_map(master,paths['review_archive'],
                                                    rev_key,args.master_review_key,
                                                    Path(args.review_map) if args.review_map else None,out)
        summary['mapping_audit']=id_info
        # Only plot-available training/validation film reviews are processed.
        allowed=set(plot_dev.film_id)
        reviews,review_audit=aggregate_review_text(paths['review_archive'],mapping,allowed,
                      out,rev_key,txt_col,rid_col,args.max_reviews_per_film,
                      args.max_review_chars)
        summary['review_extraction_audit']=review_audit
        d=dev.loc[dev.split.isin(['train','validation']),['film_id','critic_score','split']]
        matched=d.merge(plot_dev.drop(columns=['split']),on='film_id',how='inner',validate='one_to_one')
        matched=matched.merge(reviews[['film_id','document','reviews_in_document','eligible_unique_reviews_before_cap']],
                              on='film_id',how='inner',validate='one_to_one')
        matched=matched.rename(columns={'document':'review_document'})
        matched=matched[matched.critic_score.notna()].copy()
        if matched.film_id.duplicated().any():raise ValueError('Duplicate matched film IDs')
        if (matched.split=='test').any():raise ValueError('Final test film leaked into analysis')
        train=matched.loc[matched.split=='train'].sort_values('film_id').copy()
        val=matched.loc[matched.split=='validation'].sort_values('film_id').copy()
        if args.quick:
            train=train.head(args.quick_train).copy(); val=val.head(args.quick_validation).copy()
        if len(train)<10 or len(val)<5:
            raise ValueError(f'Insufficient common training or validation film records: train={len(train)}, val={len(val)}')
        # Hard paired-ID parity: review and plot features share exactly these rows.
        train_ids=train.film_id.tolist();val_ids=val.film_id.tolist()
        assert set(train_ids).isdisjoint(val_ids)
        test_ids=set(splits.loc[splits.split=='test','film_id'])
        assert not (test_ids & (set(train_ids)|set(val_ids)))
        print(f'Matched films: train={len(train):,}; validation={len(val):,}; final test evaluated=0',flush=True)
        params={'min_df':1 if args.quick else args.min_df,
                'max_features':args.max_features if not args.quick else min(2000,args.max_features),
                'ridge_alpha':args.ridge_alpha}
        pv_review,info_review,vec_review,model_review=fit_and_predict(train,val,source='review',**params)
        pv_plot,info_plot,vec_plot,model_plot=fit_and_predict(train,val,source='plot',**params)
        y=val.critic_score.to_numpy(float)
        predicted_mean=np.repeat(float(train.critic_score.mean()),len(val))
        pred=val[['film_id','critic_score','reviews_in_document']].copy()
        for col in ('description_source','eligible_unique_reviews_before_cap'):
            if col in val: pred[col]=val[col].to_numpy()
        pred['predicted_mean']=predicted_mean
        pred['predicted_review']=pv_review
        pred['predicted_plot']=pv_plot
        pred['abs_err_mean']=np.abs(y-predicted_mean)
        pred['abs_err_review']=np.abs(y-pv_review)
        pred['abs_err_plot']=np.abs(y-pv_plot)
        pred['paired_improvement_plot_minus_review']=pred.abs_err_plot-pred.abs_err_review
        pred.to_csv(out/'matched_validation_predictions.csv',index=False)
        scores=[regression_metrics(y,predicted_mean,'training_mean','same_validation_films'),
                regression_metrics(y,pv_plot,'plot_description_tfidf_ridge','same_validation_films'),
                regression_metrics(y,pv_review,'review_excerpt_tfidf_ridge','same_validation_films')]
        pd.DataFrame(scores).to_csv(out/'matched_validation_metrics.csv',index=False)
        boot_report,boot=paired_bootstrap(y,pv_review,pv_plot,
                       B=args.bootstrap_repetitions,seed=args.seed,
                       permutations=args.randomization_repetitions)
        save_json(boot_report,out/'paired_bootstrap_summary.json')
        pd.DataFrame({'bootstrap_delta_mae':boot}).to_csv(out/'paired_bootstrap_replicates.csv',index=False)
        support=summarize_by_support(pred)
        support.to_csv(out/'paired_review_support_metrics.csv',index=False)
        charts(pred,boot,out)
        audit=pd.DataFrame([
            {'step':'canonical_master','films':len(master)},
            {'step':'official_training','films':int((dev.split=='train').sum())},
            {'step':'official_validation','films':int((dev.split=='validation').sum())},
            {'step':'official_final_test_NOT_EVALUATED','films':int((dev.split=='test').sum())},
            {'step':'plot_usable_development','films':len(plot_dev)},
            {'step':'review_usable_on_plot_available_development','films':len(reviews)},
            {'step':'matched_train','films':len(train)},
            {'step':'matched_validation','films':len(val)},
        ])
        audit.to_csv(out/'population_audit.csv',index=False)
        # Do not persist full review documents; store only the finite prediction records.
        summary.update({'status':'PASS_QUICK_NONTHESIS' if args.quick else 'PASS_COMPLETE',
                'canonical_films':len(master),'matched_training_films':len(train),
                'matched_validation_films':len(val),'final_test_evaluated':False,
                'matched_train_ids_sha256':hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
                'matched_validation_ids_sha256':hashlib.sha256('\n'.join(val_ids).encode()).hexdigest(),
                'shared_training_and_validation_ids':True,
                'model_params':params,'plot_model':info_plot,'review_model':info_review,
                'validation_metrics':scores,'paired_resampling':boot_report,
                'observed_review_support_subgroups':support.to_dict('records'),
                'limits':['Review excerpts may be the very material used to produce Tomatometer scores',
                          'Retrospective TMDb/OMDb plot descriptions are not certified to exist before release',
                          'Models are refitted on the same film IDs; content types and lengths differ',
                          'Resampling at film level does not solve all selection and historical biases',
                          'Review-support threshold groups are different film subsets']})
        save_json(summary,out/'analysis_summary.json')
        lines=[f'DMC Matched-film TF-IDF comparison — {summary["status"]}',
               f'Train {len(train):,}; validation {len(val):,}; final test used: NO',
               'Same training film IDs, same validation film IDs, same vectorizer specification and Ridge alpha.',
               'Metrics (same validation films):']
        for s in scores:
            lines.append(f'  {s["model"]}: MAE={s["mae"]:.3f}, RMSE={s["rmse"]:.3f}, R2={s["r2"]:.3f}')
        lines += [f'Paired MAE advantage (plot minus reviews): {boot_report["point_improvement_points"]:+.3f} points',
                 f'Bootstrap 2.5–97.5%: {boot_report["bootstrap_2p5"]:+.3f} to {boot_report["bootstrap_97p5"]:+.3f}',
                 f'Paired sign-flip randomization p (exploratory): {boot_report["randomization_p_two_sided"]:.6f}',
                 'RETROSPECTIVE RECONSTRUCTION ONLY: review text overlaps RT scoring evidence.',
                 'No input files were overwritten.']
        (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('\n'.join(lines),flush=True)
        return out
    except Exception as exc:
        summary.update({'status':'FAILED_REQUIRES_CORRECTION','error':f'{type(exc).__name__}: {exc}'})
        save_json(summary,out/'analysis_summary.json')
        raise


def get_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--repo-root',required=True,type=Path)
    p.add_argument('--master',type=Path)
    p.add_argument('--splits',type=Path)
    p.add_argument('--plot-corpus',type=Path)
    p.add_argument('--review-corpus',type=Path)
    p.add_argument('--review-map',type=Path)
    p.add_argument('--master-review-key')
    p.add_argument('--review-movie-column',default='id')
    p.add_argument('--review-id-column',default='reviewId')
    p.add_argument('--review-text-column',default='reviewText')
    p.add_argument('--plot-text-column',default='description_text')
    p.add_argument('--max-reviews-per-film',type=int,default=0)
    p.add_argument('--max-review-chars',type=int,default=0)
    p.add_argument('--min-df',type=int,default=3)
    p.add_argument('--max-features',type=int,default=20000)
    p.add_argument('--ridge-alpha',type=float,default=10.0)
    p.add_argument('--bootstrap-repetitions',type=int,default=5000)
    p.add_argument('--randomization-repetitions',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261112)
    p.add_argument('--output',type=Path)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--quick-train',type=int,default=100)
    p.add_argument('--quick-validation',type=int,default=40)
    return p.parse_args(argv)


if __name__=='__main__':
    args=get_args()
    compare(args)
