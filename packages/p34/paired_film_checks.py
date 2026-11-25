"""Paired film-level MAE improvements with same held-out film identities.

Resampling is descriptive and conditional on saved predictions; model selection
and multiple testing are not corrected. Positive mean improvement favors English.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SOURCES={
 'word_svd':('validation_predictions.csv','observed_critic_score', ['predicted_word_tfidf','predicted_svd']),
 'word_selection':('validation_predictions.csv','observed_critic_score', ['pred_tfidf_ridge_direct','pred_tfidf_svd200_ridge','pred_tfidf_kbest5000_ridge']),
 'matched_plot_review':('matched_validation_predictions.csv','critic_score',['predicted_plot','predicted_review']),
 'review_ridge':('review_tfidf_validation_predictions.csv','critic_score',['predicted_ridge_score']),
 'divisive':('film_oof_predictions.csv',None,['oof_signed_gap_pred','oof_absolute_gap_pred']),
 'review_ablation':('validation_predictions.csv','critic_score',['baseline_full']),
 'chronological_stack':('paired_predictions.csv','actual',['pred_review','pred_ridge_stack','pred_selected']),
 'full_data_stack':('all_data_oof_predictions.csv','actual',['pred_review','pred_ridge_stack','pred_selected']),
}


def paired_film_improvements(exp:str,control:Path,treatment:Path,B:int=1500,seed:int=20261119):
    filename,actualcol,candidates=SOURCES[exp]
    p0=control/filename;p1=treatment/filename
    if not p0.is_file() or not p1.is_file():
        return [],[f'Prediction file missing: {p0 if not p0.is_file() else p1}']
    a=pd.read_csv(p0,low_memory=False)
    b=pd.read_csv(p1,low_memory=False)
    keys=['film_id']+[x for x in ['target','population','fold','outer_fold'] if x in a.columns and x in b.columns]
    if any(x not in a.columns or x not in b.columns for x in keys):
        return [],['Film IDs missing, cannot perform paired film comparison']
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        return [],[f'Duplicate prediction key {keys}: paired bootstrap skipped']
    if len(a)!=len(b):
        return [],[f'Different film population sizes, none={len(a)}, english={len(b)}']
    a[keys]=a[keys].astype(str)
    b[keys]=b[keys].astype(str)
    merged=a.merge(b,on=keys,how='outer',indicator=True,validate='one_to_one',suffixes=('_none','_english'))
    if not (merged['_merge']=='both').all():
        return [],[f'Different film IDs; no matched paired analysis ({merged._merge.value_counts().to_dict()})']
    rng=np.random.default_rng(seed)
    results=[];warnings=[]
    for model in candidates:
        if model not in a.columns or model not in b.columns:
            warnings.append(f'Skipped missing model {model} in {filename}')
            continue
        if actualcol is None:
            # Only the divisive file has a distinct true column for each target.
            measured='signed_gap' if 'signed_gap' in model else 'absolute_gap'
        else:
            measured=actualcol
        aa=measured+'_none';bb=measured+'_english'
        if aa not in merged or bb not in merged:
            warnings.append(f'Actual values missing: {measured}');continue
        true0=pd.to_numeric(merged[aa],errors='coerce').to_numpy(float)
        true1=pd.to_numeric(merged[bb],errors='coerce').to_numpy(float)
        if not np.isfinite(true0).all() or not np.isfinite(true1).all() or not np.allclose(true0,true1,atol=1e-9,rtol=0):
            warnings.append(f'{model}: actual scores differ or are missing; paired inference skipped');continue
        p0vals=pd.to_numeric(merged[model+'_none'],errors='coerce').to_numpy(float)
        p1vals=pd.to_numeric(merged[model+'_english'],errors='coerce').to_numpy(float)
        if not np.isfinite(p0vals).all() or not np.isfinite(p1vals).all():
            warnings.append(f'{model}: nonfinite prediction(s), skipped');continue
        if 'target' in merged.columns:
            groups=list(merged.groupby('target').indices.items())
        elif actualcol=='critic_score' or actualcol=='observed_critic_score':
            groups=[('critic_score',np.arange(len(merged)))]
        elif model.startswith('oof_'):
            groups=[(measured,np.arange(len(merged)))]
        else:groups=[('all',np.arange(len(merged)))]
        for target,idx in groups:
            idx=np.asarray(idx,dtype=int)
            if len(idx)<5:continue
            d0=np.abs(true0[idx]-p0vals[idx]);d1=np.abs(true1[idx]-p1vals[idx])
            gain=d0-d1
            n=len(gain)
            means=np.empty(B,float)
            for j in range(B):means[j]=np.mean(gain[rng.integers(0,n,size=n)])
            lo,hi=np.quantile(means,[.025,.975])
            results.append({'experiment':exp,'model':model,'target':target,'n_matched_film_predictions':n,
                  'mae_none':float(d0.mean()),'mae_english':float(d1.mean()),
                  'mean_paired_MAE_gain_positive_english':float(gain.mean()),
                  'paired_bootstrap_CI95_low':float(lo),'paired_bootstrap_CI95_high':float(hi),
                  'repetitions':B,
                  'interpretation':'descriptive fixed-prediction film bootstrap; no model-selection or multiple-testing adjustment'})
    return results,warnings
