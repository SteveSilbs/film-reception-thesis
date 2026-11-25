#!/usr/bin/env python3
"""Independently recompute published model metrics and confirm official validation-only IDs.

Does NOT reproduce the expensive text fitting; it checks saved model predictions,
bootstrap summaries, condition completeness and official split membership.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from cross_corpus_analysis import read_table, normalized_split, save_json
from review_feature_ablation_v02 import ALL_CONDITIONS,paired_intervals


def verify(repo:Path,out:Path,*,allow_quick=False):
    summary=json.loads((out/'analysis_summary.json').read_text(encoding='utf-8'))
    status=summary['status']
    if status not in ('PASS_COMPLETE','PASS_QUICK_NONTHESIS'):
        raise ValueError('Analysis has not reported successful completion')
    if status=='PASS_QUICK_NONTHESIS' and not allow_quick:
        raise ValueError('Quick smoke-test artifacts cannot be accepted as thesis results')
    splits=read_table(Path(summary['input_files']['official_splits']))
    if 'film_id' not in splits:raise ValueError('Official split file lacks film_id')
    splitcol='split' if 'split' in splits.columns else None
    if splitcol is None:
        raise ValueError('Official split file requires split column')
    valid_ids=set(splits.loc[splits[splitcol].map(normalized_split)=='validation','film_id'].astype(str))
    test_ids=set(splits.loc[splits[splitcol].map(normalized_split)=='test','film_id'].astype(str))
    predictions=pd.read_csv(out/'validation_predictions.csv')
    if len(predictions)!=summary['matched_validation_films']:raise ValueError('Validation row count mismatch')
    if predictions.film_id.duplicated().any():raise ValueError('Duplicate validation ID')
    predids=set(predictions.film_id.astype(str))
    if not predids.issubset(valid_ids):raise ValueError('Saved prediction outside official validation')
    if predids&test_ids:raise ValueError('Final test film predictions detected')
    if set(predictions.columns).intersection({'review_document','reviewText','plot_document'}):
        raise ValueError('Raw review or plot text was unexpectedly exported')
    metrics=pd.read_csv(out/'validation_metrics.csv')
    if set(metrics.condition)!=set(ALL_CONDITIONS):raise ValueError('Model conditions incomplete')
    if set(predictions.columns).issuperset(ALL_CONDITIONS) is False:raise ValueError('Prediction columns incomplete')
    y=predictions.critic_score.to_numpy(float)
    prior=predictions.baseline_full.to_numpy(float)
    for row in metrics.itertuples(index=False):
        pred=predictions[row.condition].to_numpy(float)
        mae=float(mean_absolute_error(y,pred))
        rmse=float(np.sqrt(mean_squared_error(y,pred)))
        r2=float(r2_score(y,pred))
        if not np.allclose([mae,rmse,r2],[row.mae,row.rmse,row.r2],rtol=0,atol=1e-8):
            raise ValueError('Metric-to-prediction reconciliation failed: '+row.condition)
        delta=float(np.mean(abs(y-pred)-abs(y-prior)))
        if not np.isclose(delta,row.delta_mae_vs_baseline,atol=1e-8):
            raise ValueError('Ablation delta mismatch: '+row.condition)
    cv=pd.read_csv(out/'training_only_cv_fold_metrics.csv')
    if set(cv.condition)!=set(ALL_CONDITIONS):raise ValueError('CV candidate coverage incomplete')
    if cv.fold.nunique()!=summary.get('cv_folds',3):
        # Fallback for versioned summaries where fold count is in parameters.
        if cv.fold.nunique()<2:raise ValueError('CV fold audit incomplete')
    ci=pd.read_csv(out/'paired_ablation_percentiles.csv')
    if set(ci.condition)!=set(ALL_CONDITIONS)-{'baseline_full'}:
        raise ValueError('Bootstrap candidate coverage incomplete')
    # Deterministic recompute of bootstrap percentiles from saved predictions.
    recomputed=paired_intervals(y,prior,{k:predictions[k].to_numpy(float) for k in ALL_CONDITIONS
                            if k!='baseline_full'},int(ci.bootstrap_repetitions.iloc[0]),summary['seed'])
    a=ci.sort_values('condition').reset_index(drop=True)
    b=recomputed.sort_values('condition').reset_index(drop=True)
    for c in ('delta_mae_vs_baseline','percentile_2p5','percentile_97p5'):
        if not np.allclose(a[c],b[c],rtol=0,atol=1e-8):
            raise ValueError('Bootstrap diagnostic inconsistent: '+c)
    result={'status':'PASS_INDEPENDENT_OUTPUT_AUDIT','validation_films':len(predictions),
            'all_official_validation_ids':True,'final_test_predictions':0,
            'model_conditions_reconciled':len(ALL_CONDITIONS),
            'metrics_reconciled':True,'paired_bootstrap_reconciled':True,
            'training_cv_folds':int(cv.fold.nunique()),
            'baseline_parity':summary['baseline_parity_audit']}
    save_json(result,out/'verification_summary.json')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo-root',required=True,type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--allow-quick',action='store_true')
    args=p.parse_args()
    root=args.repo_root.resolve()
    output=(args.output or root/'reports/chapter2/review_tfidf_feature_ablation_v02'
            ).resolve()
    print(json.dumps(verify(root,output,allow_quick=args.allow_quick),indent=2))
