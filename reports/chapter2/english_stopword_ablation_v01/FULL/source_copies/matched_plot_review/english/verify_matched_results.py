#!/usr/bin/env python3
"""Independent audit of a completed matched corpus TF-IDF analysis."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from cross_corpus_analysis import SPLITS_REL, read_table, clean_ids, normalized_split


def verify(repo_root:Path, output:Path, allow_quick:bool=False)->dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    report=json.loads((output/'analysis_summary.json').read_text(encoding='utf-8'))
    status=report['status']
    if status!='PASS_COMPLETE' and not (allow_quick and status=='PASS_QUICK_NONTHESIS'):
        raise ValueError(f'Output is not a completed full thesis run: {status}')
    p=pd.read_csv(output/'matched_validation_predictions.csv',dtype={'film_id':'string'})
    m=pd.read_csv(output/'matched_validation_metrics.csv')
    b=json.loads((output/'paired_bootstrap_summary.json').read_text())
    required={'film_id','critic_score','predicted_mean','predicted_plot','predicted_review',
              'abs_err_mean','abs_err_plot','abs_err_review','paired_improvement_plot_minus_review'}
    if not required.issubset(p.columns):
        raise ValueError(f'Missing prediction columns {required-set(p.columns)}')
    if p.film_id.duplicated().any() or p.film_id.isna().any():
        raise ValueError('Prediction film IDs missing or duplicated')
    if len(p)!=report['matched_validation_films'] or len(p)!=b['n_common_validation_films']:
        raise ValueError('Paired validation count mismatches in report, bootstrap, and predictions')
    official=clean_ids(read_table(repo_root/SPLITS_REL),'official splits')
    sc='split'
    if sc not in official:
        raise ValueError('Official splits file has no split column')
    splitmap=dict(zip(official.film_id.astype(str),official[sc].map(normalized_split)))
    if any(splitmap.get(str(fid))!='validation' for fid in p.film_id):
        raise ValueError('Nonvalidation or unknown film found in saved predictions')
    if not p.critic_score.between(0,100).all():
        raise ValueError('Observed critic scores outside valid 0–100 range')
    y=p.critic_score.to_numpy(float)
    expected={'training_mean':('predicted_mean','abs_err_mean'),
              'plot_description_tfidf_ridge':('predicted_plot','abs_err_plot'),
              'review_excerpt_tfidf_ridge':('predicted_review','abs_err_review')}
    for model,(pred_col,err_col) in expected.items():
        rows=m.loc[m.model==model]
        if len(rows)!=1:raise ValueError(f'Expected exactly one metric row for {model}')
        r=rows.iloc[0];pred=p[pred_col].to_numpy(float)
        recomputed={'mae':mean_absolute_error(y,pred),
                    'rmse':np.sqrt(mean_squared_error(y,pred)),
                    'r2':r2_score(y,pred)}
        for key,num in recomputed.items():
            if not np.isclose(num,float(r[key]),rtol=0,atol=1e-8):
                raise ValueError(f'{model}: {key} mismatch {num} vs {r[key]}')
        if not np.allclose(np.abs(y-pred),p[err_col],rtol=0,atol=1e-8):
            raise ValueError(f'{model} saved per-film error mismatch')
    delta=(p.abs_err_plot-p.abs_err_review).to_numpy(float)
    if not np.allclose(delta,p.paired_improvement_plot_minus_review,atol=1e-8,rtol=0):
        raise ValueError('Paired film-by-film improvements do not match saved errors')
    if not np.isclose(delta.mean(),b['point_improvement_points'],atol=1e-8,rtol=0):
        raise ValueError('Paired mean advantage disagrees with saved bootstrap summary')
    results={'status':'PASS_INDEPENDENT_OUTPUT_AUDIT',
             'validation_films':int(len(p)),
             'ids_all_in_official_validation':True,
             'per_film_absolute_errors_reconciled':True,
             'validation_model_metrics_reconciled':True,
             'paired_improvement_reconciled':True,
             'final_test_predictions':0}
    (output/'verification_summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root',required=True,type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--allow-quick',action='store_true')
    a=ap.parse_args()
    repo=a.repo_root.expanduser().resolve()
    folder=a.output or repo/'reports'/'chapter2'/('matched_review_vs_plot_tfidf_v01_QUICK' if a.allow_quick else 'matched_review_vs_plot_tfidf_v01')
    result=verify(repo,folder,a.allow_quick)
    print(json.dumps(result,indent=2))
