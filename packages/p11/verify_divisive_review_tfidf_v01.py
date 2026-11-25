#!/usr/bin/env python3
"""Read-only independent output reconciliation for DMC disagreement TF-IDF study.

Recomputes exported prediction errors, derived outcomes, film-specific
contributions, and rankings. It does NOT retrain vectorizers, independently
validate the film-review mapping, or establish causal effects.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS=('signed_gap','absolute_gap')


def calc_sha(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as r:
        for b in iter(lambda:r.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def require(cond,msg):
    if not cond: raise AssertionError(msg)


def eq(a,b,atol=1e-6):
    return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=atol,rtol=1e-6))


def check(output:Path) -> dict:
    s=json.loads((output/'analysis_summary.json').read_text(encoding='utf-8'))
    pred=pd.read_csv(output/'film_oof_predictions.csv')
    require(pred.film_id.notna().all() and pred.film_id.is_unique,'Duplicate film ID in predictions')
    require(len(pred)==s['eligible_films'],'Film population count mismatch')
    require(eq(pred['audience_score']-pred['critic_score'],pred['signed_gap']), 'Incorrect Signed Gap')
    require(eq(np.abs(pred['signed_gap']),pred['absolute_gap']), 'Incorrect Absolute Gap')
    for t in TARGETS:
        y=pred[t].to_numpy(float); p=pred[f'oof_{t}_pred'].to_numpy(float)
        require(np.isfinite(p).all(),'Missing/nonfinite OOF prediction: '+t)
        mae=float(np.mean(np.abs(y-p)))
        rmse=float(np.sqrt(np.mean((y-p)**2)))
        r2=float(1-np.sum((y-p)**2)/np.sum((y-np.mean(y))**2))
        expected=s['cv_performance'][t]['tfidf_ridge_oof']
        require(eq([mae,rmse,r2],[expected['mae'],expected['rmse'],expected['r2']]),
                'Out-of-fold metric mismatch: '+t)
    chosen=s['selected_film']
    row=pred[pred.film_id.astype(str)==str(chosen['film_id'])]
    require(len(row)==1,'Selected film is not in predictions')
    row=row.iloc[0]
    for field,csvfield in [('observed_signed_gap','signed_gap'),('observed_absolute_gap','absolute_gap'),
                           ('observed_critic_score','critic_score'),('observed_audience_score','audience_score')]:
        require(eq([chosen[field]],[row[csvfield]]), 'Selected film reported actual mismatch: '+field)
    require(chosen['was_excluded_from_local_training'] is True,'Local fit not certified out-of-fold')
    for t in TARGETS:
        local=pd.read_csv(output/f'film_all_{t}_contributions.csv')
        top=pd.read_csv(output/f'film_top10_{t}.csv')
        require(local.feature.is_unique, 'Duplicate local feature: '+t)
        require(eq(local.contribution_points,local.tfidf_value*local.ridge_coefficient),
                'Incorrect TF-IDF x coefficient product for '+t)
        require(eq(local.contribution_points.abs(),local.absolute_contribution_points),
                'Incorrect local absolute contribution values for '+t)
        info=chosen['local_predictions'][t]
        require(eq([float(local.contribution_points.sum())],[info['all_term_contributions_sum']]),
                'Local contribution total mismatch: '+t)
        require(eq([float(info['intercept'])+local.contribution_points.sum()],
                   [info['predicted']]),'Local prediction reconstruction mismatch: '+t)
        require(eq([float(info['predicted'])],[row[f'oof_{t}_pred']]),
                'Local prediction does not match exported held-out prediction: '+t)
        require(eq([float(top.contribution_points.sum())],[info['top10_contributions_sum']]),
                'Local top-10 subtotal mismatch: '+t)
        require(len(top)<=10,'More than 10 local top features: '+t)
        for f in top.feature:
            require(f in set(local.feature),'Top local feature absent from full contribution table')
        byfeature=local.set_index('feature')
        for term in top.itertuples():
            require(eq([term.contribution_points],[byfeature.loc[term.feature,'contribution_points']]),
                    f'Top local contribution changed: {term.feature!r}')
        if t=='absolute_gap':
            positives=local.loc[local.contribution_points>0]
            if not positives.empty:
                expected_top=positives.nlargest(10,'contribution_points')
                require((top.contribution_points>0).all(),'Positive absolute-gap features expected')
            else:
                expected_top=local.nlargest(10,'absolute_contribution_points')
            require(top.feature.tolist()==expected_top.feature.tolist(),
                    'Selected local absolute top-10 ranking mismatch')
        else:
            expected_top=local.nlargest(10,'absolute_contribution_points')
            require(top.feature.tolist()==expected_top.feature.tolist(),
                    'Selected local signed top-10 ranking mismatch')
    terms=pd.read_csv(output/'global_term_coefficients.csv')
    require(terms.feature.is_unique,'Duplicate global feature')
    support=int(s['configuration']['min_doc_freq_global_term'])
    conditions=[('global_top10_absolute_gap','absolute_gap_coefficient','positive'),
                ('global_top10_audience_favored','signed_gap_coefficient','positive'),
                ('global_top10_critic_favored','signed_gap_coefficient','negative')]
    for filename,coefficient,direction in conditions:
        top=pd.read_csv(output/(filename+'.csv'))
        cand=terms.loc[terms.film_document_frequency>=support]
        cand=cand.loc[cand[coefficient]>0] if direction=='positive' else cand.loc[cand[coefficient]<0]
        expected=(cand.sort_values(coefficient,ascending=(direction=='negative')).head(10))
        require(len(top)==len(expected) and top.feature.tolist()==expected.feature.tolist(),
                'Global top 10 mismatch: '+filename)
        require(eq(top[coefficient],expected[coefficient]),'Global coefficients mismatch: '+filename)
    for fn in ('01_corpus_top10_divisive_terms.png','02_corpus_top10_audience_favored_terms.png',
               '03_corpus_top10_critic_favored_terms.png','04_selected_film_absolute_gap_terms.png',
               '05_selected_film_signed_gap_terms.png','06_oof_gap_reconstruction.png'):
        p=output/fn
        require(p.is_file() and p.stat().st_size>1000,'Figure missing/empty: '+fn)
    for value in s.get('canonical_source_population',{}).get('source_files',{}).values():
        p=Path(value['path'])
        if p.exists(): require(calc_sha(p)==value['sha256'],'Source input SHA-256 changed: '+str(p))
    return {'status':'PASS_INDEPENDENT_SAVED_OUTPUT_AUDIT',
            'eligible_films_verified':len(pred),'prediction_rows_verified':len(pred)*2,
            'local_contribution_tables_verified':2,'global_top10_rankings_verified':3,
            'local_top10_rankings_verified':2,'figure_pngs_verified':6,
            'limits':'Saved-output verification only; no independent corpus/rematching or model refit'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    a=p.parse_args(argv)
    out=Path(a.output)
    try: result=check(out)
    except Exception as exc:
        print('FAIL_INDEPENDENT_SAVED_OUTPUT_AUDIT:',repr(exc))
        raise
    (out/'independent_verification_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('SUCCESS:',result['status'])

if __name__=='__main__':main()
