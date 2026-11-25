#!/usr/bin/env python3
"""DMC Chapter 3.5 v0.1: audit and descriptive robustness of frozen Chapter 3.4.

No forecasts, causal statements, new outcome selection, or final-test scoring.
Uses the original Chapter 3.4 feature encoder unchanged and fixed full-corpus
spline knots for comparable subsets; regression estimates are exploratory.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

EXPECTED_SHA='d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2'
TARGETS=('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap')
REQUIRED=('chapter34_run_audit.json','chapter34_spline_model_comparisons.csv',
          'chapter34_spline_fold_stability.csv','chapter34_quantile_fit_audit.csv',
          'chapter34_conditional_quantile_coefficients.csv','chapter34_tree_permutation_dependence.csv')


def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def load_phase34(script):
    p=Path(script)
    if not p.is_file():raise FileNotFoundError('Missing frozen Chapter 3.4 script: '+str(p))
    spec=importlib.util.spec_from_file_location('dmc_chapter34_frozen_v01',str(p))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('validate','design','build_spline_basis'):
        if not hasattr(module,name):raise ValueError('Frozen script lacks '+name)
    return module


def validate_source(frame,original,results,strict=True):
    """Return canonical frame, original design and frozen report. Fail on mismatch."""
    report=json.loads((Path(results)/'chapter34_run_audit.json').read_text(encoding='utf8'))
    if report.get('status')!='PASS_CH34_DESCRIPTIVE_NONLINEAR':raise ValueError('Chapter3.4 source not passed')
    if strict and report.get('canonical_films')!=13180:raise ValueError('Unexpected film count')
    if set(report.get('input_targets',[]))!=set(TARGETS):raise ValueError('Target list mismatch')
    f=original.validate(frame,expected_n=len(frame))
    if len(f)!=report['canonical_films']:raise ValueError('Film counts mismatch')
    genres=report['genre_features']
    b,refs,groups=original.design(f,genres,reference=report['reference_categories'])
    if list(b.columns)!=report['model_features']:raise ValueError('Frozen design column mismatch')
    if refs!=report['reference_categories']:raise ValueError('Frozen category reference mismatch')
    if np.linalg.matrix_rank(b.to_numpy())!=b.shape[1]:raise ValueError('Rank deficient baseline design')
    return f,b,report


def model_sensitivities(f,b,original,baseline,minimum_subset=300):
    """Use one full-data knot basis; no information leakage or predictive scoring."""
    bs,info=original.build_spline_basis(f)
    x=pd.concat([b.drop(columns=['release_year_per_decade']),bs],axis=1)
    masks={
        'full_1970_2023': np.ones(len(f),dtype=bool),
        'exclude_1970s': f.release_year.to_numpy()>=1980,
        'exclude_2019_2023': f.release_year.to_numpy()<=2018,
        'trim_both_ends_1980_2018': (f.release_year.to_numpy()>=1980)&(f.release_year.to_numpy()<=2018),
        'through_2014':f.release_year.to_numpy()<=2014,
    }
    out=[]
    for label,mask in masks.items():
        ids=np.flatnonzero(mask)
        if len(ids)<minimum_subset:continue
        if np.linalg.matrix_rank(b.iloc[ids].to_numpy())!=b.shape[1] or np.linalg.matrix_rank(x.iloc[ids].to_numpy())!=x.shape[1]:
            if label=='full_1970_2023': raise ValueError('Full-corpus design unexpectedly rank deficient')
            for target in TARGETS:
                out.append(dict(subset=label,target=target,n=len(ids),
                                linear_r2=np.nan,spline_r2=np.nan,delta_r2=np.nan,
                                delta_aic_linear_minus_spline=np.nan,
                                status='SKIPPED_RANK_DEFICIENT',
                                fixed_full_corpus_spline_knots=True,not_prospective_validation=True))
            continue
        for target in TARGETS:
            yy=f[target].iloc[ids].to_numpy(dtype=float)
            fl=sm.OLS(yy,b.iloc[ids].to_numpy()).fit()
            fs=sm.OLS(yy,x.iloc[ids].to_numpy()).fit()
            out.append(dict(subset=label,target=target,n=len(ids),
                linear_r2=float(fl.rsquared),spline_r2=float(fs.rsquared),
                delta_r2=float(fs.rsquared-fl.rsquared),
                delta_aic_linear_minus_spline=float(fl.aic-fs.aic),
                status='FITTED',fixed_full_corpus_spline_knots=True,not_prospective_validation=True))
    d=pd.DataFrame(out)
    if d.empty:raise ValueError('No evaluable subset')
    full=d[d.subset=='full_1970_2023'].set_index('target')
    orig=baseline.set_index('target')
    for t in TARGETS:
        if t not in full.index or t not in orig.index:raise ValueError('Missing target '+t)
        for c in ('linear_r2','spline_r2','delta_aic_linear_minus_spline'):
            if not np.isclose(float(full.loc[t,c]),float(orig.loc[t,c]),atol=2e-5,rtol=0):
                raise ValueError(f'Historical spline parity fail: {t}/{c}: {full.loc[t,c]} vs {orig.loc[t,c]}')
    return d


def kfold_stability(resultdir):
    x=pd.read_csv(Path(resultdir)/'chapter34_spline_fold_stability.csv')
    need={'target','fold','delta_2020_minus_1980','standardized_1980','standardized_2000','standardized_2020'}
    if not need.issubset(x):raise ValueError('Missing original Kfold columns')
    rows=[]
    for t,g in x.groupby('target'):
        a=g['delta_2020_minus_1980'].to_numpy(dtype=float)
        if len(g)!=5 or not np.isfinite(a).all():raise ValueError(f'Unexpected fold records for {t}')
        rows.append(dict(target=t,folds=len(g),delta_2020_minus_1980_median=float(np.median(a)),
                         min_delta=float(np.min(a)),max_delta=float(np.max(a)),
                         unanimous_direction=bool((a>0).all() or (a<0).all()),
                         interpretation='leave-one-fold-out descriptive fitted trend; no prospective validation'))
    return pd.DataFrame(rows)


def quantile_heterogeneity(resultdir):
    r=Path(resultdir)
    qa=pd.read_csv(r/'chapter34_quantile_fit_audit.csv')
    if len(qa)!=12 or not qa.status.eq('CONVERGED').all():raise ValueError('Quantile convergence verification failed')
    qc=pd.read_csv(r/'chapter34_conditional_quantile_coefficients.csv')
    for key,grp in qc.groupby(['target','feature']):
        if set(np.round(grp['quantile'],3))!={0.1,0.5,0.9}:raise ValueError('Quantile coefficient coverage incomplete '+str(key))
        if not np.isfinite(grp['estimate'].to_numpy(dtype=float)).all():raise ValueError('Nonfinite coefficient')
    keep=['release_year_per_decade','genre_documentary','genre_drama','genre_horror','genre_action',
          'mpa_rating_group::PG','mpa_rating_group::PG-13','mpa_rating_group::R',
          'tmdb_release_pattern::limited_and_theatrical','tmdb_release_pattern::limited_only']
    rows=[]
    for (t,feature),g in qc[qc.feature.isin(keep)].groupby(['target','feature']):
        s=g.set_index('quantile').estimate
        rows.append(dict(target=t,feature=feature,q10=float(s.loc[.1]),q50=float(s.loc[.5]),q90=float(s.loc[.9]),
                         q90_minus_q10=float(s.loc[.9]-s.loc[.1]),
                         interpretation='descriptive coefficient differences; no bootstrap/interaction inference'))
    return pd.DataFrame(rows)


def permutation_consensus(resultdir,k=5):
    x=pd.read_csv(Path(resultdir)/'chapter34_tree_permutation_dependence.csv')
    req={'target','method','feature_group','importance_delta_mse','repeats','inspected_films'}
    if not req.issubset(x):raise ValueError('Missing tree-dependence columns')
    if set(x.method.unique())!={'hgb','random_forest'}:raise ValueError('Expected both tree families')
    ranks=[]; summary=[]
    for t in TARGETS:
        groups={}
        for method in ('hgb','random_forest'):
            g=x[(x.target==t)&(x.method==method)].sort_values('importance_delta_mse',ascending=False)
            if len(g)<k:raise ValueError('Insufficient tree feature groups')
            groups[method]=set(g.head(k).feature_group)
            for i,v in enumerate(g.itertuples(index=False),1):
                ranks.append(dict(target=t,method=method,rank=i,feature_group=v.feature_group,
                                 in_sample_delta_mse=float(v.importance_delta_mse),
                                 permutation_repeats=int(v.repeats),inspected_films=int(v.inspected_films)))
        a,b=groups['hgb'],groups['random_forest']
        summary.append(dict(target=t,top_k=k,overlap_n=len(a&b),jaccard=float(len(a&b)/len(a|b)),
                            overlapping_groups='; '.join(sorted(a&b)),
                            interpretation='ranking agreement only; 2 repeats and in-sample, not inferential'))
    return pd.DataFrame(summary),pd.DataFrame(ranks)


def report_text(summary,subset,fold,tree):
    out=['DMC CHAPTER 3.5 v0.1 — NONLINEAR / DISTRIBUTIONAL ROBUSTNESS','='*72,
         'STATUS: '+summary['status'],f"Canonical films: {summary['canonical_films']:,}; 4 targets",
         'Unchanged Chapter 3.4 design and source SHA-256 verified.' if summary.get('source_parity_verified') else 'Source verification incomplete.',
         'ALL RESULTS EXPLORATORY; NO CAUSAL OR PROSPECTIVE MODEL CLAIMS.',
         '', 'RESTRICTION SENSITIVITY (spline minus linear in-sample R2):']
    for t in TARGETS:
        g=subset[subset.target==t]
        b=g[g.subset=='full_1970_2023'].iloc[0]
        other=g[(g.subset!='full_1970_2023')&(g.status=='FITTED')]
        skipped=int(((g.subset!='full_1970_2023')&(g.status!='FITTED')).sum())
        lines=f"{t}: full delta R2={b.delta_r2:+.5f}; AIC advantage={b.delta_aic_linear_minus_spline:+.2f}; "
        lines+=f"restricted positive delta R2={int((other.delta_r2>0).sum())}/{len(other)}; "
        lines+=f"restricted AIC advantage positive={int((other.delta_aic_linear_minus_spline>0).sum())}/{len(other)}; skipped={skipped}"
        out.append(lines)
    out+=['','YEAR-TREND FIVE-FOLD DESCRIPTIVE STABILITY:']
    for v in fold.itertuples(index=False):
        out.append(f'{v.target}: 2020−1980 {v.delta_2020_minus_1980_median:+.3f} median ({v.min_delta:+.3f} to {v.max_delta:+.3f}); unanimous sign={v.unanimous_direction}')
    out+=['','HGB/RANDOM FOREST GROUP PERMUTATION TOP-FIVE OVERLAP:']
    for v in tree.itertuples(index=False):out.append(f'{v.target}: {v.overlap_n}/5 — {v.overlapping_groups}')
    out+=['','LIMITATIONS:','- Multiple earlier exploratory analyses; sensitivity agreement is not confirmatory replication.',
          '- Original 3.4 permutations used only two in-sample repeats; ranking agreement is not independent evidence.',
          '- Release-year spline changes are not causal time effects; score snapshot and cohort selection persist.',
          '- Quantile coefficient differences lack cross-quantile inferential tests.',
          '- The four targets are algebraically related; do not treat results as four independent replications.',
          '- No new inferential evidence about creator-age vs professional experience was generated.']
    return '\n'.join(out)+'\n'


def run(frame,original,prior_dir,out,strict=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for fname in REQUIRED:
        if not (Path(prior_dir)/fname).is_file():raise FileNotFoundError('Required Phase3.4 file missing: '+fname)
    f,b,report=validate_source(frame,original,prior_dir,strict=strict)
    base=pd.read_csv(Path(prior_dir)/'chapter34_spline_model_comparisons.csv')
    subset=model_sensitivities(f,b,original,base,minimum_subset=min(300,len(f)//2))
    kfold=kfold_stability(prior_dir)
    quant=quantile_heterogeneity(prior_dir)
    agreement,ranks=permutation_consensus(prior_dir)
    results={
        'chapter35_subset_spline_comparisons.csv':subset,
        'chapter35_year_fold_stability.csv':kfold,
        'chapter35_quantile_coefficient_heterogeneity.csv':quant,
        'chapter35_tree_method_consensus.csv':agreement,
        'chapter35_tree_original_ranks.csv':ranks,
    }
    for fname,df in results.items():df.to_csv(out/fname,index=False)
    state=dict(status='PASS_CH35_ROBUSTNESS_WITH_LIMITATIONS',canonical_films=len(f),
        source_parity_verified=True, phase34_input_sha256=report.get('input_sha256'),
        subset_models=int(len(subset)*2),quantile_source_converged=12,
        reviewed_tree_methods=8,original_tree_permutation_repeats=2,
        no_new_tree_models=True,no_new_quantile_fits=True,no_prospective_evaluation=True,
        descriptive_not_causal=True,
        note='Reuses frozen Chapter3.4 design, comparison outputs, and original model reliance. No claims of statistically significant cross-quantile differences.')
    (out/'chapter35_run_audit.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    (out/'chapter35_summary.txt').write_text(report_text(state,subset,kfold,agreement),encoding='utf-8')
    return state


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--phase34-dir',required=True,type=Path)
    ap.add_argument('--phase34-script',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    for p in (args.input,args.phase34_dir):
        if not p.exists():ap.error('Missing path: '+str(p))
    got=sha256(args.input)
    if got!=EXPECTED_SHA:raise SystemExit(f'STOP: canonical master hash mismatch: {got}')
    prior_json=json.loads((args.phase34_dir/'chapter34_run_audit.json').read_text(encoding='utf8'))
    if prior_json.get('input_sha256')!=got:
        raise SystemExit('STOP: Phase 3.4 run audit canonical master hash does not match input.')
    original=load_phase34(args.phase34_script)
    frame=pd.read_parquet(args.input)
    state=run(frame,original,args.phase34_dir,args.output,strict=True)
    print('STATUS:',state['status'])
    print('Subset models (linear+spline):',state['subset_models'])
    print('Outputs:',args.output)
    print('NOTE: Historical author/career coefficient source-review remains separate and open.')

if __name__=='__main__':main()
