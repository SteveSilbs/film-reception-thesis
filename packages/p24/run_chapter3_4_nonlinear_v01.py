#!/usr/bin/env python3
"""DMC Chapter 3.4 v0.1: full-corpus descriptive nonlinear and distributional analysis.

Observation unit: film. All outcomes are observed Rotten Tomatoes scores.
Strictly NO forecasting claims, no usage of target-derived explanatory features,
no train/test final-set scoring. Random splits are used only for *coefficient/trend
stability*, and fitted tree dependence is in-sample descriptive only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from statsmodels.tools.sm_exceptions import IterationLimitWarning, ConvergenceWarning

EXPECTED_SHA = 'd8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2'
EXPECTED_N = 13180
TARGETS = ('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap')
SEED = 2026
RESEARCH_LIMITATIONS = (
    'Observed April-2023-like Rotten Tomatoes snapshot; historical sample selection and retroactive updates can confound temporal patterns.',
    'Film-genre flags are overlapping, and adjusted coefficients are noncausal.',
    'A standardized year curve holds the *observed mix* of other film characteristics fixed; it is not a causal time effect.',
    'Quantile regression estimates conditional quantiles; raw and adjusted quantiles need not coincide.',
    'K-fold here checks stability of descriptive fitted relationships, not prospective predictive accuracy.',
    'Tree permutation importance is *in-sample fitted-model reliance*, not an unbiased estimate of explanatory importance or statistical significance.',
    'Signed Gap and Absolute Gap are derived from critic/audience scores and are not independent outcomes.',
)

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''): h.update(buf)
    return h.hexdigest()

def validate(df, expected_n=EXPECTED_N):
    if len(df) != expected_n:
        raise ValueError(f'Expected {expected_n} films; got {len(df)}')
    for c in ['film_id','critic_score','audience_score','release_year']:
        if c not in df: raise ValueError(f'Missing required canonical column: {c}')
    f = df.copy().reset_index(drop=True)
    ident = f['film_id'].astype('string')
    if ident.isna().any() or ident.str.strip().eq('').any() or ident.duplicated().any():
        raise ValueError('film_id must be unique and nonempty')
    for t in ['critic_score','audience_score']:
        f[t] = pd.to_numeric(f[t],errors='coerce')
        if f[t].isna().any() or not np.isfinite(f[t]).all() or not f[t].between(0,100).all():
            raise ValueError(f'Invalid score column: {t}')
    year=pd.to_numeric(f['release_year'],errors='coerce')
    if year.isna().any() or not year.between(1970,2023).all():
        raise ValueError('Invalid canonical release years: expected 1970-2023')
    f['release_year'] = year.astype(float)
    gap=f['audience_score'] - f['critic_score']
    for c,truth in [('score_gap',gap),('signed_gap',gap),('signed_gap_audience_minus_critic',gap),('absolute_gap',gap.abs())]:
        if c in f and not np.allclose(pd.to_numeric(f[c],errors='coerce'),truth,rtol=0,atol=1e-6,equal_nan=False):
            raise ValueError(f'Existing {c} inconsistent with component scores')
    f['signed_gap_audience_minus_critic']=gap
    f['absolute_gap']=gap.abs()
    return f

def get_genres(f, min_n=80, max_genres=20):
    usable=[]
    for c in f.columns:
        if not c.startswith('genre_') or c.startswith('genre_literal_') or c in ('genre_count','genre_multimembership'):
            continue
        v=pd.to_numeric(f[c],errors='coerce')
        vset=set(v.dropna().unique().tolist())
        if vset and vset.issubset({0,1}):
            count=int((v==1).sum())
            if count>=min_n and (len(f)-int(v.eq(0).sum()))<=len(f)-min_n and int(v.eq(0).sum())>=min_n:
                usable.append((c,count))
    return [c for c,_ in sorted(usable,key=lambda z:(-z[1],z[0]))[:max_genres]]

def design(f, genre_cols, reference=None):
    """Numerical reference-fixed film-level design, never using any outcome or IDs."""
    b=pd.DataFrame(index=f.index)
    b['const']=1.0
    b['release_year_per_decade']=(f['release_year'].astype(float)-2000)/10.0
    refs={}; grouping={}
    for c in ('mpa_rating_group','tmdb_release_pattern'):
        if c not in f: continue
        v=f[c].astype('string').fillna('<missing>').str.strip().replace('', '<missing>')
        if reference and c in reference:
            levels=list(reference[c]['levels']); ref=reference[c]['reference']
        else:
            n=v.value_counts(); core=n[n>=50].index.astype(str).tolist()
            if '<missing>' not in core and (v=='<missing>').any(): core.append('<missing>')
            if not core: continue
            ref=sorted(core,key=lambda s:(-int(n.get(s,0)),s))[0]
            levels=[ref]+sorted(x for x in core if x!=ref)
            if (v.isin(levels)==False).any(): levels += ['<OTHER>']
        vals=v.where(v.isin(levels),'<OTHER>')
        for lvl in levels:
            if lvl == ref: continue
            name=f'{c}::{lvl}'
            b[name]=(vals==lvl).astype(float)
        refs[c]={'levels':levels,'reference':ref}
        grouping[c]=[k for k in b if k.startswith(c+'::')]
    for c in genre_cols:
        if c not in f: raise ValueError('Frozen genre missing '+c)
        vv=pd.to_numeric(f[c],errors='coerce')
        b[c]=vv.fillna(0).clip(0,1).astype(float)
        if vv.isna().any(): b[c+'__missing']=vv.isna().astype(float)
        grouping[c]=[c]+([c+'__missing'] if c+'__missing' in b else [])
    grouping['release_year']=['release_year_per_decade']
    prohibited=set(TARGETS)|{'score_gap','signed_gap','tomatoMeter','audienceScore'}
    if any(k in prohibited or 'literal_' in k for k in b.columns):
        raise AssertionError('Outcome/provenance feature leakage')
    return b,refs,grouping

def build_spline_basis(f):
    formula='0 + bs(release_year, df=5, degree=3, include_intercept=False)'
    b=patsy.dmatrix(formula, f[['release_year']],return_type='dataframe')
    if b.shape[1]!=5: raise AssertionError('Expected 5 spline components')
    b.columns=[f'year_spline_{i+1}' for i in range(b.shape[1])]
    return b,b.design_info

def spline_year_basis(info,year):
    out=patsy.build_design_matrices([info], {'release_year':[float(year)]})[0]
    return np.asarray(out,dtype=float).ravel()

def spline_models(f, base, fold_count=5, seed=SEED):
    spline,info=build_spline_basis(f)
    cols=list(spline.columns)
    X=pd.concat([base.drop(columns='release_year_per_decade'),spline],axis=1)
    Xlin=base.copy()
    if np.linalg.matrix_rank(X.to_numpy())<X.shape[1]:
        raise ValueError('Spline design rank deficient; review redundant genre and category flags')
    curve_years=list(range(1975,2021,5))
    curves=[]; summary=[]; stability=[]
    for target in TARGETS:
        y=f[target].to_numpy(dtype=float)
        fit=sm.OLS(y,X).fit(cov_type='HC3')
        linear=sm.OLS(y,Xlin).fit(cov_type='HC3')
        for year in curve_years:
            xx=X.mean(axis=0).to_numpy(dtype=float)
            for j,val in enumerate(spline_year_basis(info,year)):
                xx[X.columns.get_loc(cols[j])]=val
            yp=float(xx@fit.params.to_numpy())
            var=float(xx@fit.cov_params().to_numpy()@xx)
            se=np.sqrt(max(var,0))
            curves.append(dict(target=target,year=year,standardized_mean=yp,hc3_95_low=yp-1.96*se,hc3_95_high=yp+1.96*se))
        summary.append(dict(target=target,n=len(f),linear_r2=float(linear.rsquared),spline_r2=float(fit.rsquared),linear_aic=float(linear.aic),spline_aic=float(fit.aic),delta_aic_linear_minus_spline=float(linear.aic-fit.aic),spline_params=5,baseline_terms=X.shape[1]-5,interpretation='in-sample adjusted descriptive trend; not a causal time effect'))
        # Subset-fit sensitivity: hold-out fold observations never used for predictive scoring.
        # Using the complete master basis yields common fixed knots for comparable curves.
        kf=KFold(n_splits=fold_count,shuffle=True,random_state=seed)
        for k,(tr,unused) in enumerate(kf.split(X),start=1):
            m=sm.OLS(y[tr],X.iloc[tr]).fit()
            vals={}
            for year in (1980,2000,2020):
                xx=X.mean(axis=0).to_numpy(dtype=float)
                for j,v in enumerate(spline_year_basis(info,year)):
                    xx[X.columns.get_loc(cols[j])]=v
                vals[year]=float(xx @ m.params.to_numpy())
            stability.append(dict(target=target,fold=k,training_films=len(tr),standardized_1980=vals[1980],standardized_2000=vals[2000],standardized_2020=vals[2020],delta_2020_minus_1980=vals[2020]-vals[1980]))
    return pd.DataFrame(curves),pd.DataFrame(summary),pd.DataFrame(stability)

def quantile_models(f,base,max_iter=800):
    rows=[]; audit=[]
    # Outcome-blind basis shared across conditional quantile fits.
    X=base.to_numpy(dtype=float)
    if np.linalg.matrix_rank(X)<X.shape[1]:
        raise ValueError('Linear design rank deficient for conditional quantile models')
    for target in TARGETS:
        y=f[target].to_numpy(dtype=float)
        for q in (0.1,0.5,0.9):
            with warnings.catch_warnings(record=True) as warn:
                warnings.simplefilter('always',IterationLimitWarning)
                warnings.simplefilter('always',ConvergenceWarning)
                fit=sm.QuantReg(y,X).fit(q=q,max_iter=max_iter,p_tol=1e-5)
            problem=[str(w.message) for w in warn if issubclass(w.category,(IterationLimitWarning,ConvergenceWarning))]
            iters=int(getattr(fit,'iterations',max_iter))
            status='CONVERGENCE_WARNING' if problem or iters>=max_iter else 'CONVERGED'
            audit.append(dict(target=target,quantile=q,n=len(f),iterations=iters,max_iterations=max_iter,status=status,warnings=' | '.join(problem),input_design_terms=X.shape[1]))
            params=np.asarray(fit.params)
            # Coefficient standard errors are model-based; emphasize exploratory/noncausal status.
            se=np.asarray(fit.bse)
            for i,col in enumerate(base.columns):
                rows.append(dict(target=target,quantile=q,feature=col,estimate=float(params[i]),se=float(se[i]),status=status,meaning='conditional quantile association; noncausal'))
    return pd.DataFrame(rows),pd.DataFrame(audit)

def permutation_groups(model,X,y,groups,seed=SEED,subsample=1800,reps=2):
    rng=np.random.default_rng(seed)
    idx=np.sort(rng.choice(len(X),size=min(len(X),subsample),replace=False))
    xs=X.iloc[idx].copy(); yy=np.asarray(y)[idx]
    baseline=float(np.mean((model.predict(xs)-yy)**2))
    out=[]
    for name,cols in groups.items():
        if not cols: continue
        increases=[]
        for r in range(reps):
            perm=rng.permutation(len(xs)); hacked=xs.copy()
            hacked.loc[:,cols]=xs.loc[:,cols].to_numpy()[perm]
            err=float(np.mean((model.predict(hacked)-yy)**2))
            increases.append(err-baseline)
        out.append(dict(feature_group=name,importance_delta_mse=float(np.mean(increases)),permutation_sd=float(np.std(increases,ddof=1)) if reps>1 else np.nan,reference_mse=baseline,inspected_films=len(xs),repeats=reps,interpretation='in-sample fitted-model dependence; not significance'))
    return out

def trees(f,base,groups,rf_trees=100,seed=SEED,perm_n=1800):
    results=[];fits=[]
    X=base.drop(columns='const')
    # Limit grouped permutation to semantically meaningful, predeclared groups.
    nkeys=['release_year','mpa_rating_group','tmdb_release_pattern']
    genre_groups=[g for g in groups if g.startswith('genre_')]
    nkeys+=genre_groups[:10]
    selected={name:[c for c in groups.get(name,[]) if c in X] for name in nkeys}
    selected={k:v for k,v in selected.items() if v}
    for target in TARGETS:
        y=f[target].to_numpy(dtype=float)
        methods={
           'hgb':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10,learning_rate=.06,random_state=seed),
           'random_forest':RandomForestRegressor(n_estimators=rf_trees,min_samples_leaf=30,max_features=.8,n_jobs=-1,random_state=seed),
        }
        for name,model in methods.items():
            model.fit(X,y)
            yhat=model.predict(X)
            fits.append(dict(target=target,method=name,n=len(f),fitted_in_sample_mse=float(np.mean((y-yhat)**2)),fitted_in_sample_r2=float(1-np.sum((y-yhat)**2)/np.sum((y-np.mean(y))**2)),reporting='DESCRIPTIVE IN-SAMPLE FIT ONLY; NO PREDICTIVE VALIDATION'))
            for item in permutation_groups(model,X,y,selected,seed=seed,subsample=perm_n,reps=2):
                results.append(dict(target=target,method=name,**item))
    return pd.DataFrame(results),pd.DataFrame(fits)

def plot_curves(curves,out):
    paths=[]
    for t,g in curves.groupby('target',sort=False):
        fig,ax=plt.subplots(figsize=(8,4.8))
        ax.plot(g['year'],g['standardized_mean'],linewidth=2)
        ax.fill_between(g['year'].to_numpy(),g['hc3_95_low'].to_numpy(),g['hc3_95_high'].to_numpy(),alpha=.18)
        ax.set_xlabel('Theatrical release year')
        ax.set_ylabel('Adjusted standardized score')
        ax.set_title(t.replace('_',' ')+' — descriptive spline profile')
        ax.grid(alpha=.2)
        fig.tight_layout()
        p=out/f'figure_spline_{t}.png';fig.savefig(p,dpi=160);plt.close(fig);paths.append(p)
    return paths

def run(df,out,folds=5,quantile_max_iter=800,rf_trees=100,permutation_sample=1800,skip_trees=False,skip_quantiles=False,genre_min_n=80,genre_cap=20):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    f=validate(df,expected_n=len(df))  # Caller CLI validates immutable cohort count/hash.
    genres=get_genres(f,genre_min_n,genre_cap)
    base,reference,groups=design(f,genres)
    report={
      'status':'PASS_CH34_DESCRIPTIVE_NONLINEAR' , 'canonical_films':len(f),
      'input_targets':list(TARGETS),'genre_features':genres,
      'reference_categories':reference, 'model_features':list(base.columns),
      'spline_features':5, 'folds':folds,'quantiles':[.1,.5,.9],
      'outcome_leakage_features_used':0, 'causal_inference_claims':0,
      'limitations':list(RESEARCH_LIMITATIONS),
    }
    curves,summ,stability=spline_models(f,base,folds)
    curves.to_csv(out/'chapter34_spline_standardized_profiles.csv',index=False)
    summ.to_csv(out/'chapter34_spline_model_comparisons.csv',index=False)
    stability.to_csv(out/'chapter34_spline_fold_stability.csv',index=False)
    plot_curves(curves,out)
    uncond=[]
    for t in TARGETS:
        v=f[t].to_numpy(dtype=float)
        for q in (.05,.1,.25,.5,.75,.9,.95):
            uncond.append(dict(target=t,quantile=q,value=float(np.quantile(v,q)),n=len(v)))
    pd.DataFrame(uncond).to_csv(out/'chapter34_unconditional_quantiles.csv',index=False)
    if not skip_quantiles:
        quant,audit=quantile_models(f,base,quantile_max_iter)
        quant.to_csv(out/'chapter34_conditional_quantile_coefficients.csv',index=False)
        audit.to_csv(out/'chapter34_quantile_fit_audit.csv',index=False)
        report['quantile_fit_warnings']=int((audit.status!='CONVERGED').sum())
    else: report['quantiles_skipped']=True
    if not skip_trees:
        importance,trees_fit=trees(f,base,groups,rf_trees,SEED,permutation_sample)
        importance.to_csv(out/'chapter34_tree_permutation_dependence.csv',index=False)
        trees_fit.to_csv(out/'chapter34_tree_fit_audit.csv',index=False)
        report['tree_models']=int(len(trees_fit))
    else: report['trees_skipped']=True
    report['descriptive_spline_models']=len(summ)
    report['results_not_prospective_forecasts']=True
    (out/'chapter34_run_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'chapter34_summary.txt').open('w',encoding='utf-8') as fd:
        fd.write('DMC CHAPTER 3.4 — NONLINEAR & DISTRIBUTIONAL DESCRIPTIVE ANALYSIS v0.1\n')
        fd.write('STATUS: PASS_CH34_DESCRIPTIVE_NONLINEAR\n')
        fd.write(f'Canonical films: {len(f):,}; 4 targets; spline models: {len(summ)}\n')
        fd.write('No prospective model evaluation, no statistical or causal interpretation of tree importance.\n')
        fd.write('Spline results (fitted in-sample):\n'+summ.round(4).to_string(index=False)+'\n\n')
        fd.write('Unconditional 90th percentiles:\n'+pd.DataFrame(uncond).query('quantile==0.9').round(3).to_string(index=False)+'\n\n')
        if 'quantile_fit_warnings' in report: fd.write('Conditional quantile fit warnings: '+str(report['quantile_fit_warnings'])+' (check audit CSV)\n')
        fd.write('Limitations:\n'+'\n'.join('- '+x for x in RESEARCH_LIMITATIONS)+'\n')
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--folds',type=int,default=5)
    ap.add_argument('--quantile-max-iter',type=int,default=800)
    ap.add_argument('--rf-trees',type=int,default=100)
    ap.add_argument('--permutation-sample',type=int,default=1800)
    ap.add_argument('--skip-tree',action='store_true')
    ap.add_argument('--skip-quantile',action='store_true')
    args=ap.parse_args()
    if not args.input.is_file(): ap.error('Input parquet not found: '+str(args.input))
    actual=file_hash(args.input)
    if actual!=EXPECTED_SHA:
        raise SystemExit('STOP: canonical master SHA-256 mismatch; do not proceed on changed film cohort. '+actual)
    frame=pd.read_parquet(args.input)
    frame=validate(frame,EXPECTED_N)
    if not 2<=args.folds<=10: ap.error('--folds must be between 2 and 10')
    if args.rf_trees<10: ap.error('--rf-trees must be >=10')
    result=run(frame,args.output,args.folds,args.quantile_max_iter,args.rf_trees,args.permutation_sample,args.skip_tree,args.skip_quantile)
    result['input_master']=str(args.input)
    result['input_sha256']=actual
    (args.output/'chapter34_run_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result['status'])
    print(f"Canonical films: {result['canonical_films']}; spline models: {result['descriptive_spline_models']}; tree models: {result.get('tree_models','skipped')}")
    print('Output:',args.output)
    if result.get('quantile_fit_warnings'): print('WARNING: Quantile fits flagged for convergence review:',result['quantile_fit_warnings'])

if __name__=='__main__': main()
