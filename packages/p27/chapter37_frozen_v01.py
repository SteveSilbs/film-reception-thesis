#!/usr/bin/env python3
"""Chapter 3.7 v0.1: selected, exploratory cross-quantile pairs-bootstrap comparisons.

The 2 contrasts were nominated in earlier Chapter 3.6. Those nominations were
made after looking at the data, so p-values CANNOT be confirmatory validation.

Unit of resampling is the film (one row per film). The SAME resampled film rows
are used for q10/q90 and both outcomes, retaining covariance between fits.
Unlike a smooth conditional density sandwich estimator, this method does not
assume observed RT scores are continuous; they are discrete/rounded.

This script NEVER changes original master, Phase 3.4, or Phase 3.6 files.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mstats
from sklearn.linear_model import QuantileRegressor

import chapter34_frozen_v01 as legacy

SCRIPT_SHA = '774be5ee6c7c31c4688fcb424cef7b7a3f56c22482441b33561a84460e767c12'
EXPECTED_SHA = legacy.EXPECTED_SHA
EXPECTED_N = legacy.EXPECTED_N
SEED=2026
# Registered before phase 3.7 inference; nominated *after* exploratory q coefficients viewed.
HYPOTHESES=(
    dict(id='D01',target='critic_score',feature='genre_documentary',comparison='q90_minus_q10'),
    dict(id='G01',target='absolute_gap',feature='release_year_per_decade',comparison='q90_minus_q10'),
)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def file_inputs(master, prior):
    paths={
        'master':Path(master),
        'quantile_coeffs':Path(prior)/'chapter34_conditional_quantile_coefficients.csv',
        'quantile_fit_audit':Path(prior)/'chapter34_quantile_fit_audit.csv',
        'prior_run_audit':Path(prior)/'chapter34_run_audit.json',
    }
    for name,path in paths.items():
        if not path.is_file():raise FileNotFoundError(f'Missing {name}: {path}')
    return paths


def verify_source(paths, strict_master=True):
    if sha256(Path(legacy.__file__))!=SCRIPT_SHA:
        raise ValueError('Frozen Chapter 3.4 implementation SHA mismatch. Do not run a modified basis.')
    hashes={k:sha256(v) for k,v in paths.items()}
    if strict_master and hashes['master']!=EXPECTED_SHA:
        raise ValueError('STOP: immutable 13,180-film master SHA mismatch')
    audit=json.loads(paths['prior_run_audit'].read_text(encoding='utf-8'))
    if audit.get('input_sha256')!=hashes['master']:
        raise ValueError('Chapter 3.4 source audit does not match master SHA')
    if audit.get('canonical_films')!=(EXPECTED_N if strict_master else audit.get('canonical_films')):
        raise ValueError('Chapter 3.4 film count mismatch')
    if audit.get('outcome_leakage_features_used')!=0:
        raise ValueError('Chapter 3.4 leakage audit not clean')
    if audit.get('quantile_fit_warnings')!=0:
        raise ValueError('Source quantile models have convergence warnings')
    frame=pd.read_parquet(paths['master'])
    f=legacy.validate(frame,expected_n=EXPECTED_N if strict_master else len(frame))
    X,refs,groups=legacy.design(f,list(audit['genre_features']),reference=audit['reference_categories'])
    if list(X.columns)!=audit['model_features']:
        raise ValueError('Frozen Chapter 3.4 feature columns/order mismatch')
    if refs!=audit['reference_categories']:
        raise ValueError('Frozen Chapter 3.4 reference categories mismatch')
    if any(not np.isfinite(X[c].to_numpy(dtype=float)).all() for c in X):
        raise ValueError('Missing or nonfinite design fields')
    if np.linalg.matrix_rank(X.to_numpy(dtype=float))!=X.shape[1]:
        raise ValueError('Design is rank deficient')
    coeff=pd.read_csv(paths['quantile_coeffs']); fit=pd.read_csv(paths['quantile_fit_audit'])
    required={'target','quantile','feature','estimate'}
    if not required.issubset(coeff.columns):
        raise ValueError('Source quantile coefficient columns missing')
    if not {'target','quantile','status'}.issubset(fit.columns):
        raise ValueError('Source quantile audit columns missing')
    expected_keys={(item['target'],q) for item in HYPOTHESES for q in (.1,.9)}
    old=[]
    for target,q in sorted(expected_keys):
        g=coeff[(coeff['target']==target)&np.isclose(coeff['quantile'],q)]
        if len(g)!=len(X.columns) or g['feature'].duplicated().any() or set(g['feature'])!=set(X.columns):
            raise ValueError(f'Source coefficient terms missing or duplicated: {target}, q={q}')
        gf=fit[(fit['target']==target)&np.isclose(fit['quantile'],q)]
        if len(gf)!=1 or gf.iloc[0]['status']!='CONVERGED':
            raise ValueError(f'Source fit did not converge exactly once: {target} q={q}')
        for row in g.itertuples():
            if not np.isfinite(float(row.estimate)):
                raise ValueError('Nonfinite source quantile coefficient')
        old.append({'target':target,'quantile':q,'terms':len(g),'status':'CONVERGED'})
    return f,X,coeff,old,hashes,audit


def fit_quantile(X,y,q,weights=None):
    """Exact unpenalized Koenker-Bassett LP (HiGHS); intercept is in X already."""
    mask=np.ones(len(y),dtype=bool) if weights is None else np.asarray(weights)>0
    if np.sum(mask)<X.shape[1]*3:raise ValueError('Too few unique sampled films')
    x=np.asarray(X[mask],dtype=float); yy=np.asarray(y[mask],dtype=float)
    ww=None if weights is None else np.asarray(weights[mask],dtype=float)
    model=QuantileRegressor(quantile=q,alpha=0,solver='highs',fit_intercept=False)
    model.fit(x,yy,sample_weight=ww)
    b=np.asarray(model.coef_,dtype=float)
    if len(b)!=X.shape[1] or not np.all(np.isfinite(b)):
        raise ValueError('Non-finite or dimensionally incorrect quantile fit')
    return b


def fit_two_tests(f,X,weights=None):
    """Return one score-point q90-minus-q10 coefficient difference per hypothesis."""
    xx=X.to_numpy(dtype=float) if isinstance(X,pd.DataFrame) else np.asarray(X,dtype=float)
    names=list(X.columns) if isinstance(X,pd.DataFrame) else None
    if names is None:raise ValueError('X must retain exact labeled columns')
    estimates={}; parts={}
    for spec in HYPOTHESES:
        if spec['feature'] not in names:raise ValueError('Missing preselected feature: '+spec['feature'])
        y=f[spec['target']].to_numpy(dtype=float)
        beta10=fit_quantile(xx,y,.1,weights)
        beta90=fit_quantile(xx,y,.9,weights)
        j=names.index(spec['feature'])
        estimates[spec['id']]=float(beta90[j]-beta10[j])
        parts[spec['id']]={'q10':float(beta10[j]),'q90':float(beta90[j])}
    return estimates,parts


def historical_contrasts(coeff):
    vals={}
    for spec in HYPOTHESES:
        df=coeff[(coeff['target']==spec['target']) & (coeff['feature']==spec['feature'])]
        a=df[np.isclose(df['quantile'],.1)]
        b=df[np.isclose(df['quantile'],.9)]
        if len(a)!=1 or len(b)!=1:raise ValueError('Historical contrast missing')
        vals[spec['id']]={'q10':float(a.iloc[0]['estimate']),'q90':float(b.iloc[0]['estimate']),
                'delta':float(b.iloc[0]['estimate']-a.iloc[0]['estimate'])}
    return vals


def bootstrap_rep(f,X,rep,seed):
    n=len(f)
    rng=np.random.default_rng(seed+rep*99173)
    indices=rng.integers(0,n,size=n)
    counts=np.bincount(indices,minlength=n)
    effect,part=fit_two_tests(f,X,counts)
    return {'replicate':rep,'status':'OK',**{f'{k}_delta':v for k,v in effect.items()}}


def family_inference(observed,bootstrap,minimum=99):
    good=bootstrap[bootstrap['status']=='OK'].copy()
    if len(good)<minimum:
        raise ValueError(f'Only {len(good)} valid bootstrap replicates; minimum {minimum} for reporting')
    stats=[]
    for spec in HYPOTHESES:
        ID=spec['id']; b=good[f'{ID}_delta'].to_numpy(dtype=float)
        if not np.all(np.isfinite(b)):raise ValueError('Non-finite bootstrap estimates')
        delta=observed[ID]
        # Centered pairs bootstrap distribution approximates H0 distribution for delta=0.
        p=float((1+np.sum(np.abs(b-delta)>=abs(delta)))/(1+len(b)))
        limits=np.quantile(b,[.025,.975])
        wide=np.quantile(b,[.0125,.9875])  # Bonferroni 97.5% marginal intervals for 2 tests.
        stats.append(dict(hypothesis_id=ID,target=spec['target'],feature=spec['feature'],
                contrast='q90 coefficient - q10 coefficient',observed_delta=delta,
                bootstrap_se=float(b.std(ddof=1)),ci95_percentile_low=float(limits[0]),
                ci95_percentile_high=float(limits[1]),ci97p5_bonferroni_low=float(wide[0]),
                ci97p5_bonferroni_high=float(wide[1]),p_centered_bootstrap=p,
                bootstrap_successes=len(b),post_selection_exploratory=True))
    stats=sorted(stats,key=lambda x:x['p_centered_bootstrap'])
    # Holm's stepdown FWER adjustment for the TWO *selected* contrasts.
    m=len(stats); maxadj=0
    for i,item in enumerate(stats):
        maxadj=max(maxadj,min(1.,item['p_centered_bootstrap']*(m-i)))
        item['p_holm_two_selected']=maxadj
        item['holm_below_0p05']=bool(maxadj<.05)
    return pd.DataFrame(stats).sort_values('hypothesis_id').reset_index(drop=True)


def process(f,X,prior_coeff,out,reps=99,seed=SEED,allow_smoke=False,existing=None):
    if reps<99 and not allow_smoke:raise ValueError('At least 99 bootstrap replicates required')
    if reps>1000:raise ValueError('Limit to 1,000 replicates per release')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=historical_contrasts(prior_coeff)
    observed,parts=fit_two_tests(f,X)
    comparison=[]
    for spec in HYPOTHESES:
        ID=spec['id']
        discrepancy=observed[ID]-old[ID]['delta']
        comparison.append(dict(hypothesis_id=ID,target=spec['target'],feature=spec['feature'],
                source_ch34_q10=old[ID]['q10'],source_ch34_q90=old[ID]['q90'],
                source_ch34_delta=old[ID]['delta'],hiGHS_q10=parts[ID]['q10'],hiGHS_q90=parts[ID]['q90'],
                hiGHS_delta=observed[ID],estimator_delta_discrepancy=discrepancy,
                source_difference_review=bool(abs(discrepancy)>max(.5,abs(old[ID]['delta'])*.05))))
    parity=pd.DataFrame(comparison)
    parity.to_csv(out/'chapter37_estimator_parity.csv',index=False)
    records=[] if existing is None else existing.to_dict('records')
    by_rep={int(z['replicate']):z for z in records}
    for rep in range(1,reps+1):
        if rep in by_rep:continue
        try: row=bootstrap_rep(f,X,rep,seed)
        except Exception as e:
            row={'replicate':rep,'status':'FIT_ERROR','failure_reason':str(e)[:350]}
        by_rep[rep]=row
        # Checkpoint after every replicate: long runs can resume without recomputing fits.
        pd.DataFrame([by_rep[k] for k in sorted(by_rep)]).to_csv(out/'chapter37_bootstrap_replicates.csv',index=False)
        if rep%10==0:print(f'Completed {rep}/{reps} paired bootstrap draws; successful fits={sum(v.get("status")=="OK" for v in by_rep.values())}',flush=True)
    boot=pd.DataFrame([by_rep[k] for k in sorted(by_rep)])
    nsuccess=int((boot.status=='OK').sum())
    min_success=(max(5,math.ceil(reps*.95)) if not allow_smoke else max(3,math.ceil(reps*.75)))
    if nsuccess<min_success:
        raise ValueError(f'Bootstrap quality gate failed; success={nsuccess}, minimum={min_success}; review checkpoint and errors')
    results=family_inference(observed,boot,minimum=99 if not allow_smoke else 3)
    results['source_estimator_parity_review']=bool(parity.source_difference_review.any())
    if allow_smoke:results['status']='SYNTHETIC_SMOKE_ONLY'
    else:results['status']=np.where(results['source_estimator_parity_review'],'REVIEW_ESTIMATOR_DIFFERENCE','EXPLORATORY_BOOTSTRAP_INFERENCE')
    results.to_csv(out/'chapter37_two_preselected_quantile_tests.csv',index=False)
    return results,parity,boot


def run_cli(args):
    paths=file_inputs(args.input,args.phase34_dir)
    f,X,coeff,fit_audit,hashes,prior=verify_source(paths)
    output=Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError('Output directory already contains files; use a NEW directory or --resume')
    output.mkdir(parents=True,exist_ok=True)
    spec={
        'phase':'CH37_QUANTILE_BOOTSTRAP_V01','input_hashes':hashes,
        'frozen_script_sha256':SCRIPT_SHA,'bootstrap_reps':args.bootstrap_reps,'seed':args.seed,
        'hypotheses':list(HYPOTHESES),'solver':'sklearn QuantileRegressor alpha=0 HiGHS exact LP',
        'resample_unit':'film','status':'RUNNING',
    }
    path=output/'chapter37_run_spec.json'
    prev=None
    if args.resume:
        if not path.exists():raise FileNotFoundError('--resume requires existing chapter37_run_spec.json')
        prior_spec=json.loads(path.read_text(encoding='utf-8'))
        for k in ('input_hashes','frozen_script_sha256','bootstrap_reps','seed','hypotheses','solver','resample_unit'):
            if prior_spec.get(k)!=spec[k]:raise ValueError(f'Cannot resume: source/settings have changed: {k}')
        chk=output/'chapter37_bootstrap_replicates.csv'
        if not chk.exists():raise FileNotFoundError('--resume requires checkpoint CSV')
        prev=pd.read_csv(chk)
        if prev['replicate'].duplicated().any() or not set(prev['status']).issubset({'OK','FIT_ERROR'}):
            raise ValueError('Checkpoint malformed')
    else:path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    results,parity,boot=process(f,X,coeff,output,args.bootstrap_reps,args.seed,existing=prev)
    final='EXPLORATORY_SUCCESS_SOURCE_ESTIMATOR_REVIEW' if bool(parity.source_difference_review.any()) else 'PASS_EXPLORATORY_POST_SELECTION_BOOTSTRAP'
    spec['status']=final
    spec['bootstrap_successes']=int((boot.status=='OK').sum())
    spec['source_parity']=parity.to_dict('records')
    spec['limitations']=[
        'These hypotheses were selected after viewing the same data in Chapters 3.4-3.6: p values are exploratory, NOT confirmatory.',
        'Pairs bootstrap treats 13,180 observed films as exchangeable independent film rows; does not fix retrospective sample selection.',
        'RT scores are integer/discrete and bounded. Quantile regression may have nonunique coefficient solutions; inspect estimator parity.',
        'The original Phase 3.4 reference fit was statsmodels iterative QuantReg; this bootstrap uses exact LP HiGHS.',
        'Finite bootstrap Monte Carlo resolution: p-value cannot be below 1/(B+1).',
        'The two outcomes are algebraically related to other thesis outcomes; no causal interpretation is authorized.',
        'Bootstrap 95% percentile CIs and centered-bootstrap p-values are approximate, not prospective replication.',
        'The unrelated Phase 5L writer historical source discrepancy remains open.',
    ]
    path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    lines=[
        'DMC CHAPTER 3.7 — PAIRED FILM-LEVEL QUANTILE BOOTSTRAP v0.1',
        f'STATUS: {final}',
        'Observed films: '+str(len(f)),
        'HYPOTHESES WERE SELECTED AFTER PRIOR EXPLORATORY ANALYSES. NOT CONFIRMATORY.',
        f'Paired film-level resamples: {args.bootstrap_reps}; successful: {spec["bootstrap_successes"]}',
        'Family: two preselected q90-minus-q10 coefficient contrasts; Holm adjusted bootstrap p-values.',
        'All original Phase 3.4 and predictive/test artifacts unchanged.',
        '',
        results.round(5).to_string(index=False),
        '',
        'SOURCE ESTIMATOR PARITY:',parity.round(5).to_string(index=False),
        '',
        'Open issue: Chapter 3.3 original-vs-modern writer-stage estimand discrepancy remains unresolved.',
    ]
    (output/'chapter37_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (output/'chapter37_methods_notes.md').write_text(METHODS_NOTES,encoding='utf-8')
    print(final)
    print(results[['hypothesis_id','observed_delta','ci95_percentile_low','ci95_percentile_high','p_holm_two_selected','status']].round(4).to_string(index=False))
    print('Output:',output)

METHODS_NOTES='''# Chapter 3.7 v0.1 — Post-exploratory quantile-heterogeneity tests

## Selected hypotheses (before this step, not before looking at any data)

- D01: documentary coefficient in conditional Critic Score q90 minus q10.
- G01: release year per decade coefficient in conditional Absolute Gap q90 minus q10.

These two contrasts were recommended based on Chapters 3.4–3.6. Therefore, their
nominal uncertainty intervals and Holm-adjusted p-values are **post-selection
exploratory**, *not* pre-registered confirmatory evidence. No other candidate
contrasts are tested in this phase.

## Frozen specification and data guardrails

Chapter 3.4’s exact source script (SHA256 pinned) builds the same 13,180-film
covariate matrix and category references. All four response variables are checked
against their score definitions; only film release year, MPA, release pattern,
and eligible genuine genre binary indicators enter the quantile specification.
The score inputs and all prior output files are read-only.

## Estimator and uncertainty

The original Chapter 3.4 quantile fits came from statsmodels iterative QuantReg.
This phase refits the two selected outcomes at q10 and q90 using unpenalized
QuantileRegressor solved with SciPy's HiGHS linear program (a non-smoothed
check-loss objective). Comparisons with the original q10/q90 difference are
recorded explicitly. Discrepancies above the declared tolerance are flagged,
never silently labeled exact replication. Discrete outcomes can yield multiple
valid coefficient vectors; exact solver equality is not guaranteed.

For each b=1,...,B, draw 13,180 film indices with replacement; use the SAME
bootstrap frequency weights to refit q10/q90 for Critic Score and Absolute Gap.
Estimate the sampling distribution of the two differences from successful
draws. Report 95% percentile intervals and conservative Bonferroni 97.5%
individual intervals. Approximate two-sided bootstrap-centered tests use
p=(1 + #(|delta_b - delta_obs| >= |delta_obs|))/(B+1); apply Holm correction
across the **two selected** contrasts only. This method avoids relying on a
continuous conditional-density sandwich approximation for rounded score data.

A new row-level film bootstrap is not an external replication. The row-iid
assumption ignores common franchises, studios, correlated reviewer pools,
and historical sampling/selection. The percentile bootstrap and centered
p-values are approximate and finite-B Monte Carlo resolution is reported.
Bootstraps are checkpointed every replicate; --resume verifies source hashes
and settings. Only all-success or >=95% successful draws pass the quality gate.

## Interpretation

This phase tests the equality of two coefficients in a *conditional* quantile
model. A difference does NOT imply an individual film's score changes by this
amount, nor does it prove the documentary effect or a temporal trend is causal.
The four thesis outcomes are algebraically related, and repeated analytic
selection further limits p-value interpretation.
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--phase34-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--bootstrap-reps',type=int,default=99)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.bootstrap_reps<99: p.error('--bootstrap-reps must be >=99 for actual corpus')
    run_cli(args)

if __name__=='__main__': main()
