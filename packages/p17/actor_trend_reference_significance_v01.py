#!/usr/bin/env python3
"""DMC Chapter 3 v0.1: 5+ film actor mean slopes vs annual Critic Score references.

Estimands:
- Equal-weight mean of each actor's full-film OLS score slope (points/decade).
- Film-count-weighted OLS time trend of per-release-year mean/median CRITIC score.
- The two overlaid 10-year plots are *changes* from zero, never absolute RT scores.
- Actor-level exploratory tests plus shared-film and release-year exponential
  multiplier bootstraps to address common films and release-year shocks.

Not a causal age effect, population-representative survey, or forecast.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from average_actor_slopes_5plus import (
    actor_slopes_from_panel, validate_panel, validate_summary, cohort_and_stats,
    MASTER, BRIDGE, PANEL, SUMMARY, sha256, load_dataframe, resolve,
)
from career_v01_reference import build_panel

OUT_DEFAULT=Path('reports/chapter3/actor_trend_reference_significance_v01')
SCORES=('critic_score','audience_score')


def film_master_reference(master: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    d=master.copy()
    if any(c not in d for c in ('critic_score','audience_score','release_year')):
        raise ValueError('Canonical master must include critic_score, audience_score, release_year')
    idcol=next((c for c in ('film_id','imdb_id') if c in d.columns and d[c].notna().all()),None)
    if idcol is not None:
        keys=d[idcol].astype(str).str.strip()
        if keys.eq('').any() or keys.duplicated().any():
            raise ValueError(f'Master contains missing/duplicate {idcol} film identifiers')
        d['__film_id']=keys
    else:
        # Without an ID do not claim one-film-one-row parity in final report.
        raise ValueError('Canonical master must contain a unique nonempty film_id or imdb_id')
    d['critic_score']=pd.to_numeric(d['critic_score'],errors='coerce')
    d['audience_score']=pd.to_numeric(d['audience_score'],errors='coerce')
    d['release_year']=pd.to_numeric(d['release_year'],errors='coerce')
    if d[['critic_score','audience_score','release_year']].isna().any().any():
        raise ValueError('Master has missing critic/year values; do not silently change the population')
    if not (d.critic_score.between(0,100).all() and d.audience_score.between(0,100).all()):
        raise ValueError('Master scores outside 0..100')
    if not np.all(d.release_year.to_numpy()==np.floor(d.release_year.to_numpy())):
        raise ValueError('Noninteger release years in master')
    d['release_year']=d.release_year.astype(int)
    r=(d.groupby('release_year',sort=True).agg(
         n_films=('critic_score','size'),
         critic_mean=('critic_score','mean'),
         critic_median=('critic_score','median'),
         critic_std=('critic_score','std'),
         audience_mean=('audience_score','mean'),audience_median=('audience_score','median')).reset_index())
    return d[['__film_id','release_year','critic_score','audience_score']].copy(),r


def wls_slope(x: np.ndarray,y: np.ndarray,w: np.ndarray|None=None) -> float:
    x=np.asarray(x,float);y=np.asarray(y,float)
    w=np.ones(len(x)) if w is None else np.asarray(w,float)
    good=np.isfinite(x)&np.isfinite(y)&np.isfinite(w)&(w>0)
    x=x[good];y=y[good];w=w[good]
    if len(x)<3 or x.max()==x.min():
        raise ValueError('Insufficient distinct valid release years for slope')
    xc=np.average(x,weights=w);yc=np.average(y,weights=w)
    den=np.dot(w,(x-xc)**2)
    if den<=1e-12: raise ValueError('Zero weighted time variance')
    return float(10*np.dot(w,(x-xc)*(y-yc))/den)


def annual_hac(years:np.ndarray,y:np.ndarray,counts:np.ndarray,lags:int=3)->dict:
    """WLS annual trend with Bartlett Newey-West HAC years (descriptive approximate SE)."""
    years=np.asarray(years,float);y=np.asarray(y,float);w=np.asarray(counts,float)
    t=years-np.average(years,weights=w)
    X=np.column_stack((np.ones(len(t)),t))
    A=X.T@(w[:,None]*X)
    inv=np.linalg.inv(A)
    beta=inv@(X.T@(w*y))
    err=y-X@beta
    g=X*(w*err)[:,None]
    Omega=g.T@g
    for lag in range(1,min(lags,len(y)-2)+1):
        fac=1-lag/(lags+1)
        cross=g[lag:].T@g[:-lag]
        Omega+=fac*(cross+cross.T)
    V=inv@Omega@inv*(len(t)/(len(t)-2))
    se=10*float(np.sqrt(max(0,V[1,1])))
    slope=10*float(beta[1])
    crit=stats.t.ppf(.975,len(t)-2)
    p=2*stats.t.sf(abs(slope/se),df=len(t)-2) if se>0 else float('nan')
    return {'estimate_points_per_decade':slope,'se_HAC_points_per_decade':se,
            'ci95_low_HAC':slope-crit*se,'ci95_high_HAC':slope+crit*se,
            'p_two_sided_HAC':float(p),'annual_years':len(t),'HAC_lags':lags}


def actor_basic_tests(cohort:pd.DataFrame,score:str)->dict:
    vals=cohort[f'{score}_slope_per_decade'].to_numpy(float)
    n=len(vals);mean=float(np.mean(vals));sd=float(np.std(vals,ddof=1))
    sem=sd/np.sqrt(n);ci=stats.t.interval(.95,n-1,loc=mean,scale=sem)
    ttest=stats.ttest_1samp(vals,0,alternative='less')
    binom=stats.binomtest(int(np.sum(vals<0)),int(np.sum(vals!=0)),.5,alternative='greater')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wil=stats.wilcoxon(vals,alternative='less',zero_method='wilcox',method='approx')
    return {'n_actors':n,'mean_slope':mean,'median_slope':float(np.median(vals)),
        'sd_slope':sd,'mean_standardized_by_sd':mean/sd,
        'negative_actors':int(np.sum(vals<0)),'positive_actors':int(np.sum(vals>0)),
        'fraction_negative':float(np.mean(vals<0)),
        'naive_independent_actor_t_one_sided_p':float(ttest.pvalue),
        'naive_independent_actor_t_CI95':[float(ci[0]),float(ci[1])],
        'naive_independent_actor_sign_one_sided_p':float(binom.pvalue),
        'naive_independent_actor_wilcoxon_one_sided_p':float(wil.pvalue),
        'CAUTION':'Actor-independence p-values are descriptive screening only: shared films violate independence.'}


def prepare_panel_arrays(panel:pd.DataFrame, ids:list[str]|set[str], annual:pd.DataFrame)->dict:
    d=validate_panel(panel)
    d=d[d.person_id.isin(set(ids))].copy()
    d=d.sort_values(['person_id','film_key'],kind='stable')
    if d.empty: raise ValueError('No actor-film observations align with eligible actor IDs')
    id_codes,actor_keys=pd.factorize(d.person_id,sort=True)
    film_codes,film_keys=pd.factorize(d.film_key,sort=True)
    year_codes,year_keys=pd.factorize(d.release_year,sort=True)
    x=d.decimal_year.to_numpy(float)
    if len(actor_keys)!=len(ids):
        raise ValueError('Missing eligible actor records in the panel')
    merged=d[['release_year','critic_score']].merge(annual[['release_year','critic_mean','critic_median','audience_mean','audience_median']],on='release_year',how='left',validate='many_to_one')
    if merged[['critic_mean','critic_median','audience_mean','audience_median']].isna().any().any():
        raise ValueError('Missing annual baseline for some actor films')
    return dict(actor_codes=np.asarray(id_codes,dtype=np.int32), film_codes=np.asarray(film_codes,dtype=np.int32),
                year_codes=np.asarray(year_codes,dtype=np.int32), film_keys=np.asarray(film_keys),
                years=np.asarray(year_keys), x=x,yc=d.critic_score.to_numpy(float),
                ya=d.audience_score.to_numpy(float),
                critic_annual_mean=merged.critic_mean.to_numpy(float),
                critic_annual_median=merged.critic_median.to_numpy(float),
                audience_annual_mean=merged.audience_mean.to_numpy(float),
                audience_annual_median=merged.audience_median.to_numpy(float),
                n_actors=len(actor_keys),n_films=len(film_keys),n_rows=len(d),n_years=len(year_keys))


def weighted_actor_slopes(a:dict, weights:np.ndarray,score:str,annual_adjust:str|None=None)->np.ndarray:
    """Vectorized per-person weighted LS via actor-level sufficient statistics."""
    code=a['actor_codes'];k=a['n_actors'];x=a['x']
    y=a['yc'] if score=='critic_score' else a['ya']
    if annual_adjust=='own_year_mean':y=y-a['critic_annual_mean' if score=='critic_score' else 'audience_annual_mean']
    elif annual_adjust=='own_year_median':y=y-a['critic_annual_median' if score=='critic_score' else 'audience_annual_median']
    w=np.asarray(weights,float)
    sw=np.bincount(code,weights=w,minlength=k)
    sx=np.bincount(code,weights=w*x,minlength=k)
    sy=np.bincount(code,weights=w*y,minlength=k)
    sx2=np.bincount(code,weights=w*x*x,minlength=k)
    sxy=np.bincount(code,weights=w*x*y,minlength=k)
    sxx=sx2-(sx*sx)/sw
    # When x ~ 2000, subtractive cancellation: tiny spans can be unstable.
    if np.any(sxx<=1e-7):
        raise ValueError('One or more actor OLS denominators nonpositive; investigate year support')
    return 10*(sxy-sx*sy/sw)/sxx


def weighted_actor_slopes_stable(a:dict,weights:np.ndarray,score:str,annual_adjust:str|None=None)->np.ndarray:
    # Recenter x to 2000 to avoid loss of precision when many career spans are short.
    code=a['actor_codes'];k=a['n_actors'];x=a['x']-2000
    y=a['yc'] if score=='critic_score' else a['ya']
    if annual_adjust=='own_year_mean': y=y-a['critic_annual_mean' if score=='critic_score' else 'audience_annual_mean']
    elif annual_adjust=='own_year_median': y=y-a['critic_annual_median' if score=='critic_score' else 'audience_annual_median']
    w=np.asarray(weights,float)
    sw=np.bincount(code,weights=w,minlength=k)
    sx=np.bincount(code,weights=w*x,minlength=k)
    sy=np.bincount(code,weights=w*y,minlength=k)
    sx2=np.bincount(code,weights=w*x*x,minlength=k)
    sxy=np.bincount(code,weights=w*x*y,minlength=k)
    sxx=sx2-(sx*sx)/sw
    if np.any(sxx<=1e-8):
        raise ValueError('Actor weighted OLS degeneracy; inspect source/weights')
    return 10*(sxy-sx*sy/sw)/sxx


def bootstrap_summary(observed:float,reps:np.ndarray,n_unit:int,unit:str)->dict:
    reps=np.asarray(reps,float)
    lo,hi=np.quantile(reps,[.025,.975]); lo975,hi975=np.quantile(reps,[.0125,.9875]); centered=reps-reps.mean()
    # Approximate centered-bootstrap two-sided null p; not independent verification.
    p=float((1+np.sum(np.abs(centered)>=abs(observed)))/(len(reps)+1))
    return {'resample_unit':unit,'resample_clusters':int(n_unit),'n_replicates':len(reps),
            'observed_mean_slope_per_decade':float(observed),
            'bootstrap_mean_slope':float(reps.mean()),
            'bootstrap_sd':float(reps.std(ddof=1)),
            'ci95_percentile':[float(lo),float(hi)],
            'ci97_5_percentile_two_targets_Bonferroni':[float(lo975),float(hi975)],
            'CI_excludes_zero':bool(lo>0 or hi<0),
            'CI97_5_excludes_zero':bool(lo975>0 or hi975<0),
            'approx_centered_bootstrap_two_sided_p':p,
            'note':'Exponential multiplier bootstrap with fixed actor eligibility; approximates cluster dependence, not causal proof.'}


def bootstrap_actor_cluster(a:dict, min_reps:int,seed:int)->tuple[dict,pd.DataFrame]:
    rng=np.random.default_rng(seed)
    w0=np.ones(a['n_rows'])
    obs={s:float(np.mean(weighted_actor_slopes_stable(a,w0,s))) for s in SCORES}
    # Within-actor mean/median annual Critic Score centering -- fixed baseline conditional on master.
    for s in SCORES:
        for adjust in ('own_year_mean','own_year_median'):
            obs[f'{s}_year_adjusted_by_{adjust}']=float(np.mean(weighted_actor_slopes_stable(a,w0,s,adjust)))
    reps={'shared_film':{s:[] for s in SCORES},'release_year':{s:[] for s in SCORES}}
    neg={'shared_film':{s:[] for s in SCORES},'release_year':{s:[] for s in SCORES}}
    for unit in ('shared_film','release_year'):
        nclusters=a['n_films'] if unit=='shared_film' else a['n_years']
        row_codes=a['film_codes'] if unit=='shared_film' else a['year_codes']
        for _ in range(min_reps):
            cluster_weights=rng.exponential(1.,size=nclusters)
            weights=cluster_weights[row_codes]
            for s in SCORES:
                sl=weighted_actor_slopes_stable(a,weights,s)
                reps[unit][s].append(float(sl.mean()))
                neg[unit][s].append(float(np.mean(sl<0)))
    summary={}
    data=[]
    for unit in ('shared_film','release_year'):
        summary[unit]={}
        for s in SCORES:
            result=bootstrap_summary(obs[s],np.asarray(reps[unit][s]),
                        a['n_films'] if unit=='shared_film' else a['n_years'],unit)
            q=np.quantile(neg[unit][s],[.025,.975])
            result['negative_actor_fraction_CI95']=[float(q[0]),float(q[1])]
            result['negative_actor_fraction_observed']=float(np.mean(weighted_actor_slopes_stable(a,w0,s)<0))
            summary[unit][s]=result
            for i,(value,pct) in enumerate(zip(reps[unit][s],neg[unit][s])):
                data.append({'bootstrap_unit':unit,'replicate':i+1,'target':s,
                             'mean_slope_points_per_decade':value,'fraction_negative':pct})
    return {'observed':obs,'bootstrap':summary},pd.DataFrame(data)


def actor_resampling(cohort:pd.DataFrame,reps:int,seed:int)->dict:
    rng=np.random.default_rng(seed)
    res={}
    n=len(cohort)
    for s in SCORES:
        vals=cohort[f'{s}_slope_per_decade'].to_numpy(float)
        out=[]
        for _ in range(reps):
            ix=rng.integers(0,n,size=n)
            out.append(float(vals[ix].mean()))
        res[s]=bootstrap_summary(float(vals.mean()),np.array(out),n,'actor_INDEPENDENCE_ASSUMED')
    return res


def plot_overlay(label:str, actor_slope:float, mean_slope:float, median_slope:float, n:int, outdir:Path):
    x=np.linspace(0,10,201)
    fig,ax=plt.subplots(figsize=(11.6,6.8))
    ax.axhline(0,color='0.45',lw=1,ls=':',label='No change')
    ax.plot(x,actor_slope*x/10,lw=3,c='C0',label=f'Equal-actor mean {label} slope ({n:,} actors): {actor_slope:+.3f}/decade')
    ax.plot(x,mean_slope*x/10,lw=2.5,ls='--',c='C1',label=f'Film-wide annual MEAN critic trend: {mean_slope:+.3f}/decade')
    ax.plot(x,median_slope*x/10,lw=2.5,ls='-.',c='C2',label=f'Film-wide annual MEDIAN critic trend: {median_slope:+.3f}/decade')
    vals=[actor_slope,mean_slope,median_slope,0]
    pad=max(.9,(max(vals)-min(vals))*.2)
    ax.set_ylim(min(vals)-pad,max(vals)+pad)
    ax.set_xlim(0,10)
    ax.set_xlabel('Elapsed years on a common reference scale (0–10)')
    ax.set_ylabel('Change in RT score points, relative to zero')
    ax.set_title(f'Actor {label} decline vs. film-wide Critic Score trends\n'
                 f'{n:,} equally weighted actors with ≥5 distinct films',pad=16)
    ax.grid(alpha=.25)
    ax.legend(loc='best',fontsize=9.6)
    fig.text(.10,.035,'All lines are normalized to 0 at year 0 for slope comparison; not absolute RT scores or an age-effect estimate.\n'
                         'Actor line = mean of within-person slopes. Reference lines = film-count-weighted fits to annual critic mean/median.',
             fontsize=8.5,color='0.35')
    fig.subplots_adjust(bottom=.17,left=.10,right=.96,top=.86)
    filename=('01_critic' if label=='Critic Score' else '02_audience')+'_overlay_actor_vs_annual_critic_mean_median'
    for ext in ('png','svg'):
        fig.savefig(outdir/f'{filename}.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)


def plot_historical(ref:pd.DataFrame,mean_fit:dict,median_fit:dict,outdir:Path):
    x=ref.release_year.to_numpy(float)
    xc=np.average(x,weights=ref.n_films.to_numpy())
    m0=np.average(ref.critic_mean,weights=ref.n_films)
    md0=np.average(ref.critic_median,weights=ref.n_films)
    fig,ax=plt.subplots(figsize=(11.8,6.7))
    ax.plot(x,ref.critic_mean,color='C1',alpha=.45,lw=1.2,marker='o',markersize=2.5,label='Observed annual mean Critic Score')
    ax.plot(x,ref.critic_median,color='C2',alpha=.45,lw=1.2,marker='o',markersize=2.5,label='Observed annual median Critic Score')
    ax.plot(x,m0+mean_fit['estimate_points_per_decade']*(x-xc)/10,c='C1',lw=2.7,ls='--',label='WLS trend of annual mean')
    ax.plot(x,md0+median_fit['estimate_points_per_decade']*(x-xc)/10,c='C2',lw=2.7,ls='-.',label='WLS trend of annual median')
    ax.set_ylim(0,105)
    ax.set_xlabel('US theatrical release year');ax.set_ylabel('RT Critic Score (0–100)')
    ax.set_title(f'Full-corpus annual Critic Score mean and median (n={int(ref.n_films.sum()):,} films)')
    ax.grid(alpha=.24);ax.legend(loc='best')
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(outdir/f'03_actual_annual_critic_mean_median.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)


def plot_slope_dist(cohort:pd.DataFrame,outdir:Path):
    fig,ax=plt.subplots(figsize=(10.5,6.5))
    for s,label in [('critic_score','Critic'),('audience_score','Audience')]:
        v=cohort[f'{s}_slope_per_decade'].to_numpy(float)
        # Display range only, not trimming input for means/tests.
        cl=np.clip(v,-60,60)
        ax.hist(cl,bins=72,alpha=.42,density=True,label=f'{label} actor slopes (display clipped at ±60)')
        ax.axvline(v.mean(),lw=2,label=f'{label} mean {v.mean():+.2f}',ls='--')
    ax.axvline(0,c='0.2',lw=1)
    ax.set_xlabel('Actor-specific OLS slope (RT points per decade)')
    ax.set_ylabel('Density')
    ax.set_title(f'Distribution of actor-level slopes, ≥5 films (n={len(cohort):,})')
    ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(outdir/f'04_actor_slope_distribution.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)


def plot_uncertainty(naive:dict, cluster:dict|None, n:int, outdir:Path):
    """Visually distinguish naive actor-independence CI from dependence-aware CIs."""
    fig, ax=plt.subplots(figsize=(10.8,6.4))
    ytick=[];labels=[];k=0
    for s,nice in [('critic_score','Critic'),('audience_score','Audience')]:
        methods=[('Naive actor t interval',naive[s]['naive_independent_actor_t_CI95'])]
        if cluster:
            methods.extend([
                ('Shared film multiplier',cluster['bootstrap']['shared_film'][s]['ci95_percentile']),
                ('Release-year multiplier',cluster['bootstrap']['release_year'][s]['ci95_percentile'])])
        for method,ci in methods:
            mean=naive[s]['mean_slope']
            center=(ci[0]+ci[1])/2
            ax.errorbar(center,k,xerr=[[(ci[1]-ci[0])/2],[(ci[1]-ci[0])/2]],fmt='o',capsize=4,linewidth=1.7)
            ax.plot(mean,k,marker='|',markersize=14,color='0.15')
            ytick.append(k);labels.append(f'{nice}: {method}')
            k+=1
        k+=1
    ax.axvline(0,color='0.25',linestyle='--',linewidth=1)
    ax.set_yticks(ytick,labels=labels)
    ax.invert_yaxis();ax.set_xlabel('Mean actor slope (RT score points per decade), 95% interval')
    ax.set_title(f'Actor slope uncertainty by resampling method | ≥5 films, n={n:,} actors')
    ax.grid(axis='x',alpha=.26)
    fig.text(.14,.035,'Naive actor-level intervals assume independence. Film/year multiplier intervals address common observations/shocks; all noncausal.',fontsize=8.5,color='0.35')
    fig.subplots_adjust(left=.29,right=.96,top=.88,bottom=.17)
    for ext in ('png','svg'):
        fig.savefig(outdir/f'05_actor_mean_slope_uncertainty.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)

def run(args):
    repo=Path(args.repo_root).expanduser().resolve()
    if not repo.is_dir(): raise FileNotFoundError(f'No repository root: {repo}')
    masterpath=resolve(repo,args.master,MASTER)
    if not masterpath.is_file():
        raise FileNotFoundError(f'Full canonical master required for true annual medians: {masterpath}')
    bridgepath=resolve(repo,args.bridge,BRIDGE)
    panelpath=resolve(repo,args.panel,PANEL)
    summarypath=resolve(repo,args.summary,SUMMARY)
    out=resolve(repo,args.output_dir,OUT_DEFAULT);out.mkdir(parents=True,exist_ok=True)
    master=load_dataframe(masterpath)
    fm,annual=film_master_reference(master)
    if len(fm)!=13180:
        warnings.warn(f'Canonical master has {len(fm):,} films rather than expected 13,180; inspect provenance.',stacklevel=1)
    base={}
    for field in ('mean','median'):
        base[field]=annual_hac(annual.release_year.to_numpy(),annual[f'critic_{field}'].to_numpy(),annual.n_films.to_numpy(),lags=args.hac_lags)
    chosen=args.source
    if chosen=='auto':
        if args.panel:chosen='panel'
        elif args.bridge:chosen='master_bridge'
        elif args.summary:chosen='summary'
        elif panelpath.is_file():chosen='panel'
        elif bridgepath.is_file():chosen='master_bridge'
        elif summarypath.is_file():chosen='summary'
        else:raise FileNotFoundError('No actor-film panel, Phase 5L bridge or actor OLS summary located')
    panel=None
    if chosen=='panel':
        panel=validate_panel(load_dataframe(panelpath))
        inputpath=panelpath
    elif chosen=='master_bridge':
        panel,_audit=build_panel(master,load_dataframe(bridgepath))
        panel=validate_panel(panel)
        inputpath=bridgepath
    elif chosen=='summary':
        inputpath=summarypath
    else:raise ValueError(chosen)
    if panel is not None:
        actor_summary=actor_slopes_from_panel(panel)
    else:
        actor_summary=validate_summary(load_dataframe(summarypath))
    cohort,stats0=cohort_and_stats(actor_summary,args.min_films)
    cohort.to_csv(out/'eligible_actor_slopes.csv',index=False)
    annual.to_csv(out/'annual_critic_reference.csv',index=False)
    naive={s:actor_basic_tests(cohort,s) for s in SCORES}
    aclust=None;data=None
    if panel is not None:
        a=prepare_panel_arrays(panel,set(cohort.person_id.astype(str)),annual)
        for s in SCORES:
            check=float(np.mean(weighted_actor_slopes_stable(a,np.ones(a['n_rows']),s)))
            expected=float(np.mean(cohort[f'{s}_slope_per_decade']))
            if abs(check-expected)>1e-4:
                raise ValueError(f'Independent raw slope arithmetic failed parity for {s}: {check} vs {expected}')
        aclust,data=bootstrap_actor_cluster(a,args.bootstrap_reps,args.seed)
        data.to_csv(out/'shared_film_and_year_multiplier_replicates.csv',index=False)
    aboot=actor_resampling(cohort,args.bootstrap_reps,args.seed+3)
    n=len(cohort)
    # Sensitivity: require a full decade of *observed filmography*; not an age-control.
    ten_year=cohort[cohort.observed_span_years>=10] if 'observed_span_years' in cohort.columns else None
    ten_year_sensitivity = (
        {'n_actors':int(len(ten_year)),
         'mean_critic_slope':float(ten_year.critic_score_slope_per_decade.mean()),
         'mean_audience_slope':float(ten_year.audience_score_slope_per_decade.mean()),
         'median_critic_slope':float(ten_year.critic_score_slope_per_decade.median()),
         'median_audience_slope':float(ten_year.audience_score_slope_per_decade.median())}
        if ten_year is not None and len(ten_year)>0 else None)
    for sc,label in [('critic_score','Critic Score'),('audience_score','Audience Score')]:
        slope=float(cohort[f'{sc}_slope_per_decade'].mean())
        plot_overlay(label,slope,base['mean']['estimate_points_per_decade'],base['median']['estimate_points_per_decade'],n,out)
    plot_historical(annual,base['mean'],base['median'],out)
    plot_slope_dist(cohort,out)
    plot_uncertainty(naive,aclust,len(cohort),out)
    report={'status':'PASS_COMPLETE' if aclust is not None else 'PARTIAL_ONLY_ACTOR_INDEPENDENCE_TESTS',
         'study':'RETROSPECTIVE_DESCRIPTIVE_NONCAUSAL',
         'master_films':int(len(fm)),'actor_cohort_n':int(n),
         'actor_film_support_threshold':int(args.min_films),'source':chosen,
         'master_sha256':sha256(masterpath),'actor_input_sha256':sha256(inputpath),
         'reference_estimand':'Film-count-weighted WLS of annually aggregated Critic Score mean/median against release year',
         'overlay_normalization':'All lines plotted as expected change over common 10-year interval, zero at x=0; do not compare absolute score levels',
         'actor_mean_slopes_points_per_decade':{s:float(cohort[f'{s}_slope_per_decade'].mean()) for s in SCORES},
         'ten_year_observed_span_sensitivity':ten_year_sensitivity,
         'annual_critic_reference':base,
         'naive_actor_independence_tests':naive,
         'actor_bootstrap_independence_assumed':aboot,
         'dependence_aware_shared_film_and_year_bootstrap':aclust,
         'bootstrap_replicates':int(args.bootstrap_reps),
         'methodological_limits':[
             'Actor average slopes describe films associated with actors, not changes in acting skill.',
             'The same film and score is shared across multiple actors; naive actor-level p-values are anti-conservative if co-actors correlate.',
             'Shared-film and common-release-year exponential multiplier bootstraps are sensitivity analyses, not guaranteed coverage or causal identification.',
             'Annual median is computed across all unique canonical films, not median of actors or annual mean of actor slopes.',
             'Annual median and annual mean references use film-count-weighted year regressions; actor slopes are equal-weight by actor.',
             'Annual trends are between-film composition trends; actor slopes are within-observed-person associations, and are not a common causal estimand.',
             'Five-film threshold permits some short observed careers with unstable extreme slopes; supplementary robustness with 10-year minimum recommended.',
             'Review scores are retrospective snapshots; films through 2023-04-12 only.',
             'HAC trend inference uses a finite number of calendar years and may be affected by strong temporal structural changes.',
         ]}
    report['evidence_assessment']={}
    for s in SCORES:
        if aclust is None:
            report['evidence_assessment'][s]='PENDING_DEPENDENCE_AWARE_BOOTSTRAP'
            continue
        film=aclust['bootstrap']['shared_film'][s]
        year=aclust['bootstrap']['release_year'][s]
        adjusted=aclust['observed'][f'{s}_year_adjusted_by_own_year_mean']
        robust10=(ten_year_sensitivity is not None and ten_year_sensitivity['mean_critic_slope' if s=='critic_score' else 'mean_audience_slope']<0)
        if (film['ci97_5_percentile_two_targets_Bonferroni'][1]<0 and
            year['ci97_5_percentile_two_targets_Bonferroni'][1]<0 and
            adjusted<0 and robust10):
            report['evidence_assessment'][s]='CONSISTENT_NEGATIVE_ASSOCIATION_ACROSS_PREDECLARED_CHECKS_NONCAUSAL'
        else:
            report['evidence_assessment'][s]='NOT_CONSISTENTLY_ESTABLISHED_BY_STRICT_CHECKS_NONCAUSAL'
    if aclust is None:
        report['missing_strong_inference']='Raw actor-film panel or master+Phase5L bridge required; no shared-film / year bootstrap executed.'
    (out/'analysis_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    # User-readable summary, with clear classifications.
    with (out/'RESULTS_AND_SIGNIFICANCE.txt').open('w',encoding='utf-8') as f:
        f.write('DMC — Actor average slopes vs historical RT Critic mean and median trends\n')
        f.write(f'Status: {report["status"]}; actors n={n:,}; master films n={len(fm):,}\n\n')
        for s in SCORES:
            x=naive[s]
            f.write(f'{s}: actor slope {x["mean_slope"]:+.4f} points/decade; median {x["median_slope"]:+.4f}; negative={x["fraction_negative"]:.2%}.\n')
            f.write(f'  NAIVE independence-only t p(one-sided)={x["naive_independent_actor_t_one_sided_p"]:.6g}; binomial sign p={x["naive_independent_actor_sign_one_sided_p"]:.6g}.\n')
            if aclust is not None:
                for unit in ('shared_film','release_year'):
                    b=aclust['bootstrap'][unit][s]
                    f.write(f'  {unit} multiplier CI95=[{b["ci95_percentile"][0]:+.4f},{b["ci95_percentile"][1]:+.4f}]; excludes_zero={b["CI_excludes_zero"]}; centered p~{b["approx_centered_bootstrap_two_sided_p"]:.6g}\n')
                for k in ('own_year_mean','own_year_median'):
                    f.write(f'  Actor slope after annual {k} subtraction: {aclust["observed"][f"{s}_year_adjusted_by_{k}"]:+.4f}\n')
            f.write('\n')
        for k in ('mean','median'):
            a=base[k]
            f.write(f'Full-corpus annual {k} Critic Score WLS slope: {a["estimate_points_per_decade"]:+.4f} pts/decade (HAC CI95 [{a["ci95_low_HAC"]:+.4f},{a["ci95_high_HAC"]:+.4f}], p={a["p_two_sided_HAC"]:.6g}).\n')
        f.write('\nEvidence assessment (strict checks, two outcomes): '+json.dumps(report['evidence_assessment'])+'\n')
        f.write('\nInterpretation: Report robust downward evidence only when shared-film AND release-year CIs exclude zero in the negative direction; also inspect adjusted slopes. No causal actor-decline claim. Bonferroni two-outcome 97.5% CI is also reported.\n')
        if aclust is None: f.write('INCOMPLETE: Raw actor-film panel required to perform dependence-aware inference.\n')
    print((out/'RESULTS_AND_SIGNIFICANCE.txt').read_text(encoding='utf-8'))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',default='.')
    p.add_argument('--source',choices=['auto','panel','master_bridge','summary'],default='auto')
    p.add_argument('--master',default=None)
    p.add_argument('--bridge',default=None)
    p.add_argument('--panel',default=None)
    p.add_argument('--summary',default=None)
    p.add_argument('--output-dir',default=None)
    p.add_argument('--min-films',type=int,default=5)
    p.add_argument('--bootstrap-reps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=210307)
    p.add_argument('--hac-lags',type=int,default=3)
    a=p.parse_args()
    if a.bootstrap_reps<100: p.error('Use at least 100 bootstrap repetitions; default 1000 for full run')
    if a.min_films<5: p.error('Minimum 5 films required')
    run(a)
if __name__=='__main__':main()
