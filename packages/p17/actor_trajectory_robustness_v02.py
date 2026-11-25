#!/usr/bin/env python3
"""DMC Chapter 3 v0.2: film-dependent, year-dependent actor slope robustness.

This is a RETROSPECTIVE, NONCAUSAL analysis. No dummy result is substituted for
any required local master/actor-film row. The v0.1 primary estimand is kept:
  equal-actor-weighted mean of individual score~decimal_year OLS slopes.

New: synchronized two-sided p + symmetric interval, same-replicate own-year
adjusted slopes, restrictions with matched original-population comparisons,
and a supplementary actor+release-year FE on *observed film-credit order*.
Exact calendar-year tenure cannot be fit with actor and year FE (collinear).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import math
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats, sparse
from scipy.sparse.linalg import lsmr

from actor_trend_reference_significance_v01 import (
    film_master_reference, prepare_panel_arrays, weighted_actor_slopes_stable,
    bootstrap_summary, annual_hac, SCORES
)
from average_actor_slopes_5plus import (
    validate_panel, actor_slopes_from_panel, cohort_and_stats,
    sha256, load_dataframe, resolve, MASTER, BRIDGE, PANEL
)
from career_v01_reference import build_panel

OUT = Path('reports/chapter3/actor_trajectory_robustness_v02')
RESTRICTIONS = {
    'all_1970_to_2023_04': None,
    'exclude_partial_2023': {2023},
    'exclude_pandemic_2020_2021': {2020, 2021},
    'exclude_2020_to_2023': {2020, 2021, 2022, 2023},
}
ADJUSTMENTS = ('raw','annual_mean_centered','annual_median_centered')


def synchronized_inference(observed: float, replicas: np.ndarray, alpha: float=0.05) -> dict:
    """Bootstrap symmetric absolute-error CI and an algebraically coherent p.

    Treat centered multiplier deviations |T* - T| as null approximation. Then
    interval T +/- percentile_(1-alpha)(|T*-T|) and p = empirical Pr(|T*-T|>=|T|)
    describe the SAME acceptance rule (up to MC uncertainty/ties).
    Do NOT confuse this with the non-pivoted percentile interval, which
    is intentionally reported as a separate diagnostic.
    """
    rep=np.asarray(replicas,dtype=float)
    if rep.ndim!=1 or len(rep)<50 or not np.isfinite(rep).all() or not np.isfinite(observed):
        raise ValueError('Invalid bootstrap replicas/observed statistic')
    if not (0<alpha<1): raise ValueError('alpha must be in (0,1)')
    delta=np.abs(rep-float(observed))
    # Conservative upper order statistic to make interval and empirical test match.
    n=len(rep); ordered=np.sort(delta)
    ix=min(n-1,max(0,math.ceil((1-alpha)*(n+1))-1))
    radius=float(ordered[ix]); upper=float(observed+radius); lower=float(observed-radius)
    # One-sided tail count? We use two-sided statistic |theta|.
    count=int(np.sum(delta >= abs(observed)))
    p=float((1+count)/(n+1))
    decision_by_interval=bool(upper<0 or lower>0)
    # Discrete MC: count-based test can be borderline by one order statistic.
    decision_by_p=bool(p<alpha)
    return {
        'observed':float(observed),'replicates':n,
        'alpha':alpha,'ci_method':'symmetric_absolute_error_multiplier_interval',
        'ci':[lower,upper],
        'two_sided_centered_p':p,'tail_count':count,
        'exclude_zero':decision_by_interval,
        'p_less_alpha':decision_by_p,
        'decision_consistent':decision_by_interval==decision_by_p,
        'percentile_CI_DIAGNOSTIC_NOT_FOR_TEST':np.quantile(rep,[alpha/2,1-alpha/2]).tolist(),
        'replicate_mean':float(rep.mean()),'replicate_sd':float(rep.std(ddof=1)),
        'caveat':'Multiplier-error approximation conditional on cohort and annual reference; not a fully calibrated causal or population test.'
    }


def validate_panel_against_master(panel: pd.DataFrame, master: pd.DataFrame) -> dict:
    """Require exact source-film parity, independent of which canonical ID was used."""
    p=validate_panel(panel)
    # Repeated film outcomes should be identical across every participating actor.
    film=p.groupby('film_key',sort=False).agg(
        n_year=('release_year','nunique'), n_critic=('critic_score','nunique'),
        n_audience=('audience_score','nunique'),
        release_year=('release_year','first'),critic_score=('critic_score','first'),
        audience_score=('audience_score','first')).reset_index()
    if (film[['n_year','n_critic','n_audience']]>1).any().any():
        raise ValueError('Actor-film panel assigns conflicting scores/years to a shared film')
    choices=[]
    for col in ('imdb_id','film_id','tmdb_id','id'):
        if col not in master:continue
        ids=master[col].astype('string').fillna('').str.strip()
        ids=ids[ids!='']
        if ids.empty or ids.duplicated().any():continue
        match=int(film.film_key.isin(set(ids)).sum())
        choices.append((match,col))
    if not choices:
        raise ValueError('No unique source film ID in canonical master for panel consistency check')
    match,col=max(choices)
    if match!=len(film):
        raise ValueError(f'Only {match:,}/{len(film):,} unique actor-panel films matched canonical master column {col}. Try --source master_bridge or inspect identifier provenance.')
    m=master[[col,'release_year','critic_score','audience_score']].copy()
    m[col]=m[col].astype('string').fillna('').str.strip()
    m=m[m[col]!=''].copy()
    df=film.merge(m,left_on='film_key',right_on=col,validate='one_to_one',suffixes=('_panel','_master'))
    for key in ('critic_score','audience_score','release_year'):
        left=pd.to_numeric(df[f'{key}_panel'],errors='coerce')
        right=pd.to_numeric(df[f'{key}_master'],errors='coerce')
        if left.isna().any() or right.isna().any() or (abs(left-right)>1e-6).any():
            raise ValueError(f'Panel/canonical master mismatch on {key}; source film {df.loc[(abs(left-right)>1e-6),"film_key"].head(5).tolist()}')
    return {'status':'PASS_ALL_PANEL_FILMS_MATCH_MASTER',
            'canonical_id_column':col,'matched_unique_films':int(len(film)),
            'panel_actor_film_rows':int(len(p))}


def get_eligible(panel:pd.DataFrame,min_films:int=5)->tuple[pd.DataFrame,pd.DataFrame]:
    d=validate_panel(panel)
    summary=actor_slopes_from_panel(d)
    cohort,_=cohort_and_stats(summary,min_films)
    return d[d.person_id.isin(set(cohort.person_id))].copy(),cohort


def _annual_from_master(m:pd.DataFrame)->pd.DataFrame:
    r=(m.groupby('release_year',sort=True)
       .agg(n_films=('critic_score','size'),critic_mean=('critic_score','mean'),
            critic_median=('critic_score','median'),
            audience_mean=('audience_score','mean'), audience_median=('audience_score','median'))
       .reset_index())
    return r


def _mean_stats(a:dict,w:np.ndarray)->dict:
    results={}
    for score in SCORES:
        for adj in ADJUSTMENTS:
            opt={'raw':None,'annual_mean_centered':'own_year_mean',
                 'annual_median_centered':'own_year_median'}[adj]
            results[(score,adj)]=float(weighted_actor_slopes_stable(a,w,score,opt).mean())
    return results


def bootstrap_panel(panel:pd.DataFrame,cohort:pd.DataFrame,annual:pd.DataFrame,
                    reps:int,seed:int)->tuple[dict,pd.DataFrame]:
    a=prepare_panel_arrays(panel,set(cohort.person_id.astype(str)),annual)
    if a['n_actors']!=len(cohort):raise AssertionError('Cohort count mismatch')
    obs=_mean_stats(a,np.ones(a['n_rows']))
    for sc in SCORES:
        expected=float(cohort[f'{sc}_slope_per_decade'].mean())
        if abs(obs[(sc,'raw')]-expected)>2e-4:
            raise ValueError(f'Raw actor slope mismatch for {sc}: {obs[(sc,"raw")]} vs {expected}')
    rng=np.random.default_rng(seed); rows=[]
    for unit in ('shared_film','release_year'):
        codes=a['film_codes'] if unit=='shared_film' else a['year_codes']
        n=a['n_films'] if unit=='shared_film' else a['n_years']
        for it in range(reps):
            w=rng.exponential(1.0,size=n)[codes]
            d=_mean_stats(a,w)
            for sc in SCORES:
                rows.append({'bootstrap_unit':unit,'replicate':it+1,'target':sc,
                             'raw':d[(sc,'raw')],
                             'annual_mean_centered':d[(sc,'annual_mean_centered')],
                             'annual_median_centered':d[(sc,'annual_median_centered')],
                             'delta_centered_minus_raw':d[(sc,'annual_mean_centered')]-d[(sc,'raw')]})
    df=pd.DataFrame(rows)
    results={}
    for unit in ('shared_film','release_year'):
        results[unit]={}
        for sc in SCORES:
            u=df[(df.bootstrap_unit==unit)&(df.target==sc)]
            results[unit][sc]={}
            for adj in ADJUSTMENTS:
                estimates=u[adj].to_numpy(float)
                val=obs[(sc,adj)]
                results[unit][sc][adj]={
                    'observed':val,
                    'ci95':synchronized_inference(val,estimates,.05),
                    'ci97_5_two_targets':synchronized_inference(val,estimates,.025),
                }
            # Paired contrast using EXACT same multiplier resample draws.
            val=obs[(sc,'annual_mean_centered')]-obs[(sc,'raw')]
            udelta=u['delta_centered_minus_raw'].to_numpy(float)
            results[unit][sc]['centered_minus_raw']={
                'observed':val,'ci95':synchronized_inference(val,udelta,.05)}
    return {'n_actors':int(len(cohort)),'n_actor_film_rows':int(a['n_rows']),
            'distinct_films':int(a['n_films']), 'distinct_years':int(a['n_years']),
            'observed':{sc:{adj:obs[(sc,adj)] for adj in ADJUSTMENTS} for sc in SCORES},
            'intervals':results},df


def period_diagnostics(full_panel:pd.DataFrame,master:pd.DataFrame,
                       min_films:int)->pd.DataFrame:
    results=[]
    for label,exc in RESTRICTIONS.items():
        p=(full_panel if exc is None else full_panel.loc[~full_panel.release_year.isin(exc)]).copy()
        mp=(master if exc is None else master.loc[~master.release_year.isin(exc)]).copy()
        _,cohort=get_eligible(p,min_films)
        annual=_annual_from_master(mp)
        arr=prepare_panel_arrays(p,set(cohort.person_id.astype(str)),annual)
        obs=_mean_stats(arr,np.ones(arr['n_rows']))
        # Same actors' full-film slopes for composition-matched comparison.
        ids=set(cohort.person_id.astype(str))
        pfull=full_panel[full_panel.person_id.isin(ids)]
        fcohort=actor_slopes_from_panel(pfull)
        fcohort=fcohort[fcohort.person_id.isin(ids)]
        if len(fcohort)!=len(cohort):raise ValueError('Matched full actor cohort count mismatch')
        for sc in SCORES:
            base=float(fcohort[f'{sc}_slope_per_decade'].mean())
            results.append({'restriction':label,'target':sc,
                 'excluded_years':','.join(map(str,sorted(exc))) if exc else '',
                 'n_actors_with_min_films_in_period':len(cohort),'n_actor_film_rows':arr['n_rows'],
                 'n_master_films':len(mp),'unrestricted_same_actor_mean_slope':base,
                 'restricted_actor_mean_slope':obs[(sc,'raw')],
                 'difference_restricted_minus_full_same_actors':obs[(sc,'raw')]-base,
                 'restricted_own_year_mean_centered_slope':obs[(sc,'annual_mean_centered')],
                 'restricted_own_year_median_centered_slope':obs[(sc,'annual_median_centered')]})
    return pd.DataFrame(results)


def annual_period_trends(master:pd.DataFrame)->pd.DataFrame:
    """Supplementary film-wide year trend check, NOT an actor slope test."""
    results=[]
    for label,excluded in RESTRICTIONS.items():
        dd=master if excluded is None else master.loc[~master.release_year.isin(excluded)]
        annual=_annual_from_master(dd)
        for target in ('critic','audience'):
            for measure in ('mean','median'):
                fit=annual_hac(annual.release_year.to_numpy(float),
                    annual[f'{target}_{measure}'].to_numpy(float),
                    annual.n_films.to_numpy(float),lags=3)
                results.append({'restriction':label,'target':target,'statistic':measure,
                    'n_films':len(dd),'n_years':len(annual),
                    'slope_points_per_decade':fit['estimate_points_per_decade'],
                    'se_HAC':fit['se_HAC_points_per_decade'],
                    'ci95_low_HAC':fit['ci95_low_HAC'],'ci95_high_HAC':fit['ci95_high_HAC'],
                    'p_two_sided_HAC':fit['p_two_sided_HAC']})
    return pd.DataFrame(results)


def FE_order(panel:pd.DataFrame,score:str)->dict:
    """Creator and calendar-year FE, one regressor: within-actor film order.

    Equal-order score for same release-year actor-film ties. Actor FE + year FE
    absorb all linear release_year - actor_first_year variation. Film order can
    vary independently with actors' rates of film appearances. This is a
    SUPPLEMENT, not the same points-per-decade estimand as primary OLS slopes.

    Sandwich two-way actor/film covariance, minus actor-film intersections.
    Film FE impossible because outcomes are film-level and would be absorbed.
    """
    p=validate_panel(panel).sort_values(['person_id','release_year','decimal_year','film_key'],kind='stable').copy()
    actor,actors=pd.factorize(p.person_id,sort=True)
    year,years=pd.factorize(p.release_year,sort=True)
    film,films=pd.factorize(p.film_key,sort=True)
    n=len(p); na=len(actors);ny=len(years); nf=len(films)
    # Midrank within year (ties receive identical progress) and observed actor.
    gr=p.groupby(['person_id','release_year'],sort=False)
    counts=gr.film_key.transform('size').to_numpy(float)
    actor_ordinal=p.groupby('person_id',sort=False).cumcount().to_numpy(float)
    start_index=actor_ordinal-gr.cumcount().to_numpy(float)
    midrank=start_index+(counts-1)/2
    z=midrank/10 # per ten additional observed film credits
    # Full actor indicator columns + all but one year indicator. No intercept.
    row=np.arange(n)
    Xa=sparse.csr_matrix((np.ones(n),(row,actor)),shape=(n,na))
    mask=year>0
    Xy=sparse.csr_matrix((np.ones(mask.sum()),(row[mask],year[mask]-1)),shape=(n,ny-1))
    X0=sparse.hstack((Xa,Xy),format='csr')
    # Use strict tolerances and audit the Frisch–Waugh–Lovell residual.
    def res(v):
        f=lsmr(X0,np.asarray(v,float),atol=1e-11,btol=1e-11,maxiter=20000)
        fit=X0@f[0];resid=np.asarray(v,float)-fit
        rel=float(np.linalg.norm(X0.T@resid)/max(1,np.linalg.norm(X0.T@v)))
        return resid,{'istop':int(f[1]),'iters':int(f[2]),'normal_residual_ratio':rel}
    ztilde,zd=res(z)
    zz=float(ztilde@ztilde)
    if zz < 1e-6*max(1,float(z@z)):
        raise ValueError('Observed film-order progression almost collinear with actor/year FE')
    y=p[score].to_numpy(float)
    ytilde,yd=res(y)
    beta=float(ztilde@ytilde/zz)
    e=ytilde-beta*ztilde
    scorevec=ztilde*e
    ka=np.bincount(actor,weights=scorevec,minlength=na)
    kf=np.bincount(film,weights=scorevec,minlength=nf)
    # Intersection of actor and film is a single row after validation.
    K=min(n-2,na+ny)
    dfcorr=(n-1)/max(1,n-K)
    ma=(na/(na-1))*dfcorr*float(ka@ka)
    mf=(nf/(nf-1))*dfcorr*float(kf@kf)
    m_int=dfcorr*float(scorevec@scorevec)
    v=(ma+mf-m_int)/(zz*zz)
    if v<=0 or not np.isfinite(v):
        return {'target':score,'status':'UNRELIABLE_NEGATIVE_TWO_WAY_VARIANCE',
                'coef_per_ten_observed_films':beta,'variance':v,'n_rows':n,'n_actors':na,'n_films':nf,'n_years':ny}
    se=float(np.sqrt(v));zstat=beta/se;pval=float(2*stats.norm.sf(abs(zstat)))
    # Film-level outcome: actors share y for same film; multiple actor exposures counted.
    return {'target':score,'status':'PASS_APPROX_TWO_WAY_CLUSTER_SANDWICH',
            'coefficient_name':'observed_film_order_midrank_per_10_credits',
            'coef_per_ten_observed_films':beta,'se_cluster_actor_and_film':se,
            'ci95':[beta-1.959964*se,beta+1.959964*se],
            'p_two_sided':pval,'partial_R2':float(1-(e@e)/(ytilde@ytilde)) if ytilde@ytilde>0 else None,
            'n_rows':n,'n_actors':na,'n_films':nf,'n_years':ny,
            'ztilde_norm':float(np.sqrt(zz)),'z_norm':float(np.linalg.norm(z)),
            'mean_progress_per_ten_films':float(z.mean()),
            'x_residualization':zd,'y_residualization':yd,
            'inference_caveat':'Approximate two-way clustered SE with high-dimensional actor FE; film outcome repeated for co-actors. Observational; distinct estimand from score points/decade.'}


def draw_figures(period:pd.DataFrame,boot:dict,fe:list[dict],out:Path)->None:
    fig,ax=plt.subplots(figsize=(11,6))
    for j,sc in enumerate(SCORES):
        b=boot['intervals']['shared_film'][sc]
        for k,adj in enumerate(ADJUSTMENTS):
            val=b[adj]['observed'];ci=b[adj]['ci95']['ci'];yy=j*3+k
            ax.errorbar(val,yy,xerr=[[val-ci[0]],[ci[1]-val]],fmt='o',color=f'C{j}',capsize=5)
            ax.text(val,yy+.22,f'{val:+.2f}',fontsize=9,ha='center')
    labs=[f'{"Critic" if j==0 else "Audience"} – {adj.replace("_"," ")}' for j in range(2) for adj in ADJUSTMENTS]
    ax.set_yticks(range(6),labs);ax.axvline(0,ls='--',c='0.3');ax.grid(axis='x',alpha=.25)
    ax.invert_yaxis();ax.set_xlabel('Actor mean slope (RT points per decade)')
    ax.set_title('Shared-film multiplier: raw and year-adjusted actor slopes\n95% synchronized symmetric intervals')
    fig.tight_layout();fig.savefig(out/'01_shared_film_raw_vs_adjusted_ci.png',dpi=220);plt.close(fig)

    fig,ax=plt.subplots(figsize=(11,5.8))
    for j,sc in enumerate(SCORES):
        d=period[period.target==sc]
        ax.plot(range(len(d)),d.restricted_actor_mean_slope,marker='o',label=('Critic' if j==0 else 'Audience'))
    ax.set_xticks(range(len(RESTRICTIONS)),list(RESTRICTIONS),rotation=16,ha='right')
    ax.axhline(0,ls='--',c='.3');ax.grid(axis='y',alpha=.25)
    ax.set_ylabel('Average of eligible actor OLS slopes (points/decade)')
    ax.set_title('Period restriction sensitivity: cohort requalified at 5 films')
    ax.legend();fig.tight_layout();fig.savefig(out/'02_period_restrictions.png',dpi=220);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9.3,4.8))
    for j,sc in enumerate(SCORES):
        v=fe[j];label='Critic' if j==0 else 'Audience'
        if 'ci95' in v:
            val=v['coef_per_ten_observed_films'];ci=v['ci95']
            ax.errorbar(val,j,xerr=[[val-ci[0]],[ci[1]-val]],fmt='o',capsize=5,label=label)
    ax.set_yticks(range(2),['Critic Score','Audience Score']);ax.invert_yaxis()
    ax.axvline(0,ls='--',c='.3');ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('Within-actor, year-adjusted score change per 10 observed film credits')
    ax.set_title('Actor + release-year fixed effects (two-way actor/film clustered SE)')
    fig.tight_layout();fig.savefig(out/'03_supplementary_film_order_fe.png',dpi=220);plt.close(fig)


def run(args):
    repo=Path(args.repo_root).expanduser().resolve()
    masterpath=resolve(repo,args.master,MASTER)
    panelpath=resolve(repo,args.panel,PANEL)
    bridgepath=resolve(repo,args.bridge,BRIDGE)
    out=resolve(repo,args.output_dir,OUT);out.mkdir(parents=True,exist_ok=True)
    if args.bootstrap_reps<99:raise ValueError('At least 99 bootstrap reps; default 1999')
    master=load_dataframe(masterpath);master_films,annual=film_master_reference(master)
    mode=args.source
    if mode=='auto':mode='panel' if panelpath.is_file() else 'master_bridge'
    if mode=='panel':
        inputpath=panelpath;full=validate_panel(load_dataframe(panelpath))
    elif mode=='master_bridge':
        inputpath=bridgepath;full,_=build_panel(master,load_dataframe(bridgepath));full=validate_panel(full)
    else:raise ValueError(mode)
    master_link_audit=validate_panel_against_master(full,master)
    eligible_panel,cohort=get_eligible(full,args.min_films)
    summary0={'n_actors':len(cohort),'n_film_credits':len(eligible_panel),'mean_critic':float(cohort.critic_score_slope_per_decade.mean()),
             'mean_audience':float(cohort.audience_score_slope_per_decade.mean())}
    check={}
    for target,val in [('critic_score',summary0['mean_critic']),('audience_score',summary0['mean_audience'])]:
        benchmark=-1.2837246087381942 if target=='critic_score' else -1.148021692395813
        check[target]={'current':val,'prior':benchmark,'abs_delta':abs(val-benchmark),
                      'matches_original_if_n4428':len(cohort)!=4428 or abs(val-benchmark)<5e-4}
        if len(cohort)==4428 and abs(val-benchmark)>5e-4:
            raise ValueError(f'This run reports the prior 4,428 actor population but {target} slope does not reproduce the prior results; audit versions/input.')
    primary,reps=bootstrap_panel(eligible_panel,cohort,annual,args.bootstrap_reps,args.seed)
    restrictions=period_diagnostics(full,master_films,args.min_films)
    annual_period=annual_period_trends(master_films)
    fe=[FE_order(eligible_panel,sc) for sc in SCORES]
    meta={'status':'PASS_COMPLETE' if all(x['status'].startswith('PASS') for x in fe) else 'PASS_WITH_FE_INFERENCE_WARNING',
          'study':'EXPLORATORY_OBSERVATIONAL_NO_CAUSAL_AGE_CLAIMS',
          'source':mode,'master_panel_parity':master_link_audit,'master_sha256':sha256(masterpath),'panel_or_bridge_sha256':sha256(inputpath),
          'master_films':len(master_films),'primary':summary0,
          'prior_consistency':check,'bootstrap_replicates_per_unit':int(args.bootstrap_reps),
          'bootstrap':primary,'period_restrictions':restrictions.to_dict(orient='records'),
          'fixed_effects':fe,'annual_period_trends':annual_period.to_dict(orient='records'),
          'identification_warning':'release_year - actor_first_release_year is exactly an actor plus year fixed-effects linear combination. Cannot estimate a linear per-decade career-tenure coefficient with BOTH actor and calendar-year FE. Film-order progression is a separate estimand.',
          'inference_warning':'Symmetric multiplier intervals and p-values are algebraically linked, but resampling approximations are exploratory. Annual reference frozen in resamples; no separate fully recalibrated null bootstrap.',
          'limitations':['Actor-associated film scores are not acting ability','Full U.S.-theatrical selected study corpus only','Shared film scores across co-actors','Partial April 2023','Five-film eligibility may select careers and short spans','Year FE and creator FE cannot identify linear elapsed calendar-year tenure','No causal effect claims']}
    # Explicit decision standard. Report uncertainty by source, not a universal causal claim.
    meta['evidence_assessment']={}
    for sc in SCORES:
        def negative(unit,adj):
            r=primary['intervals'][unit][sc][adj]['ci97_5_two_targets']
            return bool(r['decision_consistent'] and r['p_less_alpha'] and r['ci'][1]<0)
        raw_ok=all(negative(u,'raw') for u in ('shared_film','release_year'))
        adjusted_ok=all(negative(u,'annual_mean_centered') for u in ('shared_film','release_year'))
        restricted=restrictions[restrictions.target==sc]
        all_negative=bool((restricted.restricted_actor_mean_slope<0).all())
        state=('CONSISTENT_NEGATIVE_ASSOCIATION_WITHIN_PRESPECIFIED_SENSITIVITIES'
               if raw_ok and adjusted_ok and all_negative
               else 'MIXED_OR_INCONCLUSIVE_ON_STRICT_SENSITIVITIES')
        meta['evidence_assessment'][sc]={'classification':state,
           'raw_cluster_two_target_97_5_intervals_both_negative':raw_ok,
           'annual_mean_adjusted_cluster_two_target_97_5_intervals_both_negative':adjusted_ok,
           'negative_in_all_restricted_periods':all_negative,
           'not_a_causal_conclusion':True}
    # Guard consistency of p and CI before release; Monte Carlo ties may differ by 1/N.
    for unit in ('shared_film','release_year'):
        for sc in SCORES:
            for adj in ADJUSTMENTS:
                for k in ('ci95','ci97_5_two_targets'):
                    b=primary['intervals'][unit][sc][adj][k]
                    if not b['decision_consistent']:
                        raise ValueError(f'Synchronized CI/p decision discrepancy {unit}/{sc}/{adj}/{k}; examine bootstrap quantile rule')
    reps.to_csv(out/'paired_bootstrap_replicates.csv',index=False)
    restrictions.to_csv(out/'period_sensitivity.csv',index=False)
    annual_period.to_csv(out/'annual_period_trends.csv',index=False)
    pd.DataFrame([{k:v for k,v in item.items() if not isinstance(v,dict)} for item in fe]).to_csv(out/'fixed_effects_summary.csv',index=False)
    cohort.to_csv(out/'eligible_actor_slope_cohort.csv',index=False)
    draw_figures(restrictions,primary,fe,out)
    (out/'analysis_summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    lines=[f'DMC Chapter 3 v0.2 — actor slope significance and FE robustness',
           f'STATUS {meta["status"]}; master films {len(master_films):,}; actors {len(cohort):,}',
           'Each actor receives equal weight; primary slope units = RT points / decade.',
           'Bootstrap CI and p now follow the SAME symmetric absolute-error decision rule.']
    for sc in SCORES:
        lines.append(f'\n{sc}: raw {primary["observed"][sc]["raw"]:+.4f}; annual-mean-adjusted {primary["observed"][sc]["annual_mean_centered"]:+.4f}')
        for unit in ('shared_film','release_year'):
            for adj in ('raw','annual_mean_centered'):
                item=primary['intervals'][unit][sc][adj]
                for lvl in ('ci95','ci97_5_two_targets'):
                    b=item[lvl]
                    lines.append(f'  {unit} {adj} {lvl}: CI [{b["ci"][0]:+.3f}, {b["ci"][1]:+.3f}], p={b["two_sided_centered_p"]:.5f}, exclude0={b["exclude_zero"]}')
    lines.append('\nSTRICT ASSESSMENT (2 outcomes, unadjusted AND year-adjusted, both clusters, restrictions): '+json.dumps(meta['evidence_assessment']))
    lines.append('\nPERIOD RESTRICTIONS: see period_sensitivity.csv (cohort requalified and matched-full comparator).')
    for x in fe:
        lines.append(f'FE {x["target"]}: {x["status"]}; per-10-films coefficient {x["coef_per_ten_observed_films"]:+.4f}, p={x.get("p_two_sided",float("nan")):.4g}')
    lines.append('\nCAUTION: Film-order FE estimate differs from a calendar-year OLS slope. These are retrospective associations, not acting ability or causal trends.')
    (out/'RESULTS_AND_SIGNIFICANCE.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print((out/'RESULTS_AND_SIGNIFICANCE.txt').read_text(encoding='utf-8'))
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',default='.')
    p.add_argument('--source',choices=['auto','panel','master_bridge'],default='auto')
    p.add_argument('--master',default=None)
    p.add_argument('--panel',default=None)
    p.add_argument('--bridge',default=None)
    p.add_argument('--output-dir',default=None)
    p.add_argument('--bootstrap-reps',type=int,default=1999)
    p.add_argument('--seed',type=int,default=210307)
    p.add_argument('--min-films',type=int,default=5)
    a=p.parse_args(); run(a)
if __name__=='__main__':main()
