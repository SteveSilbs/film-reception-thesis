#!/usr/bin/env python3
"""DMC Chapter 3 trajectory audit v0.2: release-year adjustment and shared-film sensitivity.
Source code from Chapter 3 v0.1 is vendored as career_v01_reference.py for parity.
This tool is descriptive, noncausal, and NEVER writes to source files.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from career_v01_reference import build_panel, career_table, load_frame, sha256

MASTER_REL = Path('data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
BRIDGE_REL = Path('reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz')
PRIOR_REL = Path('reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv')
OUTPUT_REL = Path('reports/chapter3/actor_trajectory_statistical_audit_v02')
SCORES = ('critic_score', 'audience_score')
OUTCOME_MAP = {
    'critic': ('critic_score', 'critic_centered', 'critic_z'),
    'audience': ('audience_score', 'audience_centered', 'audience_z'),
}
SUPPORT_RULES = (
    ('corrected_minimum_3films_3years', 3, 0, 3),
    ('robust_5films_10years', 5, 10, 3),
    ('long_8films_15years', 8, 15, 3),
    ('longest_10films_20years', 10, 20, 3),
)

def finite_float(x):
    if x is None:
        return None
    try:
        f = float(x)
    except (ValueError, TypeError):
        return None
    return f if np.isfinite(f) else None

def make_year_reference(master: pd.DataFrame, min_year_films: int):
    req = ['release_year', 'critic_score', 'audience_score']
    missing = [c for c in req if c not in master.columns]
    if missing:
        raise ValueError(f'Canonical master missing {missing}; cannot calculate year baselines.')
    key = 'film_id' if 'film_id' in master else ('imdb_id' if 'imdb_id' in master else None)
    if key is None:
        raise ValueError('Cannot verify unique canonical film identity: film_id/imdb_id absent.')
    if master[key].isna().any() or master[key].astype(str).duplicated().any():
        raise ValueError(f'Canonical master has missing/duplicated {key}; film-level means would be biased.')
    d = master[['release_year', *SCORES]].copy()
    d['release_year'] = pd.to_numeric(d.release_year, errors='coerce')
    d = d.dropna(subset=['release_year']).copy()
    if (~np.isclose(d.release_year, np.round(d.release_year))).any():
        raise ValueError('Release years are not integer-like.')
    d['release_year'] = d.release_year.astype(int)
    for score in SCORES:
        d[score] = pd.to_numeric(d[score], errors='coerce')
        if (~d.loc[d[score].notna(), score].between(0, 100)).any():
            raise ValueError(f'Out-of-range canonical {score}')
    grp = d.groupby('release_year', sort=True)
    ref = grp.agg(
        full_corpus_films=('release_year','size'),
        critic_n=('critic_score','count'), critic_year_mean=('critic_score','mean'), critic_year_sd=('critic_score','std'),
        audience_n=('audience_score','count'), audience_year_mean=('audience_score','mean'), audience_year_sd=('audience_score','std'),
    ).reset_index()
    for label in ('critic', 'audience'):
        ref[f'{label}_z_baseline_valid'] = (ref[f'{label}_n'] >= min_year_films) & (ref[f'{label}_year_sd'] > 1e-12)
    return ref

def apply_reference(panel: pd.DataFrame, yearref: pd.DataFrame) -> pd.DataFrame:
    p = panel.merge(yearref, on='release_year', validate='many_to_one', how='left')
    for label in ('critic', 'audience'):
        raw = f'{label}_score' if label == 'critic' else 'audience_score'
        p[f'{label}_centered'] = p[raw] - p[f'{label}_year_mean']
        p[f'{label}_z'] = np.where(
            p[f'{label}_z_baseline_valid'],
            p[f'{label}_centered'] / p[f'{label}_year_sd'].replace(0, np.nan), np.nan)
        if p[f'{label}_year_mean'].isna().any():
            raise ValueError(f'Could not match all actor films to {label} canonical year means.')
    return p

def weighted_ols_components(actor_idx, x, y, weights, n_actors):
    """Numerically stable weighted OLS, based on x (years relative to year 1970)."""
    w = np.bincount(actor_idx, weights=weights, minlength=n_actors)
    sx = np.bincount(actor_idx, weights=weights*x, minlength=n_actors)
    sx2 = np.bincount(actor_idx, weights=weights*x*x, minlength=n_actors)
    sy = np.bincount(actor_idx, weights=weights*y, minlength=n_actors)
    sxy = np.bincount(actor_idx, weights=weights*x*y, minlength=n_actors)
    with np.errstate(invalid='ignore', divide='ignore'):
        denom = sx2 - sx*sx/w
        cov = sxy - sx*sy/w
        slope = np.where((w >= 3) & (denom > 1e-8), 10.0*cov/denom, np.nan)
    return slope

def actor_slopes(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute a slope independently for each response's observed films."""
    result = pd.DataFrame(index=pd.Index(panel.person_id.unique(), name='person_id'))
    for col in cols:
        good = panel.loc[panel[col].notna(), ['person_id','decimal_year',col]].copy()
        ids = pd.Categorical(good.person_id, categories=result.index).codes
        x = (good.decimal_year.to_numpy(dtype=float) - 1970)
        y = good[col].to_numpy(dtype=float)
        slope = weighted_ols_components(ids, x, y, np.ones(len(good)), len(result))
        result[f'{col}_slope_decade'] = slope
        result[f'{col}_count'] = np.bincount(ids, minlength=len(result))
    return result.reset_index()

def classify(s: pd.Series, band: float):
    return pd.Series(np.select([s < -band, s > band], ['Down','Up'], default='Neutral'), index=s.index)

def decorate_profiles(panel: pd.DataFrame, profiles: pd.DataFrame, z_min_year_films: int) -> pd.DataFrame:
    p = profiles.copy()
    detail_cols = ['person_id','film_key','critic_centered','audience_centered','critic_z','audience_z']
    detail = panel[detail_cols].drop_duplicates(['person_id','film_key'])
    if len(detail) != len(panel):
        raise ValueError('Duplicate actor–film link after bridge reconciliation')
    for direction in ('first','last'):
        endpoint = detail.rename(columns={'film_key':f'{direction}_film_key', **{
            c:f'{direction}_{c}' for c in detail_cols if c not in ('person_id','film_key')
        }})
        n_before = len(p)
        p = p.merge(endpoint,on=['person_id',f'{direction}_film_key'], how='left', validate='one_to_one')
        if len(p) != n_before:
            raise ValueError('Endpoint merge changed actor profile count')
    for label in ('critic','audience'):
        for std in ('centered','z'):
            c = f'{label}_{std}'
            p[f'{c}_endpoint_delta'] = p[f'last_{c}']-p[f'first_{c}']
    sl = actor_slopes(panel, [c for v in OUTCOME_MAP.values() for c in v])
    p = p.merge(sl,on='person_id',how='left',validate='one_to_one')
    # Correct earlier discrepancy: three distinct release years for any slope-eligible actor.
    p['slope_eligible_corrected'] = (p.n_films >= 3) & (p.n_distinct_release_years >= 3)
    p['robust_corrected'] = (p.n_films >= 5) & (p.observed_span_calendar_years >= 10) & p.slope_eligible_corrected
    return p

def summarize_cohorts(p: pd.DataFrame, neutral_band: float):
    rows = []
    for name, nmin, span, n_years in SUPPORT_RULES:
        cohort = p[(p.n_films>=nmin)&(p.observed_span_calendar_years>=span)&(p.n_distinct_release_years>=n_years)]
        for label, (raw, centered, z) in OUTCOME_MAP.items():
            for c, scale in ((raw,'raw'),(centered,'year_centered_points'),(z,'year_z')):
                s = cohort[f'{c}_slope_decade'].dropna()
                rows.append({'cohort':name,'measure':label,'scale':scale,'n_actors':len(s),
                    'negative_n':int((s < -1e-10).sum()),'positive_n':int((s > 1e-10).sum()),
                    'neutral_n':int((s.abs() <= 1e-10).sum()),
                    'negative_pct':finite_float(100*(s < -1e-10).mean()) if len(s) else None,
                    'median_slope_per_decade':finite_float(s.median()),
                    'mean_slope_per_decade':finite_float(s.mean())})
    return pd.DataFrame(rows)

def summarize_endpoints(p: pd.DataFrame, band: float):
    elig = p[p.endpoint_eligible].copy()
    rows = []
    for label, (raw,centered,z) in OUTCOME_MAP.items():
        for std,c in [('raw',f'{raw}_change_first_last'),('year_centered_points',f'{centered}_endpoint_delta'),('year_z',f'{z}_endpoint_delta')]:
            delta = elig[c].dropna()
            for neutral in ([0.0,band] if (band > 0 and std != 'year_z') else [0.0]):
                cls=classify(delta,neutral)
                rows.append({'measure':label,'scale':std,'neutral_band':neutral,'n_actors':len(delta),
                    'down_n':int((cls=='Down').sum()),'neutral_n':int((cls=='Neutral').sum()),
                    'up_n':int((cls=='Up').sum()),
                    'down_pct':finite_float(100*(cls=='Down').mean()) if len(cls) else None,
                    'median_delta':finite_float(delta.median()),'mean_delta':finite_float(delta.mean())})
    return pd.DataFrame(rows)

def slope_sign_agreement(p, label, subset_col='robust_corrected'):
    raw, centered,_=OUTCOME_MAP[label]
    d=p[p[subset_col]][[f'{raw}_slope_decade',f'{centered}_slope_decade']].dropna()
    a = classify(d.iloc[:,0], 1e-10)
    b = classify(d.iloc[:,1], 1e-10)
    tab=pd.crosstab(a,b).reindex(index=['Down','Neutral','Up'],columns=['Down','Neutral','Up'], fill_value=0)
    return tab, d

def simple_actor_bootstrap(p, reps, seed):
    rng=np.random.default_rng(seed)
    rob=p.loc[p.robust_corrected].copy()
    if len(rob) < 3 or reps <= 0:
        return pd.DataFrame()
    entries=[]; detail=[]
    for label,(raw, centered,_) in OUTCOME_MAP.items():
        d=rob[[f'{raw}_slope_decade',f'{centered}_slope_decade']].dropna()
        r=d.iloc[:,0].to_numpy(); a=d.iloc[:,1].to_numpy(); n=len(d)
        if n < 3: continue
        vals=np.empty((reps,6))
        for it in range(reps):
            ids=rng.integers(n,size=n)
            rb=r[ids]; ab=a[ids]
            vals[it]=[100*np.mean(rb<0),100*np.mean(ab<0),100*(np.mean(ab<0)-np.mean(rb<0)),
                    np.median(rb),np.median(ab),np.median(ab)-np.median(rb)]
        measures=['pct_negative_raw','pct_negative_centered','delta_pct_negative_centered_minus_raw',
                  'median_raw_slope_decade','median_centered_slope_decade','median_centered_minus_raw']
        points=[100*np.mean(r<0),100*np.mean(a<0),100*(np.mean(a<0)-np.mean(r<0)),
                np.median(r),np.median(a),np.median(a)-np.median(r)]
        for j,k in enumerate(measures):
            entries.append({'measure':label,'bootstrap_unit':'actor','statistic':k,'n_actors':n,'repetitions':reps,
                            'estimate':points[j],'ci95_low':float(np.quantile(vals[:,j],.025)),
                            'ci95_high':float(np.quantile(vals[:,j],.975))})
    return pd.DataFrame(entries)

def film_cluster_bootstrap(panel,p,reps,seed):
    """Cluster resampling of actor-linked films, preserving shared film outcomes.
    Year norm reference is held fixed. Eligible actor cohort is frozen at baseline.
    Film counts per bootstrap sample can change; only finite fits are included.
    """
    if reps <= 0:
        return pd.DataFrame()
    rob=p[p.robust_corrected].person_id.to_numpy()
    d=panel.loc[panel.person_id.isin(rob), ['person_id','film_key','decimal_year','critic_score','audience_score',
                              'critic_centered','audience_centered','release_year']].copy()
    actor_cat=pd.Categorical(d.person_id,categories=rob)
    aid=actor_cat.codes
    films=pd.Index(panel.film_key.unique())  # all actor-linked films, not just robust sample
    fid=pd.Categorical(d.film_key,categories=films).codes
    x=d.decimal_year.to_numpy(dtype=float)-1970
    n=len(rob)
    rng=np.random.default_rng(seed)
    # One occurrence per actor/year, so a resampled trajectory still needs >=3 observed years.
    year_codes, _ = pd.factorize(pd.MultiIndex.from_arrays([aid,d.release_year.to_numpy()]))
    unique_pair_codes, first_ix = np.unique(year_codes, return_index=True)
    pair_actor = aid[first_ix]
    pair_count = int(year_codes.max()) + 1
    rows=[]
    ycols={'critic_raw':'critic_score','critic_adjusted':'critic_centered',
           'audience_raw':'audience_score','audience_adjusted':'audience_centered'}
    ys={k:d[v].to_numpy(dtype=float) for k,v in ycols.items()}
    for i in range(reps):
        weight_of_film=rng.multinomial(len(films), np.full(len(films),1/len(films)))
        weights=weight_of_film[fid]
        year_observations=np.bincount(year_codes,weights=(weights>0).astype(float),minlength=pair_count)
        supported_years=np.bincount(pair_actor,weights=(year_observations[unique_pair_codes]>0).astype(float),minlength=n)
        fits={k:weighted_ols_components(aid,x,y,weights,n) for k,y in ys.items()}
        for label in ('critic','audience'):
            raw=fits[label+'_raw']; adj=fits[label+'_adjusted']
            valid=np.isfinite(raw)&np.isfinite(adj)&(supported_years>=3)
            if valid.sum() < 3: continue
            rows.append({'replicate':i,'measure':label,'valid_actors':int(valid.sum()),'original_actors':n,
                'raw_negative_pct':float(100*np.mean(raw[valid]<0)),
                'centered_negative_pct':float(100*np.mean(adj[valid]<0)),
                'pct_point_delta':float(100*(np.mean(adj[valid]<0)-np.mean(raw[valid]<0))),
                'raw_median_slope':float(np.median(raw[valid])),
                'centered_median_slope':float(np.median(adj[valid]))})
    return pd.DataFrame(rows)

def summarize_film_cluster(df, reps):
    if df.empty: return pd.DataFrame()
    rows=[]
    for label,g in df.groupby('measure'):
        for c in ['raw_negative_pct','centered_negative_pct','pct_point_delta','raw_median_slope','centered_median_slope']:
            rows.append({'measure':label,'bootstrap_unit':'shared_film_cluster','statistic':c,'repetitions':len(g),
                         'ci95_low':g[c].quantile(.025),'ci95_high':g[c].quantile(.975),
                         'mean_bootstrap_estimate':g[c].mean(),
                         'min_valid_actor_count':int(g.valid_actors.min()),
                         'max_valid_actor_count':int(g.valid_actors.max())})
    return pd.DataFrame(rows)

def plot_year_reference(ref,out):
    fig, axes=plt.subplots(2,1,figsize=(10.3,7.5),sharex=True)
    for ax,label in zip(axes,('critic','audience')):
        ax.plot(ref.release_year,ref[f'{label}_year_mean'],marker='.',markersize=3,linewidth=1.4)
        ax.set_ylabel(f'Mean {label} score')
        ax.grid(alpha=.2)
    axes[0].set_title('Full canonical corpus: annual RT score means (one observation per film)')
    axes[1].set_xlabel('Theatrical release year')
    fig.tight_layout();fig.savefig(out/'01_annual_film_score_reference.png',dpi=185);plt.close(fig)

def plot_cohort_summary(cohort,out):
    c=cohort[(cohort.scale.isin(['raw','year_centered_points'])) & (cohort.cohort!='corrected_minimum_3films_3years')]
    names=['robust_5films_10years','long_8films_15years','longest_10films_20years']
    labels=['≥5 films / ≥10 years','≥8 films / ≥15 years','≥10 films / ≥20 years']
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,measure in zip(axs,('critic','audience')):
        x=np.arange(3)
        for shift,scale,legend in [(-.18,'raw','Raw RT'),(.18,'year_centered_points','Year-centered RT')]:
            gg=c[(c.measure==measure)&(c.scale==scale)].set_index('cohort').reindex(names)
            ax.bar(x+shift,gg.negative_pct.to_numpy(dtype=float),width=.35,label=legend)
        ax.set_xticks(x,labels,rotation=20,ha='right')
        ax.set_title(measure.capitalize())
        ax.set_ylim(0,100); ax.grid(axis='y',alpha=.16)
        ax.set_ylabel('Actors with negative slopes (%)')
    axs[1].legend(loc='upper left')
    fig.suptitle('Are declining actor-film score trends explained by release-year scoring levels?')
    fig.tight_layout(); fig.savefig(out/'02_raw_vs_year_adjusted_negative_slopes.png',dpi=185);plt.close(fig)

def plot_slope_pairs(p,out):
    rob=p[p.robust_corrected]
    fig,axs=plt.subplots(1,2,figsize=(12,5.7))
    for ax,label in zip(axs,('critic','audience')):
        raw,adj,_=OUTCOME_MAP[label]
        z=rob[[f'{raw}_slope_decade',f'{adj}_slope_decade']].dropna()
        ax.scatter(z.iloc[:,0],z.iloc[:,1],s=9,alpha=.14)
        ax.axhline(0,ls='--',lw=1);ax.axvline(0,ls='--',lw=1)
        ax.set_xlabel('Raw RT score slope / decade')
        ax.set_ylabel('Year-centered score slope / decade')
        ax.set_title(f'{label.capitalize()} (N={len(z):,})')
        ax.grid(alpha=.13)
        if len(z):
            lo=min(z.quantile(.01).min(),-1); hi=max(z.quantile(.99).max(),1)
            ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
            ax.plot([lo,hi],[lo,hi],ls=':',lw=1)
    fig.suptitle('Paired actor slopes: raw versus calendar-year-adjusted film reception')
    fig.tight_layout();fig.savefig(out/'03_actor_raw_vs_year_adjusted_slope_scatter.png',dpi=185);plt.close(fig)

def plot_slope_histograms(p,out):
    rob=p[p.robust_corrected]
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,label in zip(axs,('critic','audience')):
        raw,adj,_=OUTCOME_MAP[label]
        a=rob[f'{raw}_slope_decade'].dropna().to_numpy(dtype=float)
        b=rob[f'{adj}_slope_decade'].dropna().to_numpy(dtype=float)
        if len(a) and len(b):
            lo,hi=np.quantile(np.r_[a,b],[.01,.99]); bins=np.linspace(lo,hi,55)
            ax.hist(a,bins=bins,alpha=.55,label='Raw RT')
            ax.hist(b,bins=bins,alpha=.45,label='Year-centered RT')
        ax.axvline(0,ls='--',lw=1)
        ax.set_xlabel('Fitted score points per decade')
        ax.set_ylabel('Actors (extreme 1% clipped for display)')
        ax.set_title(label.capitalize());ax.grid(alpha=.12)
    axs[1].legend()
    fig.suptitle('Robust-career slope distributions before and after release-year centering')
    fig.tight_layout();fig.savefig(out/'04_robust_slope_histograms_raw_vs_adjusted.png',dpi=185);plt.close(fig)

def audit_original_csv(p, prior_path):
    if not prior_path.exists():
        return {'prior_actor_csv_found':False,'comparison':'SKIPPED_NO_PRIOR_CSV'}
    prior=pd.read_csv(prior_path,low_memory=False)
    expected=['person_id','first_film_key','last_film_key','critic_score_slope_per_decade']
    if any(c not in prior for c in expected):
        return {'prior_actor_csv_found':True,'comparison':'SKIPPED_MISSING_COLUMNS'}
    d=p[['person_id','first_film_key','last_film_key','critic_score_slope_per_decade']].merge(
        prior[expected],on='person_id',how='outer',indicator=True,suffixes=('_new','_prior'),validate='one_to_one')
    changed_endpoint=(d.first_film_key_new.ne(d.first_film_key_prior)|d.last_film_key_new.ne(d.last_film_key_prior)) & d._merge.eq('both')
    common=(d._merge=='both')
    slope_diff=(pd.to_numeric(d.critic_score_slope_per_decade_new,errors='coerce')-pd.to_numeric(d.critic_score_slope_per_decade_prior,errors='coerce')).abs()
    if (~common).any() or changed_endpoint.any() or (slope_diff[common].dropna()>1e-3).any():
        raise ValueError('Parity with v0.1 actor CSV failed. Stop instead of silently changing cohort.')
    return {'prior_actor_csv_found':True,'comparison':'PASS','matched_people':int(common.sum()),
        'endpoint_changes':int(changed_endpoint.sum()), 'max_raw_slope_difference':finite_float(slope_diff.max())}

def main(args):
    root=Path(args.repo_root).expanduser().resolve()
    master_path=Path(args.master).expanduser().resolve() if args.master else root/MASTER_REL
    bridge_path=Path(args.bridge).expanduser().resolve() if args.bridge else root/BRIDGE_REL
    prior_path=Path(args.prior_actor_csv).expanduser().resolve() if args.prior_actor_csv else root/PRIOR_REL
    output=Path(args.output).expanduser().resolve() if args.output else root/OUTPUT_REL
    output.mkdir(parents=True,exist_ok=True)
    print('DMC CHAPTER 3 — TRAJECTORY STATISTICAL AUDIT v0.2')
    print('Master:',master_path,'\nBridge:',bridge_path,'\nOutput:',output)
    master=load_frame(master_path); bridge=load_frame(bridge_path)
    panel,audit=build_panel(master,bridge)
    profiles=career_table(panel)
    parity=audit_original_csv(profiles,prior_path)
    ref=make_year_reference(master,args.min_year_films)
    panel=apply_reference(panel,ref)
    p=decorate_profiles(panel,profiles,args.min_year_films)
    if args.require_expected_population:
        expected={'matched_distinct_actors':52560,'matched_distinct_films':12214}
        for k,v in expected.items():
            if audit.get(k)!=v: raise ValueError(f'Expected frozen v0.1 {k}={v}; observed {audit.get(k)}')
    cohorts=summarize_cohorts(p,args.neutral_band)
    endpoints=summarize_endpoints(p,args.neutral_band)
    actor_boot=simple_actor_bootstrap(p,args.actor_bootstrap_reps,args.seed)
    film_boot=film_cluster_bootstrap(panel,p,args.film_bootstrap_reps,args.seed+11)
    film_boot_sum=summarize_film_cluster(film_boot,args.film_bootstrap_reps)
    p.to_csv(output/'all_actors_year_adjusted_trajectory_audit.csv',index=False)
    ref.to_csv(output/'year_score_reference.csv',index=False)
    cohorts.to_csv(output/'cohort_slope_comparison.csv',index=False)
    endpoints.to_csv(output/'endpoint_raw_vs_adjusted.csv',index=False)
    actor_boot.to_csv(output/'actor_bootstrap_intervals.csv',index=False)
    if len(film_boot):film_boot.to_csv(output/'film_cluster_bootstrap_replicates.csv',index=False)
    if len(film_boot_sum):film_boot_sum.to_csv(output/'film_cluster_bootstrap_intervals.csv',index=False)
    slope_sign_audit={}
    for label in ('critic','audience'):
        tab, pairs=slope_sign_agreement(p,label)
        tab.to_csv(output/f'{label}_raw_vs_adjusted_sign_matrix.csv')
        slope_sign_audit[label]={
            'n':int(len(pairs)),
            'raw_vs_centered_same_direction_n':int(tab.loc['Down','Down']+tab.loc['Up','Up']+tab.loc['Neutral','Neutral']),
            'raw_vs_centered_opposite_direction_n':int(tab.loc['Down','Up']+tab.loc['Up','Down']),
        }
    critic_audience_agreement={}
    for scale in ('raw','year_centered_points'):
        xcol='critic_score_slope_decade' if scale=='raw' else 'critic_centered_slope_decade'
        ycol='audience_score_slope_decade' if scale=='raw' else 'audience_centered_slope_decade'
        pair=p.loc[p.robust_corrected,[xcol,ycol]].dropna()
        xx=classify(pair[xcol],1e-10)
        yy=classify(pair[ycol],1e-10)
        matrix=pd.crosstab(xx,yy).reindex(index=['Down','Neutral','Up'],columns=['Down','Neutral','Up'],fill_value=0)
        matrix.to_csv(output/f'critic_vs_audience_sign_matrix_{scale}.csv')
        critic_audience_agreement[scale]={
            'n':int(len(pair)),
            'same_direction_n':int(np.sum(xx.to_numpy()==yy.to_numpy())),
            'same_direction_pct':float(100*np.mean(xx.to_numpy()==yy.to_numpy())) if len(pair) else None,
            'pearson_slope_correlation':finite_float(pair[xcol].corr(pair[ycol]))
        }
    plot_year_reference(ref,output);plot_cohort_summary(cohorts,output)
    plot_slope_pairs(p,output);plot_slope_histograms(p,output)
    compact=cohorts[(cohorts.cohort=='robust_5films_10years') & (cohorts.scale.isin(['raw','year_centered_points']))]
    fields={f'{r.measure}_{r.scale}':{'n':int(r.n_actors), 'negative_pct':finite_float(r.negative_pct),
            'median_slope_per_decade':finite_float(r.median_slope_per_decade)} for r in compact.itertuples()}
    summary={
        'version':'0.2','status':'COMPLETE_YEAR_ADJUSTED_TRAJECTORY_AUDIT',
        'input_master_sha256':sha256(master_path),'input_bridge_sha256':sha256(bridge_path),
        'input_previous_actor_csv_exists':prior_path.exists(),'v01_parity_audit':parity,
        'original_v01_bridge_audit':audit,'canonical_unique_films':int(len(master)),
        'year_reference_years':int(ref.release_year.nunique()),
        'z_min_films_per_year':args.min_year_films,
        'z_eligible_reference_years_critic':int(ref.critic_z_baseline_valid.sum()),
        'z_eligible_reference_years_audience':int(ref.audience_z_baseline_valid.sum()),
        'actor_profiles':int(len(p)),
        'endpoint_eligible':int(p.endpoint_eligible.sum()),
        'corrected_slope_eligible_3_distinct_years':int(p.slope_eligible_corrected.sum()),
        'prior_slope_eligible_v01':int(p.slope_eligible.sum()),
        'robust_eligible':int(p.robust_corrected.sum()),
        'robust_results':fields,
        'raw_vs_centered_slope_sign_audit':slope_sign_audit,
        'critic_audience_slope_agreement':critic_audience_agreement,
        'actor_bootstrap_reps':args.actor_bootstrap_reps,
        'film_cluster_bootstrap_reps':args.film_bootstrap_reps,
        'interpretation_limits':[
            'Each film enters annual normalization ONCE in the canonical master, not once per actor.',
            'Year-centered slopes reflect within-release-year RT point deviations, not a causal aging effect.',
            'Z score uses film-level same-year SD; years with insufficient support are excluded from Z only.',
            'Raw and year-centered slopes are fitted to the same actor-film observations.',
            'Actor bootstrap treats actors as independent, although actors share films; interpret cautiously.',
            'Film-cluster bootstrap resamples ACTOR-LINKED FILMS with replacement, preserving shared-film clustering, holding full-corpus year norms fixed and the robust actor cohort fixed.',
            'Film-cluster replicates retain only actors with at least three distinct release years sampled; CI denominator varies per replicate and is reported.',
            'Raw scores are historical scrape-era values; do not treat as scores at original release.',
            'First/last are observed corpus endpoints, not actor debuts and retirements.',
            'No causal assertions and no adjustments for genre/role prominence, career selection or film economics.'
        ]}
    (output/'analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    report=[
        'DMC CHAPTER 3 — TRAJECTORY STATISTICAL AUDIT v0.2',
        f'Canonical films: {len(master):,} | actor-film rows: {len(panel):,} | actor profiles: {len(p):,}',
        f'First/last eligible: {p.endpoint_eligible.sum():,} | corrected slope >=3 distinct years: {p.slope_eligible_corrected.sum():,} | robust: {p.robust_corrected.sum():,}',
        f'Prior actor CSV parity: {parity["comparison"]}',
        'ROBUST (>=5 films, >=10 calendar years):'
    ]
    for label in ('critic','audience'):
        for scale in ('raw','year_centered_points'):
            r=compact[(compact.measure==label)&(compact.scale==scale)].iloc[0]
            report.append(f' {label:8} {scale:21} N={int(r.n_actors):,} negative={r.negative_pct:.2f}% median slope/decade={r.median_slope_per_decade:+.3f}')
    report.extend([
        f'Actor-bootstrap reps: {args.actor_bootstrap_reps} | shared-film bootstrap reps: {args.film_bootstrap_reps}',
        'LIMITATION: Shared films, cohort selection, and historical score provenance preclude causal actor-age claims.',
        'All sources read-only. Run is descriptive. See CSV/JSON and figures for details.'
    ])
    (output/'summary.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))
    print('DONE:',output)
    return summary


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',required=True)
    parser.add_argument('--master',default='')
    parser.add_argument('--bridge',default='')
    parser.add_argument('--prior-actor-csv',default='')
    parser.add_argument('--output',default='')
    parser.add_argument('--min-year-films',type=int,default=20)
    parser.add_argument('--neutral-band',type=float,default=5)
    parser.add_argument('--actor-bootstrap-reps',type=int,default=1000)
    parser.add_argument('--film-bootstrap-reps',type=int,default=200)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--require-expected-population',action='store_true')
    args=parser.parse_args(argv)
    if args.actor_bootstrap_reps < 0 or args.film_bootstrap_reps < 0 or args.min_year_films < 2:
        parser.error('Bootstrap repetitions must be nonnegative; minimum annual film count >= 2.')
    return args

if __name__=='__main__':
    main(parse_args())
