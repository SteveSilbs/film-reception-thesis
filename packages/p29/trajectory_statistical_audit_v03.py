#!/usr/bin/env python3
"""Chapter 3 v0.3 — fixed-cohort, shared-film positive-multiplier uncertainty audit.

No train/test split, no source-file modifications.  The random multiplier weights
are independent Exp(1) per unique CANONICAL FILM, applied identically to all
actors appearing in that film.  All weights are strictly positive (by clipping
machine-zero draws), so every actor stays in the same prespecified cohort and
all observed release years remain represented in every replicate.

This is a Bayesian/multiplier-bootstrap *sensitivity interval*, not a classic
frequentist percentile CI with proven 95% coverage; in particular it does not
remedy selection, confounding, or retrospective score provenance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from career_v01_reference import build_panel, career_table, load_frame, sha256
from trajectory_v02_reference import apply_reference, make_year_reference, SUPPORT_RULES, summarize_cohorts

MASTER_REL=Path('data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
BRIDGE_REL=Path('reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz')
PRIOR_REL=Path('reports/chapter3/actor_trajectory_statistical_audit_v02/all_actors_year_adjusted_trajectory_audit.csv')
OUT_REL=Path('reports/chapter3/actor_trajectory_statistical_audit_v03')
MEASURES=('critic','audience')
N_EXPECTED=3773


def to_float(x):
    try:
        f=float(x)
        return f if np.isfinite(f) else None
    except (TypeError,ValueError):
        return None


def weighted_slopes(actor_codes, x, y, w, n_actors):
    """Film-weighted within-person OLS slopes (score points per decade)."""
    if (np.any(w<=0) or not np.isfinite(w).all() or
        not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Weighted fit requires positive finite weights and finite x/y')
    sw=np.bincount(actor_codes, weights=w, minlength=n_actors)
    sx=np.bincount(actor_codes, weights=w*x, minlength=n_actors)
    sxx=np.bincount(actor_codes, weights=w*x*x, minlength=n_actors)
    sy=np.bincount(actor_codes, weights=w*y, minlength=n_actors)
    sxy=np.bincount(actor_codes, weights=w*x*y, minlength=n_actors)
    den=sxx-sx*sx/sw
    cov=sxy-sx*sy/sw
    with np.errstate(divide='ignore', invalid='ignore'):
        slopes=np.where(den>1.e-9, 10.0*cov/den, np.nan)
    return slopes


def basic_stats(raw,adj):
    if not (len(raw)==len(adj) and np.isfinite(raw).all() and np.isfinite(adj).all()):
        raise ValueError('All frozen-cohort slopes must remain finite')
    out={
        'pct_negative_raw':float(100*np.mean(raw<0)),
        'pct_negative_centered':float(100*np.mean(adj<0)),
        'delta_pct_negative':float(100*(np.mean(adj<0)-np.mean(raw<0))),
        'median_raw_slope':float(np.median(raw)),
        'median_centered_slope':float(np.median(adj)),
        'delta_median_slope':float(np.median(adj)-np.median(raw)),
    }
    return out


def adjust_by_weighted_annual_reference(film_w, actor_y, actor_year_codes,
                                         canon_y, canon_year_codes, n_years):
    """Recompute yearly canonical-film means, counting each film ONCE."""
    obs=np.isfinite(canon_y)
    yw=np.where(obs, film_w, 0.0)
    sy=np.bincount(canon_year_codes,weights=yw* np.where(obs,canon_y,0.),minlength=n_years)
    sw=np.bincount(canon_year_codes,weights=yw,minlength=n_years)
    if np.any(sw<=0):
        raise ValueError('Annual reference missing an outcome under positive weights')
    annual_mean=sy/sw
    return actor_y-annual_mean[actor_year_codes]


def prepare(master,bridge,prior_path,require_frozen=True):
    panel, panel_audit=build_panel(master,bridge)
    yearref=make_year_reference(master,20)
    panel=apply_reference(panel,yearref)
    if prior_path.exists():
        prior=pd.read_csv(prior_path,low_memory=False)
        expected={'person_id','robust_corrected','critic_score_slope_decade','critic_centered_slope_decade',
                  'audience_score_slope_decade','audience_centered_slope_decade'}
        if not expected.issubset(prior.columns):
            raise ValueError(f'Prior v0.2 actor CSV missing columns {sorted(expected-set(prior.columns))}')
        flag=prior['robust_corrected']
        flag=flag if flag.dtype==bool else flag.astype(str).str.lower().eq('true')
        selected=prior.loc[flag].copy()
        if selected.person_id.duplicated().any():
            raise ValueError('Duplicated person IDs in prior v0.2 actor CSV')
        prior_status='AVAILABLE_REQUIRE_STRICT_PARITY'
    else:
        # Fallback is disclosed and fails the strict production mode.
        if require_frozen:
            raise FileNotFoundError('The v0.2 actor-level audit CSV is required for strict parity: '+str(prior_path))
        selected=career_table(panel)
        selected=selected[(selected.n_films>=5)&(selected.observed_span_calendar_years>=10)&
                          (selected.n_distinct_release_years>=3)].copy()
        prior_status='NOT_AVAILABLE_COHORT_RECOMPUTED_FOR_SYNTHETIC_TEST'
    if require_frozen and len(selected)!=N_EXPECTED:
        raise ValueError(f'Frozen cohort mismatch: expected {N_EXPECTED}; observed {len(selected)}')
    ids=pd.Index(selected.person_id.astype(str).tolist())
    sub=panel.loc[panel.person_id.isin(ids)].copy()
    sub['person_id']=sub.person_id.astype(str)
    if sub[['critic_score','audience_score','critic_centered','audience_centered','decimal_year']].isna().any().any():
        raise ValueError('Raw or centered score missing in robust actor-credit panel')
    # Stable actor ordering identical to prior table.
    actor_code=pd.Categorical(sub.person_id,categories=ids).codes
    if (actor_code<0).any(): raise ValueError('Actor mapping failed')
    ac=np.bincount(actor_code,minlength=len(ids))
    if (ac<5).any(): raise ValueError('At least one robust actor has fewer than five records')
    release_years=sub.groupby('person_id').release_year.nunique().reindex(ids)
    if (release_years<3).any(): raise ValueError('Actor lost distinct year support')
    if sub.duplicated(['person_id','film_key']).any(): raise ValueError('Actor–film duplication')
    join_col=panel_audit['join_column_master']
    if join_col not in master.columns: raise ValueError('Master linkage missing')
    mk=master[join_col].fillna('').astype(str).str.strip()
    nonblank=mk.ne('')
    if mk[nonblank].duplicated().any(): raise ValueError('Duplicate film mapping keys')
    lookup=pd.Series(np.arange(len(master),dtype=int)[nonblank.to_numpy()],index=mk[nonblank])
    film_idx=sub.film_key.map(lookup)
    if film_idx.isna().any(): raise ValueError('Acting film missing in master index')
    film_idx=film_idx.to_numpy(dtype=int)
    master_year=pd.to_numeric(master.release_year,errors='coerce')
    if master_year.isna().any(): raise ValueError('Canonical master has missing release years')
    master_year=master_year.to_numpy(dtype=int)
    all_years=np.sort(np.unique(master_year))
    master_year_code=np.searchsorted(all_years, master_year)
    actor_year_code=np.searchsorted(all_years,sub.release_year.to_numpy(dtype=int))
    canon={k:pd.to_numeric(master[k],errors='coerce').to_numpy(dtype=float) for k in ('critic_score','audience_score')}
    x=sub.decimal_year.to_numpy(dtype=float)-1970.
    y={k:sub[k].to_numpy(dtype=float) for k in ('critic_score','audience_score','critic_centered','audience_centered')}
    idx=np.arange(len(sub),dtype=int)
    w=np.ones(len(idx),dtype=float)
    baseline={}
    for label in MEASURES:
        raw=weighted_slopes(actor_code,x,y[label+'_score'],w,len(ids))
        adj=weighted_slopes(actor_code,x,y[label+'_centered'],w,len(ids))
        baseline[label]=basic_stats(raw,adj)
        baseline[label]['raw_slopes']=raw
        baseline[label]['centered_slopes']=adj
        if prior_status.startswith('AVAILABLE'):
            expect=selected.set_index(selected.person_id.astype(str)).reindex(ids)
            for field,values in [(label+'_score_slope_decade',raw), (label+'_centered_slope_decade',adj)]:
                old=pd.to_numeric(expect[field],errors='coerce').to_numpy(dtype=float)
                maxdiff=np.nanmax(np.abs(values-old))
                if not np.isfinite(maxdiff) or maxdiff>0.02:
                    raise ValueError(f'FAIL v0.2 parity for {field}: max difference {maxdiff:.6g}')
                baseline[label][field+'_max_difference_v02']=float(maxdiff)
    # Baseline parity also protects the direction/median obtained in v0.2.
    if require_frozen:
        specs={'critic':(58.65359130665253,64.29896633978267),
               'audience':(62.496686986482906,59.97879671349059)}
        for key,(expected_raw,expected_adj) in specs.items():
            if abs(baseline[key]['pct_negative_raw']-expected_raw)>1.e-5 or abs(baseline[key]['pct_negative_centered']-expected_adj)>1.e-5:
                raise ValueError(f'Frozen 2026 run does not match v0.2 negative fraction: {key}')
    data={
        'ids':ids,'sub':sub,'actor_code':actor_code,'film_idx':film_idx,'master_year_code':master_year_code,
        'actor_year_code':actor_year_code,'n_years':len(all_years),'canon':canon,'x':x,'y':y,
        'n_actors':len(ids),'baseline':baseline,'n_linked_films':len(np.unique(film_idx)),
        'panel_audit':panel_audit,'yearref':yearref,'prior_status':prior_status,'master':master,
    }
    return data


def do_multiplier_audit(data,reps,seed,include_reestimated=True):
    rng=np.random.default_rng(seed)
    nfilms=len(data['master']); n=data['n_actors']; aid=data['actor_code']; x=data['x']; y=data['y']
    film_idx=data['film_idx']; acyear=data['actor_year_code']; m_year=data['master_year_code']
    all_rows=[]; diag=[]
    for rep in range(reps):
        # Draw ONCE per distinct canonical film; values never vanish, so cohort is invariant.
        film_w=np.maximum(rng.exponential(scale=1.0,size=nfilms),1.e-12)
        actor_w=film_w[film_idx]
        if (actor_w<=0).any(): raise AssertionError('Film lost all weight')
        diag.append({'replicate':rep,'n_original_actors':n,
                     'n_original_linked_films':data['n_linked_films'],
                     'n_canonical_films':nfilms,
                     'canonical_weight_effective_n':float(film_w.sum()**2/np.sum(film_w**2)),
                     'min_film_weight':float(film_w.min()),
                     'max_film_weight':float(film_w.max()),
                     'n_actors_retained':n})
        for label in MEASURES:
            raw=weighted_slopes(aid,x,y[label+'_score'],actor_w,n)
            adjusted=weighted_slopes(aid,x,y[label+'_centered'],actor_w,n)
            for scope, adj in [('frozen_annual_reference',adjusted)]:
                stats=basic_stats(raw,adj)
                all_rows.append({'replicate':rep,'measure':label,'annual_reference_mode':scope,
                                 'n_actors':n,**stats})
            if include_reestimated:
                center_re=adjust_by_weighted_annual_reference(
                    film_w,y[label+'_score'],acyear,data['canon'][label+'_score'],m_year,data['n_years'])
                adj_re=weighted_slopes(aid,x,center_re,actor_w,n)
                stats=basic_stats(raw,adj_re)
                all_rows.append({'replicate':rep,'measure':label,
                                 'annual_reference_mode':'reestimated_annual_reference',
                                 'n_actors':n,**stats})
    return pd.DataFrame(all_rows),pd.DataFrame(diag)


def summarize_intervals(replicates,baseline):
    items=[]
    cols=['pct_negative_raw','pct_negative_centered','delta_pct_negative',
          'median_raw_slope','median_centered_slope','delta_median_slope']
    for (label,mode), grp in replicates.groupby(['measure','annual_reference_mode'],sort=False):
        for col in cols:
            vals=grp[col].to_numpy(dtype=float)
            point=baseline[label][col]
            lo,hi=np.quantile(vals,[.025,.975])
            items.append({'measure':label,'annual_reference_mode':mode,'metric':col,
                          'n_original_actors':len(baseline[label]['raw_slopes']),
                          'replicates':len(vals),'full_sample_estimate':float(point),
                          'multiplier_p025':float(lo),'multiplier_p975':float(hi),
                          'multiplier_median':float(np.median(vals)),
                          'resampling_bias_median_minus_estimate':float(np.median(vals)-point),
                          'includes_full_sample_estimate':bool(lo<=point<=hi),
                          'interval_type':'Bayesian/multiplier percentile sensitivity (NOT validated frequentist 95% CI)'})
    return pd.DataFrame(items)


def plot_summary_intervals(summary,output):
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,label in zip(axs,MEASURES):
        g=summary[(summary.measure==label)&(summary.annual_reference_mode=='frozen_annual_reference')]
        for pos,col in enumerate(('pct_negative_raw','pct_negative_centered')):
            r=g[g.metric==col].iloc[0]; point=r.full_sample_estimate
            ax.bar(pos,point,alpha=.8)
            ax.plot([pos,pos],[r.multiplier_p025,r.multiplier_p975],color='black',linewidth=1.6)
            ax.plot([pos-.08,pos+.08],[r.multiplier_p025]*2,color='black',linewidth=1)
            ax.plot([pos-.08,pos+.08],[r.multiplier_p975]*2,color='black',linewidth=1)
            ax.text(pos,point+2.5,f'{point:.2f}%',ha='center',fontsize=10)
        ax.set_xticks([0,1],['Raw RT','Year-centered RT'])
        ax.set_ylim(0,100);ax.set_ylabel('Actors with negative slopes (%)')
        ax.set_title(f'{label.title()} — fixed {int(g.iloc[0].n_original_actors):,} actors')
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Shared-film positive multiplier resampling: frozen yearly reference\nBlack whiskers: 2.5–97.5% resampling percentiles, not classical confidence intervals')
    fig.tight_layout();fig.savefig(output/'01_fixed_cohort_negative_slope_prevalence.png',dpi=190);plt.close(fig)


def plot_bootstrap_delta(replicates,summary,output):
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    for ax,label in zip(axs,MEASURES):
        z=replicates[(replicates.measure==label)&(replicates.annual_reference_mode=='frozen_annual_reference')]
        ax.hist(z.delta_pct_negative,bins=32,alpha=.83)
        ax.axvline(0,linestyle='--',color='black',lw=1.1)
        point=summary[(summary.measure==label)&(summary.annual_reference_mode=='frozen_annual_reference')&
                      (summary.metric=='delta_pct_negative')].iloc[0]
        ax.axvline(point.full_sample_estimate,linestyle=':',lw=1.3)
        ax.set_xlabel('Year-adjusted minus raw: percentage points')
        ax.set_ylabel('Replicates')
        ax.set_title(f'{label.title()}: Δ={point.full_sample_estimate:+.2f} pp')
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('How film-level resampling changes the adjustment effect (fixed actor cohort)')
    fig.tight_layout();fig.savefig(output/'02_multiplier_distribution_adjustment_effect.png',dpi=190);plt.close(fig)


def plot_annual_reest_sensitivity(summary,output):
    d=summary[summary.metric=='delta_pct_negative']
    fig,ax=plt.subplots(figsize=(9,4.5))
    names=['Critic','Audience']; xs=np.arange(2)
    for j,(mode,title) in enumerate([('frozen_annual_reference','Fixed annual mean'),
                                      ('reestimated_annual_reference','Reestimated annual mean')]):
        vals=d[d.annual_reference_mode==mode].set_index('measure').reindex(MEASURES)
        y=vals.full_sample_estimate.to_numpy(dtype=float)
        lo=vals.multiplier_p025.to_numpy(dtype=float);hi=vals.multiplier_p975.to_numpy(dtype=float)
        xp=xs+(j-.5)*.12
        ax.scatter(xp,y,label=title)
        for xx,yy,ll,hh in zip(xp,y,lo,hi):
            ax.vlines(xx,ll,hh,linewidth=1.6)
            ax.hlines([ll,hh],xx-.025,xx+.025,linewidth=1.6)
    ax.axhline(0,ls='--',lw=1,color='black')
    ax.set_xticks(xs,names)
    ax.set_ylabel('Year-adjusted minus raw: negative-slope prevalence (pp)')
    ax.set_title('Sensitivity to annual-reference re-estimation')
    ax.legend();ax.grid(axis='y',alpha=.18)
    fig.tight_layout();fig.savefig(output/'03_annual_reference_sensitivity.png',dpi=190);plt.close(fig)


def plot_entry_cohort(cohort,output):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
    for ax,label in zip(axs,MEASURES):
        d=cohort[(cohort.measure==label)&(cohort.n_actors>=30)]
        ax.plot(d.entry_decade,d.pct_negative_raw,marker='o',label='Raw RT')
        ax.plot(d.entry_decade,d.pct_negative_centered,marker='o',label='Year-centered RT')
        ax.axhline(50,ls='--',lw=1,color='black')
        ax.set_ylabel('Actors with negative slopes (%)');ax.set_ylim(0,100)
        ax.set_xlabel('Decade of first observed film')
        ax.set_title(label.title());ax.grid(alpha=.15)
    axs[1].legend();fig.suptitle('Descriptive entry-cohort heterogeneity (robust actors; ≥30 per decade)')
    fig.tight_layout();fig.savefig(output/'04_first_observed_decade_sensitivity.png',dpi=190);plt.close(fig)


def entry_cohort_table(ids,baseline,prior):
    p=prior.set_index(prior.person_id.astype(str)).reindex(ids)
    date=pd.to_numeric(p.first_release_year,errors='coerce')
    decade=(np.floor(date/10)*10)
    out=[]
    for label in MEASURES:
        raw=baseline[label]['raw_slopes']; adj=baseline[label]['centered_slopes']
        for decade_val in sorted(decade.dropna().unique()):
            ix=np.where(decade.to_numpy()==decade_val)[0]
            out.append({'measure':label,'entry_decade':int(decade_val),'n_actors':len(ix),
                        'pct_negative_raw':100*float(np.mean(raw[ix]<0)),
                        'pct_negative_centered':100*float(np.mean(adj[ix]<0)),
                        'median_raw_slope_decade':float(np.median(raw[ix])),
                        'median_centered_slope_decade':float(np.median(adj[ix]))})
    return pd.DataFrame(out)


def main(args):
    root=Path(args.repo_root).expanduser().resolve()
    master_path=Path(args.master).expanduser().resolve() if args.master else root/MASTER_REL
    bridge_path=Path(args.bridge).expanduser().resolve() if args.bridge else root/BRIDGE_REL
    prior_path=Path(args.prior_actor_csv).expanduser().resolve() if args.prior_actor_csv else root/PRIOR_REL
    output=(Path(args.output).expanduser().resolve() if args.output else root/OUT_REL)
    output.mkdir(parents=True,exist_ok=True)
    master=load_frame(master_path);bridge=load_frame(bridge_path)
    d=prepare(master,bridge,prior_path,require_frozen=not args.allow_noncanonical_test)
    d['baseline']['critic']['n_actors']=d['n_actors'];d['baseline']['audience']['n_actors']=d['n_actors']
    reps,diag=do_multiplier_audit(d,args.reps,args.seed,not args.skip_annual_reestimation)
    intervals=summarize_intervals(reps,d['baseline'])
    # Tabulate full-sample cohort and career-entry sensitivity without selecting on outcomes.
    if prior_path.exists():
        prior=pd.read_csv(prior_path,low_memory=False)
        cohort=entry_cohort_table(d['ids'],d['baseline'],prior)
        cohort.to_csv(output/'career_entry_decade_sensitivity.csv',index=False)
        plot_entry_cohort(cohort,output)
    reps.to_csv(output/'shared_film_multiplier_replicates.csv',index=False)
    diag.to_csv(output/'fixed_cohort_weight_diagnostics.csv',index=False)
    intervals.to_csv(output/'shared_film_multiplier_intervals.csv',index=False)
    plot_summary_intervals(intervals,output)
    plot_bootstrap_delta(reps,intervals,output)
    if not args.skip_annual_reestimation:
        plot_annual_reest_sensitivity(intervals,output)
    baseline_report={}
    for label in MEASURES:
        baseline_report[label]={k:float(v) for k,v in d['baseline'][label].items() if isinstance(v,(int,float,np.floating))}
    summary={
        'version':'0.3',
        'status':'PASS_FIXED_COHORT_SHARED_FILM_MULTIPLIER_AUDIT',
        'created_utc':pd.Timestamp.now(tz='UTC').isoformat(),
        'master_source':str(master_path),'bridge_source':str(bridge_path),
        'v02_actor_csv_source':str(prior_path),'v02_prior_status':d['prior_status'],
        'master_sha256':sha256(master_path),'bridge_sha256':sha256(bridge_path),
        'n_canonical_films':int(len(master)),'n_linked_films_in_robust_cohort':int(d['n_linked_films']),
        'n_actor_film_rows_in_robust_cohort':int(len(d['sub'])),
        'n_actors_prespecified':d['n_actors'],
        'n_actor_profiles_each_rep_min':int(diag.n_actors_retained.min()),
        'n_actor_profiles_each_rep_max':int(diag.n_actors_retained.max()),
        'actor_cohort_constant_across_replicates':bool(diag.n_actors_retained.eq(d['n_actors']).all() and reps.n_actors.eq(d['n_actors']).all()),
        'n_reps':args.reps,'seed':args.seed,
        'weighting_scheme':'independent positive Exp(1) film multipliers, shared by all actors credited on each film',
        'annual_reference_modes':['frozen_annual_reference']+([] if args.skip_annual_reestimation else ['reestimated_annual_reference']),
        'baseline_by_measure':baseline_report,
        'v02_point_estimate_parity':'PASS' if d['prior_status'].startswith('AVAILABLE') else 'UNVERIFIED_MISSING_PRIOR',
        'original_inputs_modified':False,
        'interpretation_limits':[
            'Bayesian/multiplier percentile intervals are uncertainty/sensitivity summaries; do not call validated frequentist 95% confidence intervals.',
            'Positive film weights preserve all original actor-film and distinct-year support, avoiding v0.2 bootstrap actor attrition.',
            'The actor cohort is fixed before outcome resampling and never filtered per replicate.',
            'Film weights are shared across actors credited on the same film, acknowledging dependency from shared outcomes.',
            'Fixed-annual mode keeps canonical full-corpus release-year means identical across all replicates.',
            'Reestimated-annual mode recomputes annual means from unique canonical films using the same weights, without actor-frequency weighting.',
            'This analysis does not adjust for genre, career selection, film production factors or role prominence.',
            'Results describe observed films from 1970 through 2023-04-12, not full professional careers.',
            'Scores are scraped retrospective RT outcomes, not original release-time values; results are noncausal.',
        ]}
    (output/'analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    lines=[
        'DMC CHAPTER 3 — ACTOR TRAJECTORY STATISTICAL AUDIT v0.3',
        f'Frozen actor cohort: {d["n_actors"]:,} in ALL {args.reps:,} film multiplier replicates',
        f'Shared canonical film weights: {len(master):,} unique films; linked to {d["n_linked_films"]:,} distinct films in robust actor cohort',
        f'Original v0.2 actor-slope parity: {summary["v02_point_estimate_parity"]}',
        'METHOD: positive Exp(1) multipliers per FILM, NOT standard resampling that drops actor films.',
        'BASIC ESTIMATES (same as original v0.2):'
    ]
    for label in MEASURES:
        b=d['baseline'][label]
        lines.append(f'{label:8s}: raw negative {b["pct_negative_raw"]:.2f}%; centered negative {b["pct_negative_centered"]:.2f}%'
                     f'; adjustment Δ {b["delta_pct_negative"]:+.2f} pp; medians {b["median_raw_slope"]:.3f} / {b["median_centered_slope"]:.3f} points/decade')
        for scope in summary['annual_reference_modes']:
            row=intervals[(intervals.measure==label)&(intervals.annual_reference_mode==scope)&(intervals.metric=='delta_pct_negative')].iloc[0]
            lines.append(f'  {scope}: adjustment Δ multiplier 2.5-97.5% interval '
                         f'[{row.multiplier_p025:+.2f},{row.multiplier_p975:+.2f}] pp')
    lines += [
        'INTERVALS: Bayesian/multiplier percentile sensitivity, NOT formally validated 95% frequentist confidence intervals.',
        'Read summary JSON, interval CSV and diagnostic CSV; raw master and Phase 5L bridge were not modified.',
    ]
    (output/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines));print('Output:',output)
    return summary


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',required=True)
    parser.add_argument('--master',default='')
    parser.add_argument('--bridge',default='')
    parser.add_argument('--prior-actor-csv',default='')
    parser.add_argument('--output',default='')
    parser.add_argument('--reps',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--skip-annual-reestimation',action='store_true')
    parser.add_argument('--allow-noncanonical-test',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.reps < 30: parser.error('At least 30 replicates are required (1000 recommended for research).')
    return args


if __name__=='__main__':
    main(parse_args())
