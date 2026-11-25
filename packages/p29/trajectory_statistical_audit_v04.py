#!/usr/bin/env python3
"""Chapter 3 v0.4: film-weight perturbation, neutral-band, entry-cohort audit.

All inputs read-only. Fixed original 3,773 actor cohort in production. Neither
film-level resampling percentiles nor common-support comparisons are causal
estimates or coverage-validated frequentist confidence intervals.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from career_v01_reference import load_frame, sha256
from trajectory_statistical_audit_v03 import (
    MASTER_REL, BRIDGE_REL, PRIOR_REL, MEASURES,
    prepare, weighted_slopes, adjust_by_weighted_annual_reference
)

OUT_REL = Path('reports/chapter3/actor_trajectory_statistical_audit_v04')
STRENGTHS = (0.10, 0.25, 0.50, 1.0)
BANDS = (0.0, 1.0)


def classify_slopes(slopes: np.ndarray, neutral_band: float) -> dict:
    """One actor, one vote. Strict < -band / > band; inclusive neutral."""
    vals=np.asarray(slopes, dtype=float)
    if vals.ndim != 1 or not len(vals) or not np.isfinite(vals).all():
        raise ValueError('Slope classification requires finite 1D nonempty slopes')
    if neutral_band < 0: raise ValueError('Neutral band must be >=0')
    down=int((vals < -neutral_band).sum())
    up=int((vals > neutral_band).sum())
    flat=len(vals)-down-up
    return {'n':int(len(vals)), 'down':down,'neutral':flat,'up':up,
            'pct_down':100*down/len(vals),
            'pct_neutral':100*flat/len(vals),
            'pct_up':100*up/len(vals)}


def class_snapshot(raw:np.ndarray, adj:np.ndarray, band:float)->dict:
    r=classify_slopes(raw,band); a=classify_slopes(adj,band)
    return {
        'n_actors':r['n'],'neutral_band_pts_per_decade':band,
        'pct_negative_raw':r['pct_down'], 'pct_negative_centered':a['pct_down'],
        'delta_pct_negative':a['pct_down']-r['pct_down'],
        'pct_neutral_raw':r['pct_neutral'], 'pct_neutral_centered':a['pct_neutral'],
        'pct_positive_raw':r['pct_up'], 'pct_positive_centered':a['pct_up'],
        'n_negative_raw':r['down'], 'n_negative_centered':a['down'],
        'n_neutral_raw':r['neutral'], 'n_neutral_centered':a['neutral'],
        'n_positive_raw':r['up'], 'n_positive_centered':a['up'],
    }


def positive_film_weights(exponential_draws:np.ndarray, strength:float) -> np.ndarray:
    """Strength 0 means all weights=1; strength 1 reproduces Exp(1) v0.3."""
    if not 0 <= strength <= 1 or not np.isfinite(exponential_draws).all() or (exponential_draws<=0).any():
        raise ValueError('Bad perturbation strength or film draws')
    w=(1.0-strength)+strength*exponential_draws
    return np.maximum(w,1e-12)


def baseline_table(data)->pd.DataFrame:
    rows=[]
    for measure in MEASURES:
        b=data['baseline'][measure]
        for band in BANDS:
            rows.append({'measure':measure,'annual_reference_mode':'full_sample',
                         **class_snapshot(b['raw_slopes'],b['centered_slopes'],band),
                         'median_raw_slope':float(np.median(b['raw_slopes'])),
                         'median_centered_slope':float(np.median(b['centered_slopes']))})
    return pd.DataFrame(rows)


def perturbation_audit(data, reps:int, seed:int, strengths=STRENGTHS,
                       reest_strengths=(0.25,1.0)):
    if reps<10: raise ValueError('At least 10 replicates required')
    ns=len(data['master']); n=data['n_actors']; aid=data['actor_code']; x=data['x']
    film_idx=data['film_idx']; y=data['y']
    a_year=data['actor_year_code']; m_year=data['master_year_code']
    rng=np.random.default_rng(seed); all_rows=[]; diag=[]
    for rep in range(reps):
        # Using the same underlying film draws for all strength settings
        # creates a paired perturbation comparison rather than independent noise.
        e=np.maximum(rng.exponential(1.0,size=ns),1e-12)
        for strength in strengths:
            f_w=positive_film_weights(e,float(strength))
            a_w=f_w[film_idx]
            if not np.isfinite(a_w).all() or (a_w<=0).any():
                raise AssertionError('Actor film lost weight')
            diag.append({'replicate':rep,'strength':strength,'n_actors':n,
                         'n_film_records_original':ns,
                         'n_linked_films_original':data['n_linked_films'],
                         'min_positive_film_weight':float(f_w.min()),
                         'max_film_weight':float(f_w.max()),
                         'canonical_film_effective_n':float(f_w.sum()**2/np.dot(f_w,f_w))})
            for measure in MEASURES:
                raw=weighted_slopes(aid,x,y[measure+'_score'],a_w,n)
                centered=weighted_slopes(aid,x,y[measure+'_centered'],a_w,n)
                modes=[('frozen_annual_reference',centered)]
                if float(strength) in reest_strengths:
                    adjusted=adjust_by_weighted_annual_reference(
                        f_w,y[measure+'_score'],a_year,data['canon'][measure+'_score'],
                        m_year,data['n_years'])
                    adj_re=weighted_slopes(aid,x,adjusted,a_w,n)
                    modes.append(('reestimated_annual_reference',adj_re))
                for mode,adj in modes:
                    if not (np.isfinite(raw).all() and np.isfinite(adj).all()):
                        raise AssertionError('Actor slope is nonfinite; cohort invariance failed')
                    for band in BANDS:
                        all_rows.append({'replicate':rep,'strength':float(strength),
                                         'measure':measure,'annual_reference_mode':mode,
                                         **class_snapshot(raw,adj,band),
                                         'median_raw_slope':float(np.median(raw)),
                                         'median_centered_slope':float(np.median(adj))})
    reps_df=pd.DataFrame(all_rows); diagnostics=pd.DataFrame(diag)
    if not reps_df.n_actors.eq(n).all() or not diagnostics.n_actors.eq(n).all():
        raise AssertionError('The frozen cohort was not maintained')
    return reps_df,diagnostics


def summarize_perturbations(rep_df:pd.DataFrame, baselines:pd.DataFrame)->pd.DataFrame:
    metrics=['pct_negative_raw','pct_negative_centered','delta_pct_negative',
             'pct_neutral_raw','pct_neutral_centered','median_raw_slope','median_centered_slope']
    out=[]
    for (strength,measure,mode,band), g in rep_df.groupby(
        ['strength','measure','annual_reference_mode','neutral_band_pts_per_decade'],sort=True):
        b=baselines[(baselines.measure==measure)&
                    (baselines.neutral_band_pts_per_decade==band)].iloc[0]
        for metric in metrics:
            vals=g[metric].to_numpy(dtype=float)
            point=float(b[metric])
            lo,med,hi=np.quantile(vals,[.025,.5,.975])
            out.append({'strength':float(strength),'measure':measure,
                        'annual_reference_mode':mode,'neutral_band_pts_per_decade':float(band),
                        'metric':metric,'full_sample_estimate':point,'resampling_median':float(med),
                        'resampling_p025':float(lo),'resampling_p975':float(hi),
                        'resampling_median_minus_estimate':float(med-point),
                        'full_sample_inside_resampling_percentiles':bool(lo<=point<=hi),
                        'replicates':len(vals),
                        'interpretation':'positive-film-weight sensitivity percentiles; NOT validated 95% confidence intervals'})
    return pd.DataFrame(out)


def build_metadata(ids,prior:pd.DataFrame)->pd.DataFrame:
    required=['person_id','first_release_year','n_films','observed_span_calendar_years','n_distinct_release_years']
    missing=set(required)-set(prior.columns)
    if missing: raise ValueError('Prior actor CSV missing '+str(sorted(missing)))
    if prior.person_id.astype(str).duplicated().any():raise ValueError('Duplicate prior person IDs')
    indexed=prior.set_index(prior.person_id.astype(str)).reindex(ids)
    if indexed[required[1:]].isna().any().any():
        raise ValueError('Frozen actor metadata has missing values')
    out=pd.DataFrame({'person_id':ids.astype(str),
                      'first_release_year':indexed.first_release_year.to_numpy(dtype=int),
                      'n_films':indexed.n_films.to_numpy(dtype=int),
                      'observed_span_calendar_years':indexed.observed_span_calendar_years.to_numpy(dtype=int),
                      'n_distinct_release_years':indexed.n_distinct_release_years.to_numpy(dtype=int)})
    if (out.n_films<5).any() or (out.observed_span_calendar_years<10).any():
        raise ValueError('Actor metadata inconsistent with robust cohort')
    out['entry_decade']=(out.first_release_year//10)*10
    out['entry_group']=np.where(out.first_release_year<1990,'1970s–1980s','1990s–2010s')
    out['film_support_band']=pd.cut(out.n_films,[0,7,14,np.inf],labels=['5–7','8–14','15+']).astype(str)
    out['span_band']=pd.cut(out.observed_span_calendar_years,[0,14,19,29,np.inf],
                            labels=['10–14','15–19','20–29','30+']).astype(str)
    if out[['film_support_band','span_band']].eq('nan').any().any():
        raise ValueError('Bad support band assignment')
    return out


def cohort_sensitivity(metadata:pd.DataFrame,baseline:dict,min_per_group=10):
    """Descriptive early/later comparison standardized to pooled shared support cells.

    Both groups are standardized to a common pooled film-count/span distribution,
    conditional on >=min_per_group actors in each of the compared groups in each cell.
    The adjustment does not equalize genres, history, employment selection, etc.
    """
    meta=metadata.copy()
    table=[]; cells=[]; matched=[]
    for measure in MEASURES:
        b=baseline[measure]
        for key in ('raw','centered'):
            slope=b['raw_slopes'] if key=='raw' else b['centered_slopes']
            meta['_neg']=np.asarray(slope)<0
            meta['_slope']=np.asarray(slope)
            decade_summary=(meta.groupby('entry_decade',sort=True,observed=True)
                            .agg(n_actors=('person_id','size'),pct_negative=('_neg','mean'),
                                 median_slope=('_slope','median')).reset_index())
            for row in decade_summary.itertuples():
                table.append({'measure':measure,'scale':key,'entry_decade':int(row.entry_decade),
                              'n_actors':int(row.n_actors),'pct_negative':float(row.pct_negative*100),
                              'median_slope':float(row.median_slope)})
            grp=meta.groupby(['entry_group','film_support_band','span_band'],observed=True,sort=True)
            ag=grp.agg(n=('person_id','size'),neg_rate=('_neg','mean')).reset_index()
            for row in ag.itertuples():
                cells.append({'measure':measure,'scale':key,'entry_group':row.entry_group,
                              'film_support_band':row.film_support_band,'span_band':row.span_band,
                              'n_actors':int(row.n),'pct_negative':float(100*row.neg_rate)})
            wide=ag.pivot(index=['film_support_band','span_band'],columns='entry_group',values=['n','neg_rate'])
            early,late='1970s–1980s','1990s–2010s'
            if (('n',early) not in wide.columns or ('n',late) not in wide.columns):
                matched.append({'measure':measure,'scale':key,'status':'INSUFFICIENT_GROUPS',
                                'early_n':0,'late_n':0,'common_cells':0,'pooled_n':0,
                                'early_unadjusted_pct':None,'later_unadjusted_pct':None,
                                'early_standardized_pct':None,'later_standardized_pct':None,
                                'early_minus_later_pp':None})
                continue
            g=wide[(wide[('n',early)]>=min_per_group)&(wide[('n',late)]>=min_per_group)].copy()
            if len(g)==0:
                matched.append({'measure':measure,'scale':key,'status':'NO_COMMON_SUPPORT',
                                'early_n':0,'late_n':0,'common_cells':0,'pooled_n':0,
                                'early_unadjusted_pct':None,'later_unadjusted_pct':None,
                                'early_standardized_pct':None,'later_standardized_pct':None,
                                'early_minus_later_pp':None})
                continue
            support_e=float(g[('n',early)].sum());support_l=float(g[('n',late)].sum())
            weights=(g[('n',early)]+g[('n',late)]).to_numpy(dtype=float)
            weights/=weights.sum()
            rate_e=g[('neg_rate',early)].to_numpy(dtype=float)
            rate_l=g[('neg_rate',late)].to_numpy(dtype=float)
            pct_e=100*float(np.dot(weights,rate_e))
            pct_l=100*float(np.dot(weights,rate_l))
            matched.append({'measure':measure,'scale':key,'status':'DESCRIPTIVE_COMMON_SUPPORT',
                            'early_n':int(support_e),'late_n':int(support_l),
                            'common_cells':len(g),'pooled_n':int(support_e+support_l),
                            'early_unadjusted_pct':100*float(np.dot(g[('n',early)],rate_e)/support_e),
                            'later_unadjusted_pct':100*float(np.dot(g[('n',late)],rate_l)/support_l),
                            'early_standardized_pct':pct_e,'later_standardized_pct':pct_l,
                            'early_minus_later_pp':pct_e-pct_l,
                            'min_per_group_per_cell':min_per_group,
                            'method':'common-support direct standardization by pooled cell counts'})
    return pd.DataFrame(table),pd.DataFrame(cells),pd.DataFrame(matched)


def plot_perturbation_sensitivity(summary:pd.DataFrame,out:Path):
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),sharey=False)
    for ax,measure in zip(axs,MEASURES):
        s=summary[(summary.measure==measure)&(summary.annual_reference_mode=='frozen_annual_reference')&
                  (summary.neutral_band_pts_per_decade==0)&(summary.metric=='delta_pct_negative')].sort_values('strength')
        x=s.strength.to_numpy(dtype=float)
        ax.errorbar(x,s.resampling_median.to_numpy(dtype=float),
                    yerr=[s.resampling_median.to_numpy(dtype=float)-s.resampling_p025.to_numpy(dtype=float),
                          s.resampling_p975.to_numpy(dtype=float)-s.resampling_median.to_numpy(dtype=float)],
                    capsize=4,marker='o',linestyle='-')
        if len(s):
            ax.axhline(s.full_sample_estimate.iloc[0],linestyle='--',linewidth=1.2,
                       label=f'Original estimate: {s.full_sample_estimate.iloc[0]:+.2f} pp')
        ax.axhline(0,color='black',linestyle=':',linewidth=.8)
        ax.set_xticks(x,[f'{v:g}' for v in x]);ax.set_xlabel('Exponential-weight mixture strength')
        ax.set_ylabel('Centered minus raw: negative slope prevalence (pp)')
        ax.set_title(measure.capitalize());ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Film-weight perturbation sensitivity (2.5–97.5% percentile bars, NOT confidence intervals)')
    fig.tight_layout();fig.savefig(out/'01_perturbation_strength_sensitivity.png',dpi=200);plt.close(fig)


def plot_median_displacement(summary:pd.DataFrame,out:Path):
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    for ax,measure in zip(axs,MEASURES):
        s=summary[(summary.measure==measure)&(summary.annual_reference_mode=='frozen_annual_reference')&
                  (summary.neutral_band_pts_per_decade==0)]
        for metric,label in [('pct_negative_raw','Raw'),('pct_negative_centered','Centered'),
                             ('delta_pct_negative','Difference')]:
            g=s[s.metric==metric].sort_values('strength')
            ax.plot(g.strength,g.resampling_median_minus_estimate,marker='o',label=label)
        ax.axhline(0,color='black',linestyle='--',linewidth=.9)
        ax.set_xlabel('Film-weight mixture strength');ax.set_ylabel('Resampling median minus full estimate (pp)')
        ax.set_title(measure.capitalize());ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Resampling displacement at different perturbation strengths')
    fig.tight_layout();fig.savefig(out/'02_resampling_centering_diagnostic.png',dpi=200);plt.close(fig)


def plot_neutral_band(baselines:pd.DataFrame,out:Path):
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    for ax,measure in zip(axs,MEASURES):
        s=baselines[baselines.measure==measure].sort_values('neutral_band_pts_per_decade')
        xs=np.arange(len(s));barw=.38
        a=ax.bar(xs-barw/2,s.pct_negative_raw,width=barw,label='Raw RT')
        b=ax.bar(xs+barw/2,s.pct_negative_centered,width=barw,label='Year-centered RT')
        ax.bar_label(a,fmt='%.1f%%',padding=3,fontsize=9)
        ax.bar_label(b,fmt='%.1f%%',padding=3,fontsize=9)
        ax.set_xticks(xs,['Exact sign (0)', 'Neutral ±1 pt/decade'])
        ax.set_ylim(0,80);ax.set_ylabel('Actors classified as declining (%)')
        ax.set_title(measure.capitalize());ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Near-flat slope classification sensitivity (frozen actors, full sample)')
    fig.tight_layout();fig.savefig(out/'03_neutral_band_sensitivity.png',dpi=200);plt.close(fig)


def plot_common_support(matched:pd.DataFrame,out:Path):
    d=matched[(matched.scale=='centered')&(matched.status=='DESCRIPTIVE_COMMON_SUPPORT')]
    if len(d)!=2:return
    fig,ax=plt.subplots(figsize=(8,4.6));xs=np.arange(2); width=.35
    early=d.set_index('measure').reindex(MEASURES).early_standardized_pct.to_numpy(dtype=float)
    late=d.set_index('measure').reindex(MEASURES).later_standardized_pct.to_numpy(dtype=float)
    a=ax.bar(xs-width/2,early,width,label='1970s–1980s entry')
    b=ax.bar(xs+width/2,late,width,label='1990s–2010s entry')
    ax.bar_label(a,fmt='%.1f%%',padding=3);ax.bar_label(b,fmt='%.1f%%',padding=3)
    ax.set_xticks(xs,['Critic','Audience']);ax.set_ylabel('Adjusted negative-slope prevalence (%)')
    ax.set_ylim(0,90);ax.grid(axis='y',alpha=.2);ax.legend()
    ax.set_title('Shared-support standardized comparison: matched film-count and span bands\nDescriptive only; pooling restricted to cells with ≥10 actors in each entry group')
    fig.tight_layout();fig.savefig(out/'04_common_support_cohort_comparison.png',dpi=200);plt.close(fig)


def plot_entry_decades(decades:pd.DataFrame,out:Path):
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    for ax,measure in zip(axs,MEASURES):
        g=decades[(decades.measure==measure)&(decades.scale=='centered')].sort_values('entry_decade')
        ax.plot(g.entry_decade,g.pct_negative,marker='o')
        ax.axhline(50,color='black',linestyle='--',linewidth=.8)
        for row in g.itertuples():ax.annotate(f'n={row.n_actors}',(row.entry_decade,row.pct_negative),
                                             xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
        ax.set_ylim(30,85);ax.set_ylabel('Year-centered negative-slope prevalence (%)')
        ax.set_xlabel('Decade of first observed film');ax.grid(axis='y',alpha=.2)
        ax.set_title(measure.capitalize())
    fig.suptitle('Career-entry heterogeneity (unmatched observed proportions; contextual)')
    fig.tight_layout();fig.savefig(out/'05_entry_decade_context.png',dpi=200);plt.close(fig)


def main(args):
    root=Path(args.repo_root).expanduser().resolve()
    master_path=Path(args.master).expanduser().resolve() if args.master else root/MASTER_REL
    bridge_path=Path(args.bridge).expanduser().resolve() if args.bridge else root/BRIDGE_REL
    prior_path=Path(args.prior_actor_csv).expanduser().resolve() if args.prior_actor_csv else root/PRIOR_REL
    out=Path(args.output).expanduser().resolve() if args.output else root/OUT_REL
    if not master_path.exists() or not bridge_path.exists() or not prior_path.exists():
        raise FileNotFoundError('Require canonical master, Phase 5L bridge and v0.2 frozen actor CSV. '
                                f'Missing: {[str(p) for p in (master_path,bridge_path,prior_path) if not p.exists()]}')
    out.mkdir(parents=True,exist_ok=True)
    master=load_frame(master_path); bridge=load_frame(bridge_path)
    data=prepare(master,bridge,prior_path,require_frozen=not args.allow_noncanonical_test)
    prior=pd.read_csv(prior_path,low_memory=False)
    meta=build_metadata(data['ids'],prior)
    if meta.person_id.nunique()!=data['n_actors']:raise AssertionError('Cohort IDs inconsistent')
    baselines=baseline_table(data)
    decades,cells,matched=cohort_sensitivity(meta,data['baseline'],args.min_common_cell)
    reest=STRENGTHS if args.reestimate_all else (0.25,1.0)
    if args.skip_reestimation:reest=()
    rep_df,diag=perturbation_audit(data,args.reps,args.seed,reest_strengths=reest)
    summary_df=summarize_perturbations(rep_df,baselines)
    baselines.to_csv(out/'neutral_band_baseline.csv',index=False)
    rep_df.to_csv(out/'perturbation_replicates.csv',index=False)
    diag.to_csv(out/'film_weight_diagnostics.csv',index=False)
    summary_df.to_csv(out/'perturbation_percentile_summary.csv',index=False)
    decades.to_csv(out/'entry_decade_results.csv',index=False)
    cells.to_csv(out/'entry_support_cell_counts.csv',index=False)
    matched.to_csv(out/'common_support_cohort_comparison.csv',index=False)
    meta.to_csv(out/'frozen_cohort_metadata.csv',index=False)
    plot_perturbation_sensitivity(summary_df,out)
    plot_median_displacement(summary_df,out)
    plot_neutral_band(baselines,out)
    plot_common_support(matched,out)
    plot_entry_decades(decades,out)
    baseline_report={}
    for m in MEASURES:
        b=baselines[(baselines.measure==m)&(baselines.neutral_band_pts_per_decade==0)].iloc[0]
        bn=baselines[(baselines.measure==m)&(baselines.neutral_band_pts_per_decade==1)].iloc[0]
        baseline_report[m]={'raw_negative_pct':float(b.pct_negative_raw),
                            'centered_negative_pct':float(b.pct_negative_centered),
                            'adjustment_effect_pp':float(b.delta_pct_negative),
                            'negative_pct_raw_with_neutral_1':float(bn.pct_negative_raw),
                            'negative_pct_adjusted_with_neutral_1':float(bn.pct_negative_centered),
                            'neutral_pct_adjusted_with_band_1':float(bn.pct_neutral_centered)}
    summary={
        'version':'0.4','status':'PASS_FIXED_COHORT_PERTURBATION_AND_COHORT_AUDIT',
        'generated_utc':pd.Timestamp.now(tz='UTC').isoformat(),
        'source_master':str(master_path),'source_bridge':str(bridge_path),'source_prior_actor_csv':str(prior_path),
        'source_master_sha256':sha256(master_path),'source_bridge_sha256':sha256(bridge_path),
        'source_prior_actor_sha256':sha256(prior_path),
        'n_canonical_films':int(len(master)),'n_actors':int(data['n_actors']),
        'n_actor_film_credits':int(len(data['sub'])),'n_linked_films':int(data['n_linked_films']),
        'original_v02_parity':data['prior_status'],
        'n_actors_min_replicate':int(rep_df.n_actors.min()),
        'n_actors_max_replicate':int(rep_df.n_actors.max()),
        'fixed_cohort_in_all_replicates':bool(rep_df.n_actors.eq(data['n_actors']).all()),
        'strengths':list(STRENGTHS),'weight_formula':'w=(1-strength)+strength*Exp(1)',
        'reestimated_annual_strengths':list(reest),'n_reps_per_strength':args.reps,'seed':args.seed,
        'neutral_bands_pts_per_decade':list(BANDS),
        'min_support_actors_per_entry_group_per_cell':args.min_common_cell,
        'matched_cohort_comparison_status':sorted(matched.status.unique().tolist()),
        'baseline':baseline_report,
        'interpretation_limits':[
            'Resampling percentiles are sensitivity summaries; do not report as conventional frequentist confidence intervals.',
            'Mixture strengths are perturbation tuning choices, not fitted uncertainty levels.',
            'Negative/neutral classifications depend on an arbitrary descriptive slope threshold.',
            'Stratification uses first OBSERVED film decade, film counts and observed span, not true professional debut.',
            'Common-support direct standardization removes marginal cell-composition differences only within retained cells, and does not establish causal actor aging effects.',
            'Shared films make credited actor observations statistically dependent; film weights are shared across actor credits.',
            'Retrospective RT scores, unmeasured genres, production, career selection and censoring remain limitations.',
            'The canonical master, Phase 5L bridge and v0.2 actor results are never overwritten.'
        ]
    }
    (out/'analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    lines=[
        'DMC CHAPTER 3 — ACTOR TRAJECTORY STATISTICAL AUDIT v0.4',
        f'STATUS: {summary["status"]}',
        f'Canonical unique films: {len(master):,}; frozen actors: {data["n_actors"]:,}; actor film rows: {len(data["sub"]):,}',
        f'Frozen actor parity with v0.2: {data["prior_status"]}',
        f'Perturbation strengths: {list(STRENGTHS)}; {args.reps:,} replicates per strength; reestimated annual means for {list(reest)}',
    ]
    for measure in MEASURES:
        b=baseline_report[measure]
        lines.append(f'{measure}: raw negative {b["raw_negative_pct"]:.2f}%; centered negative {b["centered_negative_pct"]:.2f}%; '
                     f'delta {b["adjustment_effect_pp"]:+.2f} pp')
        lines.append(f'  neutral ±1 point/decade: raw negative {b["negative_pct_raw_with_neutral_1"]:.2f}%; '
                     f'centered negative {b["negative_pct_adjusted_with_neutral_1"]:.2f}%')
        g=summary_df[(summary_df.measure==measure)&(summary_df.annual_reference_mode=='frozen_annual_reference')&
                     (summary_df.neutral_band_pts_per_decade==0)&(summary_df.metric=='delta_pct_negative')]
        for row in g.sort_values('strength').itertuples():
            lines.append(f'  strength {row.strength:.2f}: median delta {row.resampling_median:+.2f} pp '
                         f'(2.5–97.5%: [{row.resampling_p025:+.2f}, {row.resampling_p975:+.2f}]; '
                         f'full sample {row.full_sample_estimate:+.2f})')
    lines.extend(['Cohort comparisons require pooled common film-count/span support and remain descriptive.',
                  'Multiplier percentile bars are sensitivity diagnostics, NOT classical 95% confidence intervals.',
                  f'Figures: {len(list(out.glob("*.png")))}; outputs: {out}'])
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    return summary


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',required=True)
    p.add_argument('--master',default='');p.add_argument('--bridge',default='')
    p.add_argument('--prior-actor-csv',default='');p.add_argument('--output',default='')
    p.add_argument('--reps',type=int,default=500)
    p.add_argument('--seed',type=int,default=43)
    p.add_argument('--min-common-cell',type=int,default=10)
    p.add_argument('--reestimate-all',action='store_true')
    p.add_argument('--skip-reestimation',action='store_true')
    p.add_argument('--allow-noncanonical-test',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    if args.reps<10:p.error('--reps must be at least 10')
    if args.min_common_cell<2:p.error('--min-common-cell must be at least 2')
    if args.reestimate_all and args.skip_reestimation:p.error('Choose only one annual reestimation option')
    return args

if __name__=='__main__':
    main(parse_args())
