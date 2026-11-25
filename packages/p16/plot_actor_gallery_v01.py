#!/usr/bin/env python3
"""DMC Chapter 3 Actor Reception Plot Gallery v0.1.

Data: canonical US theatrical master 1970–Apr 12 2023 + Phase 5L v0.2 actor-film bridge.
Actual observed movie RT critic and audience scores, not evaluations of actor performances.
Plot source data are retrospective. Never changes original inputs.

Usage:
 python plot_actor_gallery_v01.py --repo-root C:/.../dmc-film-reception-thesis
 python plot_actor_gallery_v01.py --actor-summary-only /path/all_actors_first_last_and_ols_slopes.csv --output-dir out
"""
from __future__ import annotations
import argparse, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from career_v01_reference import build_panel, load_frame

MASTER_REL = Path('data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
BRIDGE_REL = Path('reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz')
SUMMARY_REL = Path('reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv')
OUT_REL = Path('reports/chapter3/actor_plot_gallery_v01')
SCORES = [('critic_score','Critic'),('audience_score','Audience')]


def safe_number(value):
    x = float(value)
    return x if np.isfinite(x) else None


def slope_cohort(profiles: pd.DataFrame):
    required = {'person_id','n_films','n_distinct_release_years',
                'critic_score_slope_per_decade','audience_score_slope_per_decade'}
    missing = required - set(profiles.columns)
    if missing: raise ValueError(f'Actor summary lacks: {sorted(missing)}')
    p = profiles.loc[(profiles.n_films>=3)&(profiles.n_distinct_release_years>=3)].copy()
    for col,_ in SCORES:
        s = f'{col}_slope_per_decade'
        p[s] = pd.to_numeric(p[s], errors='coerce')
    return p


def save_plot(fig, output:Path, dpi=190):
    fig.savefig(output, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def slope_plots(profiles:pd.DataFrame, output: Path):
    """Actual source CSV available in this conversation; these can be generated now."""
    cohort = slope_cohort(profiles)
    for score,label in SCORES:
        field = f'{score}_slope_per_decade'
        d = cohort.loc[cohort[field].notna()].sort_values(field)
        s = d[field].to_numpy(dtype=float)
        lo,hi = np.percentile(s,[1,99])
        central = s[(s>=lo)&(s<=hi)]
        # Sorted rank: scatter, not connected points. Trim visible extremes only.
        fig,ax=plt.subplots(figsize=(9.4,5.0))
        ax.scatter(np.arange(1,len(s)+1), np.clip(s,lo,hi), s=4,alpha=.4)
        ax.axhline(0,ls='--',linewidth=1)
        ax.set(xlabel='Actors ranked by fitted slope (ascending)', ylabel='Score change per decade',
               title=f'{label} career slopes — all {len(s):,} eligible actors\n'
                     'Points clipped to 1st–99th percentiles for display only')
        ax.grid(alpha=.18)
        save_plot(fig,output/f'03_{score}_slope_rank_scatter.png')
        fig,ax=plt.subplots(figsize=(9.4,5.0))
        ax.hist(central,bins=55)
        ax.axvline(0,ls='--',linewidth=1)
        ax.axvline(float(np.median(s)),ls=':',linewidth=1.5,label=f'Median = {np.median(s):+.2f} pts/decade')
        ax.set(xlabel='OLS score change (points per decade)',ylabel='Actors',
               title=f'{label} slope distribution — all {len(s):,} eligible actors\n'
                     f'Histogram shows central 98% (full population summarized)')
        ax.grid(axis='y',alpha=.18)
        ax.legend()
        save_plot(fig,output/f'03_{score}_slope_histogram.png')
        fig,ax=plt.subplots(figsize=(8.8,5.1))
        ax.scatter(d.n_films,np.clip(s,lo,hi),s=7,alpha=.25)
        ax.axhline(0,ls='--',linewidth=1)
        ax.set(xlabel='Number of observed films per actor',ylabel='OLS score change (points per decade)',
               title=f'{label} fitted slopes vs. film counts (N={len(s):,})\n'
                     'Slope values clipped at 1st–99th percentiles for display only')
        ax.grid(alpha=.18)
        save_plot(fig,output/f'03_{score}_slope_vs_filmcount_scatter.png')
    # Paired actor slope scatter.
    d=cohort[['critic_score_slope_per_decade','audience_score_slope_per_decade']].dropna()
    if len(d):
        q=d.quantile([.01,.99]); a=d.iloc[:,0].clip(q.iloc[0,0],q.iloc[1,0]); b=d.iloc[:,1].clip(q.iloc[0,1],q.iloc[1,1])
        fig,ax=plt.subplots(figsize=(7.5,6.2))
        ax.scatter(a,b,s=9,alpha=.22)
        ax.axhline(0,ls='--',linewidth=1); ax.axvline(0,ls='--',linewidth=1)
        r=d.iloc[:,0].corr(d.iloc[:,1])
        ax.set(xlabel='Critic slope (score points/decade)',ylabel='Audience slope (score points/decade)',
               title=f'Paired actor career slopes (N={len(d):,}; Pearson r={r:.3f})\n'
                     'Coordinates clipped for display only')
        ax.grid(alpha=.18)
        save_plot(fig,output/'03_paired_critic_audience_slopes_scatter.png')
    return {
        'slope_eligible_actors_strict_three_distinct_years':int(len(cohort)),
        **{f'{score}_slope_n':int(cohort[f'{score}_slope_per_decade'].notna().sum()) for score,_ in SCORES},
        **{f'{score}_slope_median_per_decade':safe_number(cohort[f'{score}_slope_per_decade'].median()) for score,_ in SCORES},
        **{f'{score}_slope_negative_pct':safe_number(100*(cohort[f'{score}_slope_per_decade']<0).mean()) for score,_ in SCORES},
    }


def add_film_order(panel: pd.DataFrame):
    p=panel.sort_values(['person_id','decimal_year','film_key'],kind='stable').copy()
    if p.duplicated(['person_id','film_key']).any():
        raise ValueError('Duplicate actor–film rows after canonical merge')
    p['film_number']=p.groupby('person_id',sort=False).cumcount()+1
    p['first_observed_decimal_year']=p.groupby('person_id').decimal_year.transform('min')
    p['career_elapsed_years']=p.decimal_year-p.first_observed_decimal_year
    p['career_year_bin']=np.floor(p.career_elapsed_years+1e-10).astype(int)
    return p


def film_number_plots(p:pd.DataFrame,out:Path, min_support:int):
    rows=[]
    for score,label in SCORES:
        d=p[['person_id','film_number',score]].dropna()
        per_num=d.groupby('film_number',sort=True).agg(mean=(score,'mean'),median=(score,'median'),n=('person_id','nunique')).reset_index()
        per_num.insert(0,'measure',label.lower()); rows.append(per_num)
        fig,ax=plt.subplots(figsize=(10.3,5.5))
        # Deterministic subsample to prevent unnecessarily massive rasterization.
        sample=d.sample(n=min(len(d),65000),random_state=123)
        ax.scatter(sample.film_number,sample[score],alpha=.045,s=5,label='Actor–film points (up to 65,000)')
        good=per_num[per_num.n>=min_support]
        ax.plot(good.film_number,good['mean'],linewidth=2.3,marker='o',markersize=2.5,label=f'Mean score; ≥{min_support} actors at film number')
        ax.set(xlabel='Film number in observed actor career (1 = earliest observed)',ylabel='Film RT score (0–100)',ylim=(-2,102),
               title=f'Actor-associated {label.lower()} scores by sequential film number')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(alpha=.18); ax.legend()
        save_plot(fig,out/f'01_{score}_vs_film_number.png')
    pd.concat(rows).to_csv(out/'film_number_score_summary.csv',index=False)


def elapsed_career_plots(p:pd.DataFrame,out:Path,min_support:int):
    rows=[]
    for score,label in SCORES:
        d=p[['person_id','career_elapsed_years','career_year_bin',score]].dropna()
        # Average within person-year first, then equally across actors.
        per_actor_year=d.groupby(['person_id','career_year_bin'],as_index=False)[score].mean()
        by_year=per_actor_year.groupby('career_year_bin').agg(mean=(score,'mean'),n_actors=('person_id','nunique')).reset_index()
        by_year.insert(0,'measure',label.lower());rows.append(by_year)
        sample=d.sample(n=min(65000,len(d)),random_state=242)
        fig,ax=plt.subplots(figsize=(10.3,5.5))
        ax.scatter(sample.career_elapsed_years,sample[score],s=5,alpha=.045,label='Actor–film points (up to 65,000)')
        keep=by_year[by_year.n_actors>=min_support]
        ax.plot(keep.career_year_bin,keep['mean'],marker='o',markersize=3,linewidth=2,label=f'Equal actor-year mean (≥{min_support} actors)')
        ax.set(xlabel='Years since actor’s earliest observed film',ylabel='Film RT score (0–100)',ylim=(-2,102),
               title=f'Actor-associated {label.lower()} scores over observed career elapsed time')
        ax.grid(alpha=.18);ax.legend()
        save_plot(fig,out/f'02_{score}_vs_career_elapsed_years.png')
    pd.concat(rows).to_csv(out/'career_elapsed_score_summary.csv',index=False)


def calendar_year_plots(p:pd.DataFrame,out:Path,min_support:int):
    rows=[]
    for score,label in SCORES:
        d=p[['person_id','release_year',score]].dropna()
        per_actor_year=d.groupby(['person_id','release_year'],as_index=False)[score].mean()
        y=per_actor_year.groupby('release_year').agg(mean=(score,'mean'),n_actors=('person_id','nunique')).reset_index()
        y.insert(0,'measure',label.lower());rows.append(y)
        sample=d.sample(n=min(65000,len(d)),random_state=341)
        fig,ax=plt.subplots(figsize=(10.3,5.5))
        ax.scatter(sample.release_year,sample[score],s=5,alpha=.035,label='Actor–film points (up to 65,000)')
        good=y[y.n_actors>=min_support]
        ax.plot(good.release_year,good['mean'],linewidth=2,label='Equal actor-year mean')
        ax.set(xlabel='Film theatrical release year',ylabel='Film RT score (0–100)',ylim=(-2,102),
               title=f'Actor-associated {label.lower()} scores by calendar year')
        ax.grid(alpha=.18);ax.legend()
        save_plot(fig,out/f'02_{score}_vs_calendar_year.png')
    pd.concat(rows).to_csv(out/'calendar_year_score_summary.csv',index=False)


def top15_plots(p:pd.DataFrame, out:Path, top_n:int):
    actors=(p.groupby(['person_id','actor_name'],as_index=False)
             .agg(n_films=('film_key','nunique'))
             .sort_values(['n_films','actor_name','person_id'],ascending=[False,True,True])
             .head(top_n).copy())
    if len(actors)==0: raise ValueError('No actor credits available for top-actor plots')
    rows=[]
    for score,label in SCORES:
        fig,ax=plt.subplots(figsize=(13,7.3))
        for _,a in actors.iterrows():
            d=p.loc[p.person_id==a.person_id].sort_values(['decimal_year','film_key'])
            xx=d.decimal_year.to_numpy(dtype=float)
            yy=d[score].to_numpy(dtype=float)
            valid=np.isfinite(xx)&np.isfinite(yy)
            if valid.sum()<2 or np.unique(xx[valid]).size<2: continue
            xx=xx[valid]; yy=yy[valid]
            slope=np.polyfit(xx-xx.min(), yy,1)[0]*10
            line,=ax.plot(xx,yy,marker='.',markersize=4,linewidth=.85,alpha=.55,
                          label=f'{a.actor_name} ({int(a.n_films)} films; {slope:+.1f}/decade)')
            fit=np.polyfit(xx-xx.min(), yy,1)
            ax.plot([xx.min(),xx.max()],np.polyval(fit,[0,xx.max()-xx.min()]),
                    linestyle='--',linewidth=1.5,alpha=.8,color=line.get_color())
            rows.append({'person_id':a.person_id,'actor_name':a.actor_name,
                         'n_films_in_corpus':int(a.n_films),'measure':label.lower(),
                         'slope_per_decade':float(slope),
                         'first_year':int(d.release_year.min()),'last_year':int(d.release_year.max()),
                         'first_critic_score':int(d.critic_score.iloc[0]),
                         'first_audience_score':int(d.audience_score.iloc[0])})
        ax.set(xlabel='Film theatrical release year',ylabel='Film RT score (0–100)',ylim=(-2,102),
               title=f'Top {len(actors)} most prolific actors: observed {label.lower()} score trajectories\n'
                     'Solid = film-to-film scores; dashed = actor-specific linear trend')
        ax.grid(alpha=.18)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=8,frameon=False)
        save_plot(fig,out/f'04_top{len(actors)}_{score}_film_trajectories.png',dpi=200)
    actors.to_csv(out/'top15_actor_selection.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'top15_actor_slope_details.csv',index=False)
    p.loc[p.person_id.isin(actors.person_id),['person_id','actor_name','film_key','film_title','release_year','decimal_year','film_number','critic_score','audience_score']].to_csv(out/'top15_actor_film_points.csv',index=False)
    return actors


def run(args):
    out=Path(args.output_dir).expanduser().resolve() if args.output_dir else (Path(args.repo_root).resolve()/OUT_REL if args.repo_root else Path.cwd()/'actor_plot_gallery_v01')
    out.mkdir(parents=True,exist_ok=True)
    if args.actor_summary_only:
        prof=load_frame(Path(args.actor_summary_only))
        summary=slope_plots(prof,out)
        summary['run_mode']='actor_summary_only'
        summary['film_by_film_plots_created']=False
        summary['limitation']='No film-level bridge in uploaded files. Film-number, time and 15-actor plots require local master and Phase 5L bridge.'
    else:
        if not args.repo_root: raise ValueError('--repo-root is required unless --actor-summary-only is provided')
        repo=Path(args.repo_root).expanduser().resolve()
        master=Path(args.master).expanduser().resolve() if args.master else repo/MASTER_REL
        bridge=Path(args.bridge).expanduser().resolve() if args.bridge else repo/BRIDGE_REL
        if not master.exists(): raise FileNotFoundError(f'Missing canonical master: {master}')
        if not bridge.exists(): raise FileNotFoundError(f'Missing Phase 5L bridge: {bridge}')
        panel,audit=build_panel(load_frame(master),load_frame(bridge))
        p=add_film_order(panel)
        print(f'Linked actor-film rows: {len(p):,}; actors: {p.person_id.nunique():,}; films: {p.film_key.nunique():,}')
        expected_summary=Path(args.actor_summary).expanduser().resolve() if args.actor_summary else repo/SUMMARY_REL
        if expected_summary.exists():
            prof=load_frame(expected_summary)
            # Strong parity on full master data if the same actor population is loaded.
            if len(prof)!=p.person_id.nunique():
                raise ValueError(f'Actor count mismatch: old summary {len(prof):,}, new panel {p.person_id.nunique():,}. Check data snapshot.')
            n=p.groupby('person_id').film_key.nunique().rename('new_n_films')
            check=prof[['person_id','n_films']].merge(n,on='person_id',validate='one_to_one')
            if len(check)!=len(prof) or (check.n_films!=check.new_n_films).any():
                raise ValueError('Actor film-count parity failure against prior Chapter 3 actor summary')
        else:
            from career_v01_reference import career_table
            prof=career_table(panel)
        film_number_plots(p,out,args.min_support)
        elapsed_career_plots(p,out,args.min_support)
        calendar_year_plots(p,out,args.min_support)
        top=top15_plots(p,out,args.top_actors)
        summary=slope_plots(prof,out)
        summary.update({'run_mode':'complete','linked_actors':int(p.person_id.nunique()),
                        'linked_actor_film_rows':int(len(p)),'distinct_linked_films':int(p.film_key.nunique()),
                        'top_actors_selected':[{'name':r.actor_name,'films':int(r.n_films)} for _,r in top.iterrows()],
                        'source_join_audit':audit,'film_by_film_plots_created':True})
    summary['method_note'] = ('All slopes are simple OLS of the film score on release date. Actor is unit for slope distributions. '
                              'A film score is repeated across credited actors; plots are descriptive, noncausal, retrospective. '
                              'Career start/end are within-corpus; film order ties by canonical release date then stable film key. '
                              'All slope distributions require >=3 films in >=3 distinct release years.')
    (out/'analysis_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('WROTE:',out)
    print('Eligible slopes:',summary['slope_eligible_actors_strict_three_distinct_years'])
    print('Figures:',len(list(out.glob('*.png'))))
    return summary


def get_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root')
    p.add_argument('--output-dir')
    p.add_argument('--master')
    p.add_argument('--bridge')
    p.add_argument('--actor-summary')
    p.add_argument('--actor-summary-only')
    p.add_argument('--top-actors',type=int,default=15)
    p.add_argument('--min-support',type=int,default=30)
    return p.parse_args()

if __name__=='__main__':
    run(get_args())
