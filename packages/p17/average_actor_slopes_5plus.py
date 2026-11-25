#!/usr/bin/env python3
"""DMC Chapter 3: all-actor mean within-actor OLS trend, >=5 DISTINCT films.

Fits an OLS slope for Critic Score and Audience Score across every eligible
actor's observed U.S. theatrical films. Then takes a simple arithmetic mean
of the actor-level slopes (each actor gets weight 1 regardless of n_films).

The average trend line shows an expected CHANGE in score relative to each
actor's own fitted level at his/her first observed year, not absolute RT score.
One common 0-10 career-year axis is used only to visualize the estimated
points-per-decade slope; it does NOT assert observation at all those years.

Sources:
  1. scored actor-film panel from prior Chapter 3 run; or
  2. canonical master parquet + Phase 5L person-film bridge; or
  3. prior per-actor OLS summary CSV (already calculated from all film rows).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from career_v01_reference import build_panel, calculate_slopes

MASTER = Path('data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
BRIDGE = Path('reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz')
PANEL = Path('reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz')
SUMMARY = Path('reports/chapter3/actor_career_trajectories_v01/all_actors_first_last_and_ols_slopes.csv')
OUTPUT = Path('reports/chapter3/average_actor_trends_5plus_v01')
SCORES = ('critic_score', 'audience_score')
REQUIRED_PANEL = ['person_id','film_key','actor_name','release_year','decimal_year','critic_score','audience_score']
REQUIRED_SUMMARY = ['person_id','actor_name','n_films','n_distinct_release_years',
                    'critic_score_slope_per_decade','audience_score_slope_per_decade']


def resolve(repo: Path, path: str | None, default: Path) -> Path:
    p = Path(path).expanduser() if path else default
    return (p if p.is_absolute() else repo / p).resolve()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_dataframe(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}')
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path)
    if path.name.lower().endswith(('.csv','.csv.gz')):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f'Unsupported input format: {path}')


def validate_panel(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_PANEL if c not in df.columns]
    if missing:
        raise ValueError(f'Actor-film panel missing columns: {missing}. Available: {list(df.columns)}')
    d = df[REQUIRED_PANEL].copy()
    for c in ('person_id','film_key','actor_name'):
        d[c] = d[c].astype('string').fillna('').str.strip()
    for c in ('release_year','decimal_year','critic_score','audience_score'):
        d[c] = pd.to_numeric(d[c], errors='coerce')
    if ((d.person_id == '') | (d.film_key == '')).any():
        raise ValueError('Empty person/film key(s) found; aborting rather than silently joining incorrectly.')
    if d[['release_year','decimal_year','critic_score','audience_score']].isna().any().any():
        raise ValueError('Panel contains missing date or target scores; inspect the canonical panel builder.')
    for sc in SCORES:
        if not d[sc].between(0,100).all():
            raise ValueError(f'{sc} has scores outside the documented 0..100 range')
    if not np.all(np.floor(d.release_year) == d.release_year):
        raise ValueError('release_year contains fractional values')
    if not np.all((d.decimal_year >= d.release_year) & (d.decimal_year < d.release_year+1)):
        raise ValueError('decimal_year inconsistent with release_year')
    dupe = d.duplicated(['person_id','film_key'],keep=False)
    if dupe.any():
        stat=d.loc[dupe].groupby(['person_id','film_key'])[['release_year','decimal_year','critic_score','audience_score']].nunique(dropna=False)
        if (stat>1).any().any():
            raise ValueError('Duplicate actor-film credits conflict in date or scores; do not average them.')
        d=d.drop_duplicates(['person_id','film_key'],keep='first')
    # Each distinct film counts once per actor, including multiple films in a single year.
    return d.sort_values(['person_id','decimal_year','film_key'], kind='stable').reset_index(drop=True)


def actor_slopes_from_panel(panel: pd.DataFrame) -> pd.DataFrame:
    d=validate_panel(panel)
    group=d.groupby('person_id',sort=False)
    attrs=group.agg(actor_name=('actor_name','first'), n_films=('film_key','nunique'),
                    n_distinct_release_years=('release_year','nunique'),
                    first_decimal_year=('decimal_year','min'),
                    last_decimal_year=('decimal_year','max')).reset_index()
    attrs['observed_span_years'] = attrs.last_decimal_year - attrs.first_decimal_year
    for score in SCORES:
        slopes=calculate_slopes(d, score).reset_index()
        attrs=attrs.merge(slopes[['person_id',f'{score}_slope_per_decade']],on='person_id',how='left',validate='one_to_one')
    return validate_summary(attrs)


def validate_summary(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_SUMMARY if c not in df.columns]
    if missing:
        raise ValueError(f'Actor OLS summary missing columns: {missing}. Available: {list(df.columns)}')
    keep = REQUIRED_SUMMARY + (["observed_span_years"] if 'observed_span_years' in df.columns else [])
    d = df[keep].copy()
    d['person_id'] = d.person_id.astype('string').fillna('').str.strip()
    d['actor_name'] = d.actor_name.astype('string').fillna('').str.strip()
    if d.person_id.eq('').any() or d.person_id.duplicated().any():
        raise ValueError('Blank/duplicate actor IDs in OLS summary.')
    for c in ['n_films','n_distinct_release_years']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    if d[['n_films','n_distinct_release_years']].isna().any().any():
        raise ValueError('Missing film count/year count in summary.')
    if (d.n_films<1).any() or (d.n_distinct_release_years<1).any():
        raise ValueError('Invalid film count/year count in summary.')
    for score in SCORES:
        d[f'{score}_slope_per_decade'] = pd.to_numeric(d[f'{score}_slope_per_decade'], errors='coerce')
    if 'observed_span_years' in d.columns:
        d['observed_span_years'] = pd.to_numeric(d.observed_span_years, errors='coerce')
    return d.sort_values('person_id').reset_index(drop=True)


def cohort_and_stats(df: pd.DataFrame, min_films: int = 5) -> tuple[pd.DataFrame, list[dict]]:
    if min_films < 5:
        raise ValueError('This experiment requires a minimum of five distinct films per actor.')
    df=validate_summary(df)
    n_five = int((df.n_films>=min_films).sum())
    selected=df[(df.n_films>=min_films)&(df.n_distinct_release_years>=2)].copy()
    if not len(selected):
        raise ValueError('No actor has the requisite film and release-year support.')
    for sc in SCORES:
        good=np.isfinite(selected[f'{sc}_slope_per_decade'].to_numpy(float))
        if not good.all():
            raise ValueError(f'{sc} slope missing or non-finite for {sum(~good)} eligible actors; audit source.')
    stats=[]
    for score in SCORES:
        s=selected[f'{score}_slope_per_decade'].to_numpy(float)
        sorted_s=np.sort(s)
        trim=int(len(s)*0.1)
        s10 = sorted_s[trim:len(s)-trim] if trim else sorted_s
        stats.append({
            'target': score,
            'eligible_actors': int(len(selected)),
            'actors_at_least_five_distinct_films': n_five,
            'actors_excluded_due_to_fewer_than_two_distinct_release_years': n_five-int(len(selected)),
            'distinct_actor_film_credit_pairs': int(selected.n_films.sum()),
            'mean_slope_points_per_year': float(s.mean()/10),
            'mean_slope_points_per_decade': float(s.mean()),
            'median_slope_points_per_decade': float(np.median(s)),
            'trimmed_10pct_mean_slope_points_per_decade_EXPLORATORY': float(np.mean(s10)),
            'standard_deviation_slopes': float(np.std(s,ddof=1)) if len(s)>1 else None,
            'q25_slope_points_per_decade': float(np.percentile(s,25)),
            'q75_slope_points_per_decade': float(np.percentile(s,75)),
            'n_negative_slope': int((s<0).sum()),
            'pct_negative_slope': float(100*np.mean(s<0)),
            'n_positive_slope': int((s>0).sum()),
            'pct_positive_slope': float(100*np.mean(s>0)),
            'n_zero_slope': int((s==0).sum()),
        })
    return selected,stats


def make_plot(result: dict, output_dir: Path) -> None:
    score=result['target']
    label = 'Critic Score' if score=='critic_score' else 'Audience Score'
    name=('01_critic' if score=='critic_score' else '02_audience')+'_mean_actor_ols_trend_5plus'
    n=result['eligible_actors']
    mean=result['mean_slope_points_per_decade']
    median=result['median_slope_points_per_decade']
    x=np.linspace(0,10,200)
    y=mean*x/10
    fig,ax=plt.subplots(figsize=(11.2,6.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.axhline(0,linestyle=':',color='0.45',linewidth=1.3,label='Zero change')
    ax.plot(x,y,linewidth=3,color='C0',label=f'Equal-actor mean: {mean:+.3f} points / decade')
    ax.scatter([0,10],[0,mean],s=40,color='C0',zorder=3)
    span = max(1.8,abs(mean)*1.5)
    low=min(-0.35,mean-0.45,-span/4)
    high=max(0.35,mean+0.45,span/4)
    ax.set_xlim(-.25,10.4)
    ax.set_ylim(low,high)
    ax.set_xticks(np.arange(0,11,2))
    ax.grid(True,color='0.85',linestyle='-',linewidth=.65)
    ax.set_axisbelow(True)
    ax.set_xlabel('Years since each actor’s first observed film (normalized)',fontsize=12)
    ax.set_ylabel(f'Average fitted change in {label} (score points)',fontsize=12)
    ax.set_title(f'Average of individual actor {label} trends | ≥5 films\n'
                 f'{n:,} equally weighted actors; mean slope = {mean:+.3f} points per decade',fontsize=15,pad=16)
    ax.annotate(f'{mean:+.3f} points after 10 years',xy=(10,mean),xytext=(7.5,mean-0.20 if mean<0 else mean+0.20),
                arrowprops=dict(arrowstyle='->',linewidth=.9,color='0.35'),fontsize=10)
    ax.legend(loc='upper right',frameon=False,fontsize=10)
    fig.text(0.08,0.055,
             f'One slope per actor (≥5 distinct films); arithmetic mean of slopes; median = {median:+.3f}/decade.\n'
             'Each line is shifted to zero at career year 0; not the mean original RT rating. '
             'Ten-year line is a slope visualization, not a claim every actor had 10 years of observed credits.',
             ha='left',fontsize=8.9,color='0.33')
    fig.subplots_adjust(left=.12,right=.96,top=.85,bottom=.19)
    for ext in ('png','svg'):
        fig.savefig(output_dir/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    repo=Path(args.repo_root).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f'Repository root does not exist: {repo}')
    master=resolve(repo,args.master,MASTER)
    bridge=resolve(repo,args.bridge,BRIDGE)
    panel_path=resolve(repo,args.panel,PANEL)
    summary_path=resolve(repo,args.summary,SUMMARY)
    output_dir=resolve(repo,args.output_dir,OUTPUT)
    output_dir.mkdir(parents=True,exist_ok=True)
    source_mode=args.source
    if source_mode=='auto':
        if args.summary:
            source_mode='summary'
        elif args.panel:
            source_mode='panel'
        elif args.master or args.bridge:
            source_mode='master_bridge'
        elif panel_path.is_file():
            source_mode='panel'
        elif master.is_file() and bridge.is_file():
            source_mode='master_bridge'
        elif summary_path.is_file():
            source_mode='summary'
        else:
            raise FileNotFoundError('No actor-film data found. Expected Chapter 3 actor panel, canonical master + Phase 5L bridge, or prior actor slope summary. See README.')
    provenance={'input_mode':source_mode}
    if source_mode=='panel':
        df=actor_slopes_from_panel(load_dataframe(panel_path))
        provenance.update({'panel':str(panel_path),'panel_sha256':sha256(panel_path)})
    elif source_mode=='master_bridge':
        panel,audit=build_panel(load_dataframe(master),load_dataframe(bridge))
        df=actor_slopes_from_panel(panel)
        provenance.update({'master':str(master),'master_sha256':sha256(master),
                           'bridge':str(bridge),'bridge_sha256':sha256(bridge),
                           'actor_bridge_audit':audit})
    elif source_mode=='summary':
        df=validate_summary(load_dataframe(summary_path))
        provenance.update({'actor_slope_summary':str(summary_path),'actor_slope_summary_sha256':sha256(summary_path),
                           'summary_recomputed_from_film_points_in_this_run':False})
    else:
        raise ValueError(f'Unsupported source mode: {source_mode}')
    cohort,stats=cohort_and_stats(df,args.min_films)
    actor_output=cohort.sort_values(['n_films','actor_name','person_id'],ascending=[False,True,True])
    actor_output.to_csv(output_dir/'all_eligible_actor_individual_slopes.csv',index=False)
    pd.DataFrame(stats).to_csv(output_dir/'aggregate_slope_summary.csv',index=False)
    for result in stats:
        make_plot(result,output_dir)
    report={
        'status':'PASS_ALL_ACTORS_5PLUS_MEAN_OLS_TREND',
        'study_type':'RETROSPECTIVE_ACTOR_FILM_RECEPTION_TRENDS',
        'canonical_master_film_period':'1970 through 2023-04-12',
        'min_distinct_films_per_actor':int(args.min_films),
        'minimum_release_years_for_identifiable_slope':2,
        'input_actor_profiles':int(len(df)),
        'eligible_actor_profiles':int(len(cohort)),
        'equal_actor_weights':True,
        'one_distinct_film_per_actor_counted_once':True,
        'slope_regression':'OLS within person: movie Rotten Tomatoes score ~ canonical decimal release year',
        'aggregation':'Unweighted arithmetic mean of actor-specific OLS slopes, points per decade',
        'plot_normalization':('All individual fitted lines are shifted to zero at their own first observed career year; '
                              'the averaged line visualizes score change only, not the raw RT score level.'),
        'not_prerelease_prediction':True,
        'not_causal_actor_quality_measure':True,
        'no_independent_person_assumption':True,
        'actor_film_scores_shared_between_coactors':True,
        'source':provenance,
        'targets':stats,
        'figure_files':['01_critic_mean_actor_ols_trend_5plus.png','01_critic_mean_actor_ols_trend_5plus.svg',
                        '02_audience_mean_actor_ols_trend_5plus.png','02_audience_mean_actor_ols_trend_5plus.svg'],
        'limitations':['A film score is shared across multiple actors; slopes measure film reception, not acting talent.',
                       'Release-date and score values are retrospective snapshots, not scores necessarily published at premiere.',
                       'A five-film minimum alone permits some short careers with extreme fitted slopes; median and 10%-trimmed means are included as sensitivity only.',
                       'The common ten-year horizontal axis displays the per-decade slope; some included actors have fewer than ten observed career years.',
                       'No causal interpretation or independent-actor standard errors are claimed.']}
    (output_dir/'analysis_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f'PASS — {len(cohort):,} eligible actors (at least {args.min_films} distinct films)')
    for stat in stats:
        print(f"  {stat['target']:14s} equal-actor mean slope = {stat['mean_slope_points_per_decade']:+.6f} points/decade; "
              f"median = {stat['median_slope_points_per_decade']:+.6f}; "
              f"negative = {stat['pct_negative_slope']:.2f}%")
    print(f'Reports and FOUR chart files: {output_dir}')
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',required=True,help='Path to DMC thesis repository')
    p.add_argument('--source',choices=['auto','panel','master_bridge','summary'],default='auto',
                   help='Choose original film-level records or prior original per-actor summary; default auto')
    p.add_argument('--panel',help='Existing scored actor-film panel csv.gz')
    p.add_argument('--master',help='Canonical master parquet')
    p.add_argument('--bridge',help='Phase 5L actor film bridge csv.gz')
    p.add_argument('--summary',help='Previously computed full-corpus actor slope summary CSV')
    p.add_argument('--min-films',type=int,default=5,help='At least five DISTINCT films; may increase to run a sensitivity')
    p.add_argument('--output-dir',help='Override default reports/chapter3/average_actor_trends_5plus_v01')
    return p.parse_args(argv)


if __name__=='__main__':
    run(parse_args())
