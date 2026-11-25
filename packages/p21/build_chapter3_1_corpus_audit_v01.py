#!/usr/bin/env python3
"""DMC Chapter 3.1: Non-predictive four-target corpus profile (read-only).

Requires pandas, numpy, matplotlib, pyarrow. Uses entire 13,180-film corpus.
Does not fit prediction models, use splits, or inspect outcomes for model selection.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N_EXPECTED = 13_180
TARGETS = ('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap')
LABELS = ('Critic Score','Audience Score','Signed Gap (audience - critic)','Absolute Gap')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def profile_data(df: pd.DataFrame, expected_rows: int = N_EXPECTED, strict: bool = True) -> tuple[pd.DataFrame, dict]:
    errors = []
    if len(df) != expected_rows:
        errors.append(f'Expected {expected_rows:,} films, found {len(df):,}.')
    for col in ('critic_score','audience_score'):
        if col not in df:
            errors.append(f'Missing required target: {col}')
    if errors:
        raise ValueError(' | '.join(errors))
    if 'film_id' not in df:
        raise ValueError('Missing canonical film_id; cannot verify film identity.')
    ids = df['film_id'].astype('string')
    if ids.isna().any() or (ids.str.strip()=='').any() or ids.duplicated().any():
        raise ValueError('Film IDs must be nonempty and unique.')
    p = df.copy(deep=False)
    for col in ('critic_score','audience_score'):
        vals = pd.to_numeric(p[col],errors='coerce')
        if vals.isna().any() or (~np.isfinite(vals.to_numpy(dtype=float))).any():
            raise ValueError(f'{col} has missing/nonfinite values.')
        if ((vals < 0) | (vals > 100)).any():
            raise ValueError(f'{col} has scores outside [0,100].')
        p = p.assign(**{col: vals})
    signed = p['audience_score'] - p['critic_score']
    absolute = signed.abs()
    checks = {}
    for col, derived in [('score_gap',signed),('signed_gap',signed),('signed_gap_audience_minus_critic',signed),('absolute_gap',absolute)]:
        if col in df:
            existing=pd.to_numeric(df[col],errors='coerce')
            if existing.isna().any():
                raise ValueError(f'Existing {col} includes missing values.')
            n_differ=int((~np.isclose(existing.to_numpy(dtype=float),derived.to_numpy(dtype=float),rtol=0,atol=1e-6)).sum())
            checks[col]={'present':True,'inconsistent_rows':n_differ}
            if strict and n_differ:
                raise ValueError(f'Existing {col} disagrees with scores for {n_differ} rows; abort to avoid silent target redefinition.')
        else:
            checks[col]={'present':False,'inconsistent_rows':None}
    p = p.assign(signed_gap_audience_minus_critic=signed,absolute_gap=absolute)
    return p, checks


def bootstrap_mean_ci(x:np.ndarray, reps:int, seed:int) -> tuple[float,float]:
    rng=np.random.default_rng(seed)
    sims=np.empty(reps,dtype=float)
    n=len(x)
    for j in range(reps):
        sims[j]=x[rng.integers(0,n,size=n)].mean()
    return tuple(float(y) for y in np.quantile(sims,[0.025,0.975]))


def describe_targets(df:pd.DataFrame,reps:int,seed:int)->pd.DataFrame:
    rows=[]
    for i,(col,label) in enumerate(zip(TARGETS,LABELS)):
        x=df[col].to_numpy(dtype=float)
        s=pd.Series(x)
        lo,hi=bootstrap_mean_ci(x,reps,seed+i)
        rows.append(dict(target=col,label=label,n=len(x),mean=x.mean(),median=np.median(x),std_sample=np.std(x,ddof=1),min=x.min(),p05=np.quantile(x,.05),p25=np.quantile(x,.25),p75=np.quantile(x,.75),p95=np.quantile(x,.95),max=x.max(),skew=s.skew(),excess_kurtosis=s.kurtosis(),zero_count=int((x==0).sum()),mean_bootstrap_95_low=lo,mean_bootstrap_95_high=hi))
    return pd.DataFrame(rows)


def add_decade(df:pd.DataFrame)->pd.DataFrame:
    if 'release_year' not in df:
        return df
    yr=pd.to_numeric(df['release_year'],errors='coerce')
    # Never invent release year for missing values.
    decade=(np.floor(yr / 10) * 10)
    return df.assign(release_decade=decade.astype('Int64').astype('string').radd('decade_'))


def group_profiles(df:pd.DataFrame, by:str)->pd.DataFrame:
    if by not in df:
        return pd.DataFrame(columns=['dimension','group','target','n','mean','median','std_sample','p25','p75','pct_of_corpus'])
    g=df[[by,*TARGETS]].copy()
    g[by]=g[by].astype('string').fillna('<missing>')
    result=[]
    for name, block in g.groupby(by,dropna=False,sort=True):
        for t in TARGETS:
            x=block[t].to_numpy(dtype=float)
            result.append(dict(dimension=by,group=str(name),target=t,n=len(x),mean=x.mean(),median=np.median(x),std_sample=np.std(x,ddof=1) if len(x)>1 else np.nan,p25=np.quantile(x,.25),p75=np.quantile(x,.75),pct_of_corpus=100*len(x)/len(df)))
    return pd.DataFrame(result)


def genre_profiles(df:pd.DataFrame)->pd.DataFrame:
    records=[]
    for col in sorted(c for c in df.columns if c.startswith('genre_') and c!='genre_count'):
        a=pd.to_numeric(df[col],errors='coerce')
        if not set(a.dropna().unique()).issubset({0,1}):
            continue
        inc=(a==1)
        if int(inc.sum()) == 0:continue
        for t in TARGETS:
            x=df.loc[inc,t].to_numpy(dtype=float)
            records.append(dict(genre=col, target=t,n_films=len(x),pct_of_corpus=100*len(x)/len(df),mean=x.mean(),median=np.median(x),std_sample=np.std(x,ddof=1) if len(x)>1 else np.nan))
    return pd.DataFrame(records,columns=['genre','target','n_films','pct_of_corpus','mean','median','std_sample'])


def plots(df:pd.DataFrame, out:Path)->None:
    for col,label in zip(TARGETS,LABELS):
        fig,ax=plt.subplots(figsize=(7.5,5))
        bins=np.arange((-100 if col.startswith('signed') else 0), 106 if not col.startswith('signed') else 106,5)
        ax.hist(df[col],bins=bins,edgecolor='black',linewidth=.5)
        ax.set_xlabel(label+' (percentage points)' if 'Gap' in label else label+' (%)')
        ax.set_ylabel('Films')
        ax.set_title('Original corpus: '+label)
        fig.tight_layout()
        fig.savefig(out/f'{col}.png',dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,6))
    ax.hexbin(df['critic_score'],df['audience_score'],gridsize=31,mincnt=1,cmap='Greys')
    ax.plot([0,100],[0,100],linestyle='--',color='black',linewidth=1)
    ax.set_xlabel('Critic Score (%)')
    ax.set_ylabel('Audience Score (%)')
    ax.set_title('Critic–audience joint distribution')
    ax.set_xlim(0,100);ax.set_ylim(0,100)
    fig.tight_layout();fig.savefig(out/'critic_vs_audience_hexbin.png',dpi=180);plt.close(fig)


def run(input_path:Path,out:Path,reps:int=2000,seed:int=2026,expected:int=N_EXPECTED):
    if not input_path.is_file():raise FileNotFoundError(f'Cannot find canonical master: {input_path}')
    if reps < 100:raise ValueError('Bootstrap replicates must be at least 100.')
    df=pd.read_parquet(input_path)
    df,checks=profile_data(df,expected_rows=expected)
    out.mkdir(parents=True,exist_ok=True)
    d=describe_targets(df,reps,seed)
    d.to_csv(out/'target_descriptives.csv',index=False)
    df[list(TARGETS)].corr(method='pearson').to_csv(out/'target_correlations_pearson.csv')
    df[list(TARGETS)].corr(method='spearman').to_csv(out/'target_correlations_spearman.csv')
    gd=add_decade(df)
    optional=[]
    for by in ['release_decade','mpa_rating_group','tmdb_release_pattern']:
        if by in gd:
            group_profiles(gd,by).to_csv(out/f'groups_{by}.csv',index=False)
            optional.append(by)
    if any(x.startswith('genre_') and x!='genre_count' for x in df.columns):
        genre_profiles(df).to_csv(out/'groups_genre_multimembership.csv',index=False)
        optional.append('genre_multimembership')
    missing=df.isna().sum().sort_values(ascending=False)
    pd.DataFrame({'column':missing.index,'missing_n':missing.values,'missing_pct':missing.values*100/len(df)}).to_csv(out/'field_missingness.csv',index=False)
    plots(df,out)
    signed=df['signed_gap_audience_minus_critic'].to_numpy()
    a=df['absolute_gap'].to_numpy()
    bins={'critic_higher_more_than_10':int((signed < -10).sum()),'within_plusminus_10':int(((signed >= -10) & (signed <= 10)).sum()),'audience_higher_more_than_10':int((signed > 10).sum()),'absolute_gap_ge_20':int((a >= 20).sum()),'absolute_gap_ge_30':int((a >= 30).sum())}
    report=[
        'DMC CHAPTER 3.1 — FULL-CORPUS FOUR-TARGET DESCRIPTION v0.1',
        '='*68,
        'STATUS: PASS; OBSERVATIONAL AND NON-PREDICTIVE',
        f'Input: {input_path}',
        f'Input SHA-256: {sha256(input_path)}',
        f'Canonical films: {len(df):,}; unique film_id: {df.film_id.nunique():,}',
        f'Release year range: {pd.to_numeric(df.release_year,errors="coerce").min() if "release_year" in df else "not available"} to {pd.to_numeric(df.release_year,errors="coerce").max() if "release_year" in df else "not available"}',
        'Critic and audience scores are observed Rotten Tomatoes snapshot outcomes.',
        'Signed Gap = audience - critic; Absolute Gap = abs(Signed Gap).',
        'Existing derived gap columns were checked; any inconsistency aborts.',
        f'Bootstrap: {reps} film-level draws for percentile CIs of observed mean; seed={seed}.',
        'All 13,180 films are analyzed, with no train/test holdout or predictive modeling.',
        '',
        'TARGET DISTRIBUTIONS (mean CI reflects film-level bootstrap; not a causal estimate)',
        d[['target','n','mean','median','std_sample','p25','p75','skew','mean_bootstrap_95_low','mean_bootstrap_95_high']].round(4).to_string(index=False),
        '',
        'DISAGREEMENT BANDS (10-point boundary counts descriptive only)',
        *[f'{k}: {v:,} ({100*v/len(df):.2f}%)' for k,v in bins.items()],
        '',
        'VALIDATED EXISTING GAP FIELDS:',
        *[f' {k}: present={v["present"]}; inconsistent_rows={v["inconsistent_rows"]}' for k,v in checks.items()],
        '',
        'GROUP SUMMARIES PRODUCED: '+(', '.join(optional) if optional else 'none; optional grouping columns unavailable'),
        'Genre memberships are non-exclusive: do not sum genre-group film counts.',
        'Correlation between targets is partly algebraic; do not interpret derived gaps as independent evidence.',
        'No causal interpretations, p-value mining, or claims of representative sampling.',
        'No source files changed; numeric summaries and simple PNGs only.'
    ]
    (out/'chapter3_1_summary.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))
    print(f'\nSaved Chapter 3.1 results: {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--expected-rows',type=int,default=N_EXPECTED)
    args=p.parse_args()
    run(args.input,args.output,args.bootstrap,args.seed,args.expected_rows)
if __name__=='__main__':main()
