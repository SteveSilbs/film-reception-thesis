#!/usr/bin/env python3
"""DMC Chapter 3.2: non-predictive, full-corpus exploratory group inference.

Input = canonical, immutable v0.5.1 film-level master. Uses observed RT snapshot
scores and derives signed and absolute gap from those scores. No forecasting, no
held-out test, no score-derived covariates. Multiple testing is explicitly audited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXPECTED_N = 13_180
EXPECTED_SHA = 'd8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2'
TARGETS = ('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap')
CATEGORICALS = ('release_decade','mpa_rating_group','tmdb_release_pattern')
ROLE_WORDS = ('director','writer','screenplay','cast','actor','actress','person_id','imdb_name',
              'birth','first_credit','filmography','crew','starring','career','tenure')


def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def validate(df:pd.DataFrame, expected_rows:int=EXPECTED_N)->pd.DataFrame:
    if len(df)!=expected_rows: raise ValueError(f'Expected {expected_rows:,} films; got {len(df):,}.')
    necessary=['film_id','critic_score','audience_score']
    if any(c not in df for c in necessary): raise ValueError('Missing necessary fields: '+str([c for c in necessary if c not in df]))
    f=df.copy()
    sid=f.film_id.astype('string')
    if sid.isna().any() or sid.str.strip().eq('').any() or sid.duplicated().any(): raise ValueError('Film IDs must be unique and nonempty.')
    for c in ['critic_score','audience_score']:
        f[c]=pd.to_numeric(f[c],errors='coerce')
        if f[c].isna().any() or not np.isfinite(f[c].to_numpy(dtype=float)).all() or not f[c].between(0,100).all():
            raise ValueError(f'Invalid [0,100] score: {c}')
    gap=f.audience_score-f.critic_score
    for c,vals in [('score_gap',gap),('signed_gap',gap),('signed_gap_audience_minus_critic',gap),('absolute_gap',gap.abs())]:
        if c in f:
            existing=pd.to_numeric(f[c],errors='coerce').to_numpy(dtype=float)
            if not np.isfinite(existing).all() or not np.isclose(existing,vals.to_numpy(dtype=float),atol=1e-6,rtol=0).all():
                raise ValueError('Existing '+c+' inconsistent with critic and audience score; stop.')
    f['signed_gap_audience_minus_critic']=gap
    f['absolute_gap']=gap.abs()
    return f


def add_group_vars(df):
    f=df.copy()
    if 'release_year' in f:
        y=pd.to_numeric(f.release_year,errors='coerce')
        f['release_decade']=pd.Series((np.floor(y / 10)*10).astype('Int64'),index=f.index).astype('string')
        f.loc[y.isna(),'release_decade']=pd.NA
        f['release_decade']=f['release_decade'].fillna('<missing>')
    for c in CATEGORICALS:
        if c in f and c!='release_decade':
            f[c]=f[c].astype('string').str.strip().fillna('<missing>').replace('', '<missing>')
    return f


def get_genres(f):
    out=[]
    for c in sorted(x for x in f.columns if x.startswith('genre_') and x != 'genre_count'):
        s=pd.to_numeric(f[c],errors='coerce')
        nonmissing=s.dropna().unique().tolist()
        if nonmissing and set(nonmissing).issubset({0,1}) and int(s.eq(1).sum())>0:
            out.append(c)
    return out


def bh_qvalues(p):
    """BH within a declared testing family, preserving missing test values."""
    v=np.asarray(p,dtype=float)
    out=np.full(len(v),np.nan)
    idx=np.where(np.isfinite(v))[0]
    if not len(idx): return out
    order=idx[np.argsort(v[idx])]
    m=len(order)
    ranked=v[order]*m/np.arange(1,m+1)
    out[order]=np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def welch_difference(x,y):
    """Return (A minus B) with Welch t CI and unadjusted p."""
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    n1=len(x);n2=len(y)
    if min(n1,n2)<3: return (np.nan,)*5
    m=float(x.mean()-y.mean());v1=float(x.var(ddof=1)/n1);v2=float(y.var(ddof=1)/n2)
    se=np.sqrt(v1+v2)
    if se==0: return m,m,m,(1.0 if m==0 else 0.0),np.inf
    denom=v1*v1/(n1-1)+v2*v2/(n2-1)
    df=(v1+v2)**2/denom if denom else np.inf
    tcrit=stats.t.ppf(.975,df)
    p=2*stats.t.sf(abs(m/se),df)
    return m,float(m-tcrit*se),float(m+tcrit*se),float(p),float(df)


def infer_groups(f,genres,min_n=30):
    omnibus=[];pairs=[];genre_rows=[]
    for c in CATEGORICALS:
        if c not in f: continue
        values=f[c].astype('string').fillna('<missing>')
        counts=values.value_counts()
        groups=[str(g) for g,n in counts.items() if str(g)!='<missing>' and int(n)>=min_n]
        for target in TARGETS:
            arrays={g:f.loc[values==g,target].to_numpy(dtype=float) for g in groups}
            if len(groups)<2: continue
            # Welch ANOVA does not require homoscedasticity; Kruskal is an additional
            # omnibus distributional sensitivity test, not an 'adjusted' comparison.
            try:
                wf=stats.f_oneway(*arrays.values(),equal_var=False)
                kw=stats.kruskal(*arrays.values())
                omnibus.append(dict(dimension=c,target=target,groups_tested=len(groups),films_in_groups=sum(map(len,arrays.values())),test='welch_anova',statistic=float(wf.statistic),p=float(wf.pvalue)))
                omnibus.append(dict(dimension=c,target=target,groups_tested=len(groups),films_in_groups=sum(map(len,arrays.values())),test='kruskal_wallis',statistic=float(kw.statistic),p=float(kw.pvalue)))
            except (ValueError,ZeroDivisionError):
                pass
            for i,a in enumerate(sorted(groups)):
                for b in sorted(groups)[i+1:]:
                    diff,low,high,p,df=welch_difference(arrays[a],arrays[b])
                    pairs.append(dict(dimension=c,target=target,group_a=a,group_b=b,n_a=len(arrays[a]),n_b=len(arrays[b]),mean_a=float(arrays[a].mean()),mean_b=float(arrays[b].mean()),difference_a_minus_b=diff,welch_95_low=low,welch_95_high=high,p=p,welch_df=df))
    for c in genres:
        s=pd.to_numeric(f[c],errors='coerce')
        yes=s.eq(1);no=s.eq(0)
        if min(int(yes.sum()),int(no.sum()))<min_n: continue
        for target in TARGETS:
            x=f.loc[yes,target].to_numpy(dtype=float);y=f.loc[no,target].to_numpy(dtype=float)
            d,lo,hi,p,df=welch_difference(x,y)
            genre_rows.append(dict(genre=c,target=target,n_yes=len(x),n_no=len(y),mean_yes=x.mean(),mean_no=y.mean(),difference_yes_minus_no=d,welch_95_low=lo,welch_95_high=hi,p=p,welch_df=df))
    omn=pd.DataFrame(omnibus);pair=pd.DataFrame(pairs);gen=pd.DataFrame(genre_rows)
    for frame in (omn,pair,gen):
        if not frame.empty: frame['q_bh_family']=bh_qvalues(frame['p'])
    return omn,pair,gen


def build_design(f,genres,min_n=30):
    """Design excludes ALL targets and all post-reception proxy columns by default."""
    columns=[]; X=pd.DataFrame(index=f.index)
    if 'release_year' in f:
        yr=pd.to_numeric(f['release_year'],errors='coerce')
        X['release_year_per_decade']=(yr.fillna(yr.median())-2000)/10
        if yr.isna().any(): X['release_year_missing']=yr.isna().astype(float)
    for c in ('mpa_rating_group','tmdb_release_pattern'):
        if c not in f: continue
        vals=f[c].astype('string').fillna('<missing>').replace('','<missing>')
        counts=vals.value_counts()
        vals=vals.where(vals.map(counts)>=min_n,'<rare>')
        dum=pd.get_dummies(vals,prefix=c,drop_first=True,dtype=float)
        for name in dum:
            X[name]=dum[name]
    for c in genres:
        x=pd.to_numeric(f[c],errors='coerce')
        X[c]=x.fillna(0).astype(float)
        if x.isna().any(): X[c+'_missing']=x.isna().astype(float)
    for c in X.columns:
        if X[c].nunique(dropna=False)<2: columns.append(c)
    X=X.drop(columns=columns)
    # Pivoted QR determines which columns have an identifiable coefficient.
    # Avoid silently reporting unstable coefficients from singular designs.
    if X.shape[1] == 0: return sm.add_constant(X,has_constant='add'), columns
    from scipy.linalg import qr
    matrix=sm.add_constant(X,has_constant='add')
    _, R, pivot=qr(matrix.to_numpy(dtype=float),pivoting=True,mode='economic')
    diag=np.abs(np.diag(R)); tol=max(matrix.shape)*np.finfo(float).eps*(diag.max() if len(diag) else 0)
    rank=int((diag>tol).sum())
    chosen=set(pivot[:rank]); dropped=[name for j,name in enumerate(matrix.columns) if j not in chosen]
    matrix=matrix.loc[:,[c for c in matrix.columns if c not in dropped]]
    if 'const' not in matrix: raise ValueError('Rank correction removed intercept; abort.')
    return matrix, columns+dropped


def adjusted_models(f,genres,min_n=30):
    X,dropped=build_design(f,genres,min_n)
    if len(X.columns)<2:
        return pd.DataFrame(),pd.DataFrame(),dropped
    if not np.isfinite(X.to_numpy(dtype=float)).all(): raise ValueError('Non-finite feature values in OLS design.')
    terms=[];summaries=[]
    for t in TARGETS:
        model=sm.OLS(f[t].astype(float).to_numpy(),X).fit(cov_type='HC3')
        for col in X.columns:
            terms.append(dict(target=t,term=col,coefficient=float(model.params[col]),robust_se=float(model.bse[col]),robust_ci_95_low=float(model.conf_int().loc[col,0]),robust_ci_95_high=float(model.conf_int().loc[col,1]),robust_p=float(model.pvalues[col])))
        summaries.append(dict(target=t,n=int(model.nobs),terms=len(X.columns),r2=float(model.rsquared),adjusted_r2=float(model.rsquared_adj),condition_number=float(model.condition_number),covariance='HC3',interpretation='adjusted association; not causal'))
    ts=pd.DataFrame(terms)
    ts['q_bh_family']=np.nan
    m=ts.term.ne('const')
    ts.loc[m,'q_bh_family']=bh_qvalues(ts.loc[m,'robust_p'])
    return ts,pd.DataFrame(summaries),dropped


def kfold_group_stability(f,genres,min_n=30,seed=2026,k=5):
    """Leave-one-partition-out association stability; NOT an estimate of prediction performance."""
    group_defs=[]
    for c in CATEGORICALS:
        if c not in f:continue
        s=f[c].astype('string').fillna('<missing>')
        counts=s.value_counts()
        for group,n in counts.items():
            if group!='<missing>' and min(n,len(f)-n)>=min_n:
                group_defs.append((c,str(group),s.eq(group).to_numpy()))
    for c in genres:
        s=pd.to_numeric(f[c],errors='coerce')
        yes=s.eq(1).to_numpy()
        if min(yes.sum(),(~yes).sum())>=min_n:group_defs.append(('genre',c,yes))
    kfold=KFold(n_splits=k,shuffle=True,random_state=seed)
    parts=[idx for _,idx in kfold.split(np.arange(len(f)))]
    ret=[]
    for dim,group,yes in group_defs:
        if yes.all() or not yes.any():continue
        for t in TARGETS:
            vals=f[t].to_numpy(dtype=float)
            full=float(vals[yes].mean()-vals[~yes].mean())
            estimates=[]
            for excluded in parts:
                take=np.ones(len(f),dtype=bool);take[excluded]=False
                first=take&yes;second=take&~yes
                if min(first.sum(),second.sum())<3: continue
                estimates.append(float(vals[first].mean()-vals[second].mean()))
            ret.append(dict(dimension=dim,group=group,target=t,n_yes=int(yes.sum()),n_no=int((~yes).sum()),full_sample_difference=full,leave_one_fold_min=min(estimates) if estimates else np.nan,leave_one_fold_max=max(estimates) if estimates else np.nan,leave_one_fold_mean=float(np.mean(estimates)) if estimates else np.nan,same_sign_folds=int(sum(np.sign(x)==np.sign(full) for x in estimates)),folds_evaluated=len(estimates),note='overlapping 80pct training subsets; descriptive stability only'))
    return pd.DataFrame(ret)


def career_inventory(df):
    rows=[]
    for c in df.columns:
        if any(w in c.lower() for w in ROLE_WORDS):
            rows.append(dict(field=c,dtype=str(df[c].dtype),populated_rows=int(df[c].notna().sum()),unique_nonmissing=int(df[c].nunique(dropna=True))))
    return pd.DataFrame(rows,columns=['field','dtype','populated_rows','unique_nonmissing'])


def plot_figures(genre,model,out):
    if genre.empty:return
    for t in TARGETS:
        g=genre[genre.target==t].copy()
        if len(g)==0:continue
        g=g.sort_values('difference_yes_minus_no').iloc[np.argsort(-np.abs(g['difference_yes_minus_no'].to_numpy()))[:12]]
        g=g.sort_values('difference_yes_minus_no')
        fig,ax=plt.subplots(figsize=(9, max(4, .4*len(g)+1)))
        yy=np.arange(len(g))
        ax.barh(yy,g.difference_yes_minus_no)
        ax.set_yticks(yy,[s.replace('genre_','') for s in g.genre])
        ax.axvline(0,color='black',linewidth=.8)
        ax.set_xlabel('Unadjusted score-point difference (genre yes - no)')
        ax.set_title(t+' · genre marginal contrasts')
        fig.tight_layout()
        fig.savefig(out/f'genre_unadjusted_{t}.png',dpi=180)
        plt.close(fig)


def run(df,input_path,out,expected_rows=EXPECTED_N,min_n=30,seed=2026,folds=5):
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory already contains files: {out}. Choose new output dir.')
    f=add_group_vars(validate(df,expected_rows))
    genres=get_genres(f)
    if min_n<10: raise ValueError('Minimum group size must be at least 10.')
    if not 3<=folds<=10: raise ValueError('Kfold count must be 3 through 10.')
    omnibus,pairwise,genre=infer_groups(f,genres,min_n)
    coef,mod,dropped=adjusted_models(f,genres,min_n)
    stability=kfold_group_stability(f,genres,min_n,seed,folds)
    inventory=career_inventory(df)
    out.mkdir(parents=True,exist_ok=True)
    files={'omnibus_group_tests.csv':omnibus,'pairwise_group_differences.csv':pairwise,'genre_one_vs_rest.csv':genre,'adjusted_ols_hc3.csv':coef,'adjusted_ols_model_summary.csv':mod,'kfold_effect_stability.csv':stability,'career_field_inventory.csv':inventory}
    for name,frame in files.items():frame.to_csv(out/name,index=False)
    plot_figures(genre,mod,out)
    status=['CAREER DATA READINESS — NOT YET ESTABLISHED',
            'The film-level master is not proof of a verified person–film credit bridge.',
            'Birth year, first *professional* credit year, IMDb/TMDB person IDs, role, and credit order require independent provenance.',
            'No actor/director/writer age or career-tenure model was fit in Phase 3.2.',
            'Inspect career_field_inventory.csv; even present name fields are insufficient to identify people or career tenure.',
            'Age and tenure share a one-for-one within-person calendar-time increment; no causal age-vs-tenure conclusion is identified by within-person linear slopes.',
            'Next: validate a long person-film-role bridge using audit_career_bridge_v01.py, then design a dedicated career panel phase.',
           ]
    (out/'career_data_readiness.txt').write_text('\n'.join(status)+'\n',encoding='utf-8')
    report=['DMC CHAPTER 3.2 — FULL-CORPUS EXPLORATORY INFERENCE v0.1', '='*69,
            'STATUS: COMPLETED; DESCRIPTIVE/OBSERVATIONAL, NOT PREDICTIVE',
            f'Canonical films={len(f):,}, unique film_id={f.film_id.nunique():,}; targets=4; score_gap parity=PASS',
            f'Input={input_path}',f'Input SHA256={sha256(input_path) if input_path and input_path.is_file() else "in-memory smoke"}',
            f'Group minimum n={min_n}; KFold={folds}; seed={seed}',
            'Tests: Welch ANOVA and Kruskal-Wallis; pairwise Welch contrasts; overlapping genre yes/no Welch contrasts.',
            'Multiplicities: BH q values independently over omnibus, pairwise, genre, and adjusted coefficient families.',
            'Regression: four multivariable OLS fits with HC3 heteroskedasticity-robust intervals, baseline-dependent dummy coefficients.',
            'OLS covariates: release_year (per decade), MPA group, TMDB release pattern, binary genre flags where present.',
            'No target (including gap or critic/audience score) used as a covariate.',
            'Stability: leave-one-KFold-partition-out marginal contrasts; NOT predictive CV or independent validation.',
            f'Group omnibus test rows={len(omnibus):,}; pairwise rows={len(pairwise):,}; genre rows={len(genre):,}; adjusted terms={len(coef):,}',
            f'Genre flags analyzed={len(genres)}; rank/constant features excluded={dropped}',
            '', 'TARGET BASELINES',
            f[list(TARGETS)].agg(['count','mean','median','std']).T.round(4).to_string(),
            '', 'GROUP OMNIBUS TESTS (ranked by BH q; exploratory)',
            (omnibus.sort_values('q_bh_family').head(20).round(6).to_string(index=False) if not omnibus.empty else 'Not available: fewer than two groups pass minimum.'),
            '', 'TOP GENRE MARGINAL CONTRASTS (ranked by absolute score-point differences)',
            (genre.iloc[np.argsort(-np.abs(genre.difference_yes_minus_no.to_numpy()))[:16]].round(5).to_string(index=False) if not genre.empty else 'Not available: no binary genre columns.'),
            '', 'ADJUSTED OLS MODEL SUMMARY',
            (mod.round(5).to_string(index=False) if not mod.empty else 'Not available: insufficient eligible covariates.'),
            '', 'CAREER EXTENSIONS', *status,
            '', 'CAUTIONS: films are a selected RT snapshot cohort, not a random sample of all theatrical releases.',
            'P values / confidence intervals describe hypothetical sampling uncertainty under assumptions; not causal effects.',
            'Genre groups overlap; historical time and later-updated scores are confounded in observational comparisons.',
            'KFold fold-out estimates overlap and are NOT independent replication.',
            'Avoid choosing a preferred story exclusively from low p values; emphasize effect size, adjustment, multiplicity, and external plausibility.',
            'No source files changed. No predictive final-test scoring.']
    (out/'chapter3_2_summary.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    config=dict(version='v0.1',chapter='3.2',input=str(input_path),sha256=sha256(input_path) if input_path and input_path.is_file() else None,n_films=len(f),n_targets=4,min_n=min_n,folds=folds,seed=seed,genres=genres,excluded_design_columns=dropped,multiple_testing_families=['omnibus','pairwise','genre','adjusted_ols'],career_models_fitted=False,reporting_only=True)
    (out/'run_spec.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    print('\n'.join(report[:17]))
    print(f'\nPASS — Chapter 3.2 output: {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-rows',type=int,default=EXPECTED_N)
    p.add_argument('--expected-sha256',type=str,default=EXPECTED_SHA,help='Use empty string only for an explicitly different authorized dataset.')
    p.add_argument('--min-group-n',type=int,default=30)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    if not args.input.is_file():raise FileNotFoundError(args.input)
    digest=sha256(args.input)
    if args.expected_sha256 and digest.lower()!=args.expected_sha256.lower():raise ValueError('Canonical input SHA256 differs from Chapter 3.1; abort without writing.')
    if args.input.suffix.lower()=='.parquet':df=pd.read_parquet(args.input)
    elif args.input.suffix.lower()=='.csv':df=pd.read_csv(args.input)
    else:raise ValueError('Only .parquet and .csv files are accepted.')
    run(df,args.input,args.output,args.expected_rows,args.min_group_n,args.seed,args.folds)

if __name__=='__main__':main()
