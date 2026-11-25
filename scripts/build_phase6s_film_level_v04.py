#!/usr/bin/env python3
"""Phase 6S v0.4: post-outcome, film-level TextBlob/VADER association analyses.

No raw review text or human annotation files are read. Earlier phase files are
read-only and hash pinned. Outputs are new, separately versioned artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from collections import defaultdict
from typing import Any

CONFIG = Path('config/phase6s_v04_analysis_spec.json')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def get_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def period_for_year(year: int) -> str:
    if 1970 <= year <= 2014:
        return 'discovery_1970_2014'
    if 2015 <= year <= 2023:
        return 'replication_2015_2023'
    raise ValueError(f'Year outside canonical window: {year}')


def release_era(year: int) -> str:
    if 1970 <= year <= 1989: return '1970_1989'
    if 1990 <= year <= 2004: return '1990_2004'
    if 2005 <= year <= 2014: return '2005_2014'
    if 2015 <= year <= 2023: return '2015_2023'
    raise ValueError(f'Unexpected year: {year}')


def bh_adjust(p_values: list[float]) -> list[float]:
    import numpy as np
    n = len(p_values)
    if not n: return []
    p = np.array(p_values, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid p-values for BH adjustment')
    order = np.argsort(p, kind='stable')
    raw = p[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    out = np.empty(n)
    out[order] = adjusted
    return out.tolist()


def verify_upstream(root: Path, spec: dict) -> dict:
    pinned = spec['frozen_upstream']
    inputs = spec['inputs']
    for pair in [('design_v01','design_v01_sha256'), ('v02_spec','v02_spec_sha256'),
                 ('v03_spec','v03_spec_sha256'),
                 ('v02_review_scores','v02_review_parquet_sha256'),
                 ('v02_film_scores','v02_film_parquet_sha256'),
                 ('v03_sample_registry','v03_sample_registry_sha256')]:
        path = root / inputs[pair[0]]
        if not path.is_file() or sha256(path) != pinned[pair[1]]:
            raise ValueError(f'Frozen input missing or hash changed: {pair[0]}')
    rep2 = get_json(root / inputs['v02_report'])
    rep3 = get_json(root / inputs['v03_report'])
    if rep2.get('status') != 'PASS_V02_DUAL_SCORING' or rep3.get('status') != pinned['v03_required_status']:
        raise ValueError('Upstream report statuses do not pass')
    if rep2.get('qa_count_mismatches') or not rep2.get('post_outcome_no_predictive_model_changes'):
        raise ValueError('Upstream v0.2 quality/no-retraining conditions violated')
    if (rep2.get('output_sha256', {}).get('review_parquet') != pinned['v02_review_parquet_sha256'] or
        rep2.get('output_sha256', {}).get('film_parquet') != pinned['v02_film_parquet_sha256']):
        raise ValueError('v0.2 report contradicts pinned Parquet hashes')
    if (rep3.get('output_sha256', {}).get('sample_registry') != pinned['v03_sample_registry_sha256'] or
        rep3.get('n_review_scores') != spec['expected']['eligible_review_rows'] or
        rep3.get('sample_plan', {}).get('sample_n') != 400 or
        rep3.get('sample_plan', {}).get('double_coded_n') != 80):
        raise ValueError('v0.3 review/sample integrity mismatch')
    status_path = root / inputs['optional_deferral_status']
    status = 'NO_DEFERRAL_STATUS_FILE_PRESENT'
    if status_path.exists():
        z = get_json(status_path)
        if z.get('phase') != '6S' or z.get('version') != 'v0.3.1a':
            raise ValueError('Malformed annotation deferral status file')
        status = z.get('annotation_status','UNKNOWN')
    return {'v02_report_sha256':sha256(root / inputs['v02_report']),
            'v03_report_sha256':sha256(root / inputs['v03_report']),
            'canonical_master_sha256':sha256(root / inputs['canonical_master']),
            'annotation_status_at_analysis':status,
            'annotation_status_sha256':sha256(status_path) if status_path.exists() else None}


def validate_master_and_films(root: Path, spec: dict):
    import pandas as pd
    required = ['film_id','critic_score','audience_score','us_theatrical_release_year'] + spec['frozen_estimands']['genre_indicators']
    master = pd.read_parquet(root / spec['inputs']['canonical_master'], columns=required)
    films = pd.read_parquet(root / spec['inputs']['v02_film_scores'])
    n = spec['expected']['films']
    if len(master) != n or len(films) != n:
        raise ValueError('Master or Phase 6S v0.2 film row counts changed')
    for name, df in [('master',master), ('v02 films', films)]:
        ids = df['film_id'].astype('string')
        if ids.isna().any() or ids.str.len().eq(0).any() or ids.duplicated().any():
            raise ValueError(f'{name}: invalid film_id')
        df['film_id'] = ids.astype(str)
    if set(master.film_id) != set(films.film_id):
        raise ValueError('Master and v02 film ID sets differ')
    for col in required[1:]:
        if master[col].isna().any():
            # genre indicators ought to be complete; outcome coverage 100% in canonical design.
            raise ValueError(f'Missing required canonical field: {col}')
    for col in ['critic_score','audience_score']:
        master[col] = pd.to_numeric(master[col],errors='raise').astype(float)
        if not master[col].between(0,100).all():
            raise ValueError('Outcome score outside [0,100]')
    years = pd.to_numeric(master.us_theatrical_release_year,errors='raise').astype(int)
    if (years < 1970).any() or (years > 2023).any():
        raise ValueError('Unexpected release years')
    master['release_year_us'] = years
    for genre in spec['frozen_estimands']['genre_indicators']:
        vals = pd.to_numeric(master[genre],errors='raise').astype(float)
        if not vals.isin([0.0,1.0]).all():
            raise ValueError(f'Genre indicator is not binary: {genre}')
        master[genre] = vals
    merged = master.drop(columns=['us_theatrical_release_year']).merge(films, on='film_id', validate='one_to_one', how='left',sort=False,indicator=True)
    if not (merged['_merge']=='both').all():
        raise ValueError('Master/v02 merge failed')
    merged = merged.drop(columns=['_merge']).sort_values('film_id').reset_index(drop=True)
    if int(merged.review_count.sum()) != spec['expected']['eligible_review_rows']:
        raise ValueError('v02 film-level review counts do not reconcile')
    if int(merged.top_critic_review_count.sum()) != spec['expected']['top_critic_review_rows']:
        raise ValueError('v02 top critic review counts do not reconcile')
    if ((merged.review_count > 0).sum()!= spec['expected']['films_with_reviews'] or
        (merged.review_count >= 5).sum()!=spec['expected']['principal_ge5_films'] or
        (merged.top_critic_review_count >= 3).sum()!=spec['expected']['top_ge3_films']):
        raise ValueError('Canonical support counts changed')
    merged['period'] = merged.release_year_us.map(period_for_year)
    merged['era'] = merged.release_year_us.map(release_era)
    merged['absolute_gap'] = abs(merged.audience_score - merged.critic_score)
    merged['signed_gap_audience_minus_critic'] = merged.audience_score - merged.critic_score
    return merged


def auxiliary_review_aggregates(root: Path, spec: dict, film_counts):
    """Read only numerical/pseudonym-free review fields needed for S5 and length sensitivity."""
    import pandas as pd
    path = root / spec['inputs']['v02_review_scores']
    cols = ['film_id','is_top_critic','words_in_excerpt','textblob_polarity','textblob_subjectivity','vader_compound']
    reviews = pd.read_parquet(path, columns=cols)
    if len(reviews) != spec['expected']['eligible_review_rows']:
        raise ValueError('Review count changed')
    if reviews[cols].isna().any().any():
        raise ValueError('Review-level null values in required numeric columns')
    reviews['film_id'] = reviews.film_id.astype(str)
    if not reviews.film_id.isin(film_counts.index).all():
        raise ValueError('Review has noncanonical film ID')
    check = reviews.groupby('film_id',sort=True).size().reindex(film_counts.index,fill_value=0)
    if not (check.to_numpy()==film_counts.to_numpy()).all():
        raise ValueError('Review-level counts mismatch v02 film outputs')
    if int(reviews.is_top_critic.sum()) != spec['expected']['top_critic_review_rows']:
        raise ValueError('Top critic count changed')
    if not reviews.words_in_excerpt.ge(0).all():
        raise ValueError('Negative word count')
    cols_to_avg = ['textblob_polarity','vader_compound','textblob_subjectivity']
    top_pivot = reviews.groupby(['film_id','is_top_critic'],sort=True)[cols_to_avg].agg(['mean','size'])
    res = pd.DataFrame(index=film_counts.index)
    for label, flag in [('top',True),('other',False)]:
        # Group-level means (no review identifiers or text retained)
        for c in cols_to_avg:
            s = top_pivot[(c,'mean')].xs(flag,level='is_top_critic') if flag in top_pivot.index.get_level_values('is_top_critic') else pd.Series(dtype=float)
            res[f'{label}_mean_{c}'] = s.reindex(res.index)
    long = reviews.loc[reviews.words_in_excerpt >= 10]
    g = long.groupby('film_id',sort=True)
    res['long_review_count'] = g.size().reindex(res.index,fill_value=0)
    for col in ['textblob_polarity','vader_compound']:
        res[f'long_mean_{col}'] = g[col].mean().reindex(res.index)
        res[f'long_sd_{col}'] = g[col].std(ddof=1).reindex(res.index)
    return res.reset_index()


def design_matrix(df, spec: dict, *, include: list[str]):
    """Frozen controls; deterministic dropping of constant/collinear columns."""
    import numpy as np
    base = spec['frozen_estimands']['genre_indicators']
    controls = {
        'intercept':np.ones(len(df)),
        'critic_score_centered': df.critic_score.to_numpy(dtype=float)-50.0,
        'critic_score_centered_squared':(df.critic_score.to_numpy(dtype=float)-50.0)**2,
        'log1p_review_count': np.log1p(df.review_count.to_numpy(dtype=float)),
    }
    for era in ['1990_2004','2005_2014','2015_2023']:
        controls['era_'+era] = (df.era.to_numpy()==era).astype(float)
    for c in base:
        controls[c] = df[c].to_numpy(dtype=float)
    controls.update({c:df[c].to_numpy(dtype=float) for c in include})
    must = ['intercept','critic_score_centered','critic_score_centered_squared','log1p_review_count'] + include
    # Model focal columns must not silently disappear.
    names = list(controls.keys())
    used=[]; matrix=None; dropped=[]
    for name in names:
        x = controls[name]
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite design matrix column {name}')
        if name!='intercept' and np.ptp(x) < 1e-12:
            if name in include: raise ValueError(f'Focal feature has no variation: {name}')
            dropped.append(name); continue
        candidate = x[:,None] if matrix is None else np.column_stack([matrix,x])
        if np.linalg.matrix_rank(candidate) < candidate.shape[1]:
            if name in include: raise ValueError(f'Focal feature is collinear: {name}')
            dropped.append(name); continue
        matrix = candidate; used.append(name)
    if not all(c in used for c in must):
        raise ValueError('Important covariate dropped due to rank deficiency')
    return matrix,used,dropped


def bootstrap_linear(X, y, idx: int, *, reps:int, seed:int):
    """Ordinary film-level OLS and exact film-resampling bootstrap.

    Each row is one canonical film; unweighted film resampling thus resamples
    independent analysis units, not individual review excerpts.
    """
    import numpy as np
    n,p=X.shape
    if n < max(100, p*8):
        raise ValueError('Insufficient films to fit frozen model')
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite outcome data')
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    basepred=X@coef
    sse=float(np.sum((y-basepred)**2))
    tss=float(np.sum((y-y.mean())**2))
    r2=1-sse/tss if tss>0 else None
    rng=np.random.default_rng(seed)
    draws=np.empty(reps)
    for b in range(reps):
        draws_idx=rng.integers(0,n,size=n)
        xb,yb=X[draws_idx],y[draws_idx]
        if np.linalg.matrix_rank(xb)<p:
            raise ValueError('Bootstrap design rank deficient; preserve frozen design and investigate')
        draws[b]=np.linalg.lstsq(xb,yb,rcond=None)[0][idx]
    val=float(coef[idx]); lo,hi=np.quantile(draws,[0.025,0.975])
    pval=min(1.0, 2*min(((draws<=0).sum()+1)/(reps+1), ((draws>=0).sum()+1)/(reps+1)))
    return {'estimate':val,'ci_low':float(lo),'ci_high':float(hi),'p_boot':float(pval),'r2':r2,
            'bootstrap_reps':reps,'bootstrap_rank_failures':0}


def bootstrap_paired(values, reps:int, seed:int):
    import numpy as np
    v=np.asarray(values,dtype=float)
    if len(v)<100 or not np.isfinite(v).all(): raise ValueError('Invalid paired differences')
    rng=np.random.default_rng(seed)
    estimates=np.empty(reps)
    for i in range(reps):
        estimates[i]=v[rng.integers(0,len(v),size=len(v))].mean()
    lo,hi=np.quantile(estimates,[0.025,0.975])
    pval=min(1.0,2*min(((estimates<=0).sum()+1)/(reps+1),((estimates>=0).sum()+1)/(reps+1)))
    return {'estimate':float(v.mean()),'ci_low':float(lo),'ci_high':float(hi),'p_boot':float(pval),'bootstrap_reps':reps}


def run_one(df, spec, question: str, model: str, period: str, sensitivity: str, reps: int,seed: int):
    import numpy as np
    if question=='S3':
        if model=='textblob':
            exposure = 'sd_textblob_polarity' if sensitivity!='long10' else 'long_sd_textblob_polarity'
            mean = 'mean_textblob_polarity' if sensitivity!='long10' else 'long_mean_textblob_polarity'
        else:
            exposure='sd_vader_compound' if sensitivity!='long10' else 'long_sd_vader_compound'
            mean='mean_vader_compound' if sensitivity!='long10' else 'long_mean_vader_compound'
        y_col='absolute_gap'; include=[mean,exposure]
    elif question=='S4':
        exposure=('mean_textblob_polarity' if model=='textblob' else 'mean_vader_compound') if sensitivity!='long10' else ('long_mean_textblob_polarity' if model=='textblob' else 'long_mean_vader_compound')
        y_col='audience_score'; include=[exposure]
    else: raise ValueError('Unknown regression question')
    d=df.dropna(subset=include+[y_col]).copy()
    X,names,dropped=design_matrix(d,spec,include=include)
    y=d[y_col].to_numpy(dtype=float)
    idx=names.index(exposure)
    fitted=bootstrap_linear(X,y,idx,reps=reps,seed=seed)
    sd_exposure=float(d[exposure].std(ddof=1))
    if not math.isfinite(sd_exposure) or sd_exposure<=0: raise ValueError('Invalid exposure SD')
    extra={}
    if question=='S4':
        # Incremental in-sample explanatory R2 from adding the frozen mean-sentiment term.
        xb,_,_=design_matrix(d,spec,include=[])
        coefb=np.linalg.lstsq(xb,y,rcond=None)[0]
        tss=np.sum((y-y.mean())**2)
        r2b=float(1-np.sum((y-xb@coefb)**2)/tss) if tss>0 else None
        extra={'base_r2':r2b,'incremental_in_sample_r2':(fitted['r2']-r2b) if r2b is not None else None}
    return {'question':question,'period':period,'model':model,'sensitivity':sensitivity,'n_films':int(len(d)),
            'outcome':y_col,'predictor':exposure,'predictor_sd':sd_exposure,
            'effect_per_one_sd':fitted['estimate']*sd_exposure,
            'effect_per_one_sd_ci_low':fitted['ci_low']*sd_exposure,
            'effect_per_one_sd_ci_high':fitted['ci_high']*sd_exposure,
            'covariates_retained':'|'.join(names),'covariates_omitted_constant_or_collinear':'|'.join(dropped),
            **fitted,**extra}


def evaluate(df,spec,reps:int):
    import numpy as np
    out=[]; sensitivity=[]; summaries=[]
    base_seed=spec['inference']['seed']
    for period in ('discovery_1970_2014','replication_2015_2023'):
        frame=df[df.period==period]
        principal=frame[frame.review_count>=spec['frozen_estimands']['primary_min_reviews']]
        summary={'period':period,'n_all_films':len(frame),'n_principal':len(principal),
                 'n_top_other_paired':int(((frame.top_critic_review_count>=3)&(frame.other_critic_review_count>=3)).sum()),
                 'n_long_ge5':int((frame.long_review_count>=5).sum())}
        summaries.append(summary)
        if len(principal)<100: raise ValueError('Too few principal films in period')
        for question in ('S3','S4'):
            for model in ('textblob','vader'):
                seed=base_seed+int(hashlib.sha256(f'{question}|{period}|{model}'.encode()).hexdigest()[:8],16)
                out.append(run_one(principal,spec,question,model,period,'principal_ge5',reps,seed))
                # Sensitivity uses same regression estimand but HC3 intervals for speed.
                for min_n in spec['sensitivities']['min_reviews']:
                    sample=frame[frame.review_count>=min_n]
                    sensitivity.append(run_one_hc3(sample,spec,question,model,period,f'reviews_ge{min_n}'))
                sample_long=frame[frame.long_review_count>=5]
                sensitivity.append(run_one_hc3(sample_long,spec,question,model,period,'long10'))
        paired=frame[(frame.top_critic_review_count>=3)&(frame.other_critic_review_count>=3)]
        for method,col in [('textblob','textblob_polarity'),('vader','vader_compound'),('subjectivity','textblob_subjectivity')]:
            var=(paired[f'top_mean_{col}']-paired[f'other_mean_{col}']).dropna().to_numpy(dtype=float)
            seed=base_seed+int(hashlib.sha256(f'S5|{period}|{method}'.encode()).hexdigest()[:8],16)
            result=bootstrap_paired(var,reps,seed)
            out.append({'question':'S5','period':period,'model':method,'sensitivity':'paired_top_other_ge3_each',
                        'n_films':len(var),'outcome':f'top_minus_other_mean_{col}',
                        'predictor':'paired_within_film_difference','effect_per_one_sd':None,
                        'effect_per_one_sd_ci_low':None,'effect_per_one_sd_ci_high':None,
                        **result})
    # Prespecified BH family defined by (question, period) and must not pool across periods.
    for question in ('S3','S4','S5'):
        for period in ('discovery_1970_2014','replication_2015_2023'):
            family=[x for x in out if x['question']==question and x['period']==period]
            expected = 3 if question=='S5' else 2
            if len(family)!=expected: raise ValueError('Incomplete multiplicity family')
            q=bh_adjust([x['p_boot'] for x in family])
            for item,adjusted in zip(family,q): item['bh_q']=adjusted
    return out,sensitivity,summaries


def run_one_hc3(df,spec,question,model,period,sensitivity):
    """Exploratory robustness strata use explicit HC3, not repeated bootstrap."""
    import numpy as np
    if question=='S3':
        exposure=('sd_textblob_polarity' if model=='textblob' else 'sd_vader_compound') if sensitivity!='long10' else ('long_sd_textblob_polarity' if model=='textblob' else 'long_sd_vader_compound')
        mean=('mean_textblob_polarity' if model=='textblob' else 'mean_vader_compound') if sensitivity!='long10' else ('long_mean_textblob_polarity' if model=='textblob' else 'long_mean_vader_compound')
        include=[mean,exposure]; y_col='absolute_gap'
    else:
        exposure=('mean_textblob_polarity' if model=='textblob' else 'mean_vader_compound') if sensitivity!='long10' else ('long_mean_textblob_polarity' if model=='textblob' else 'long_mean_vader_compound')
        include=[exposure]; y_col='audience_score'
    d=df.dropna(subset=include+[y_col]); X,names,dropped=design_matrix(d,spec,include=include)
    y=d[y_col].to_numpy(float)
    if len(d)<max(100,8*X.shape[1]): raise ValueError('Insufficient robustness films')
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    residual=y-X@coef
    inv=np.linalg.pinv(X.T@X)
    leverage=np.sum((X@inv)*X,axis=1)
    if (leverage >= 1-1e-8).any():
        raise ValueError('Hat diagonal too close to unity for HC3')
    weighted=X*(residual/(1-leverage))[:,None]
    cov=inv@(weighted.T@weighted)@inv
    focal=names.index(exposure)
    se=float(np.sqrt(max(0,cov[focal,focal])))
    value=float(coef[focal]); z=value/se if se>0 else (float('inf') if value else 0.0)
    p=float(math.erfc(abs(z)/math.sqrt(2)))
    return {'question':question,'period':period,'model':model,'sensitivity':sensitivity,
            'n_films':len(d),'predictor':exposure,'outcome':y_col,
            'estimate':value,'ci_low':value-1.9599639845*se,'ci_high':value+1.9599639845*se,
            'p_hc3':p,'method':'HC3 (sensitivity only)',
            'dropped_controls':'|'.join(dropped)}


def safe_float(x):
    import numpy as np
    if x is None:return None
    if isinstance(x,(bool,str,int)):return x
    if isinstance(x,(float,np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    return x


def as_csv(path, rows):
    # Schema is union of rows in their first-seen column order.
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh, fieldnames=keys,lineterminator='\n')
        writer.writeheader(); writer.writerows([{k:safe_float(v) for k,v in row.items()} for row in rows])


def make_svg(path, rows):
    """Simple independent SVG summary for S3 and S4, with no external plotting dep."""
    chosen=[r for r in rows if r['question'] in ('S3','S4')]
    n=len(chosen); width=1080; height=110+58*n
    vals=[v for r in chosen for v in (r['effect_per_one_sd_ci_low'],r['effect_per_one_sd_ci_high'])]
    bound=max(1,max(abs(v) for v in vals))*1.10
    left,right=555,1025; mid=(left+right)/2; scale=(right-left)/(2*bound)
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="28" y="38" font-family="Arial" font-size="20" font-weight="bold">Phase 6S v0.4: conditional film-level associations</text>',
           '<text x="28" y="63" font-family="Arial" font-size="13" fill="#444">Effect per 1 SD of algorithm-estimated feature; film-bootstrap 95% CI</text>',
           f'<line x1="{mid}" x2="{mid}" y1="79" y2="{height-50}" stroke="#999" stroke-dasharray="5,5"/>']
    for i,r in enumerate(chosen):
        y=105+58*i
        label=f'{r["question"]} / {r["model"]} / {"1970–2014" if r["period"].startswith("discovery") else "2015–2023"}'
        v=r['effect_per_one_sd']; lo=r['effect_per_one_sd_ci_low'];hi=r['effect_per_one_sd_ci_high']
        x0=mid+lo*scale; x1=mid+hi*scale;x=mid+v*scale
        lines.extend([f'<text x="28" y="{y+5}" font-family="Arial" font-size="14">{html.escape(label)}</text>',
                      f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y}" y2="{y}" stroke="#1b6f91" stroke-width="3"/>',
                      f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{y-7}" y2="{y+7}" stroke="#1b6f91"/>',
                      f'<line x1="{x1:.1f}" x2="{x1:.1f}" y1="{y-7}" y2="{y+7}" stroke="#1b6f91"/>',
                      f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="#1b6f91"/>',
                      f'<text x="{right-5}" y="{y+25}" font-family="Arial" font-size="11" fill="#555" text-anchor="end">{v:+.2f} [{lo:+.2f}, {hi:+.2f}] score points</text>'])
    lines.append(f'<text x="28" y="{height-23}" font-family="Arial" font-size="12" fill="#555">Post-outcome associations only • Not human-validated sentiment • No causal claims</text>')
    lines.append('</svg>')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def ensure_no_outputs(root: Path,spec: dict):
    out=spec['outputs']; dest=root/out['directory']; feat=root/out['analysis_frame']
    artifacts=[dest/out[k] for k in ('primary_results','sensitivity_results','period_summary','report','summary','figure_svg')]+[feat]
    if any(p.exists() for p in artifacts):
        raise FileExistsError('Phase 6S v0.4 output exists: archive it; this build refuses to overwrite anything')
    return dest, feat, artifacts


def run(root: Path, *, test_reps:int | None=None):
    import pandas as pd
    spec=get_json(root/CONFIG)
    if spec['phase']!='6S' or spec['version']!='v0.4': raise ValueError('Unexpected v0.4 spec')
    if test_reps is not None and test_reps!=spec['inference']['bootstrap_repetitions']:
        raise ValueError('Production cannot override frozen bootstrap repetitions')
    dest,feat,artifacts=ensure_no_outputs(root,spec)
    pins=verify_upstream(root,spec)
    df=validate_master_and_films(root,spec)
    aux=auxiliary_review_aggregates(root,spec,df.set_index('film_id').review_count)
    frame=df.merge(aux,on='film_id',validate='one_to_one',how='left',sort=False)
    # Keep output frame restricted to numeric/analytical film attributes; no critic names, review IDs or text.
    keep=['film_id','release_year_us','period','era','critic_score','audience_score',
          'absolute_gap','signed_gap_audience_minus_critic','review_count',
          'top_critic_review_count','other_critic_review_count',
          'long_review_count','mean_textblob_polarity','sd_textblob_polarity',
          'mean_textblob_subjectivity','mean_vader_compound','sd_vader_compound',
          'method_disagreement_rate','top_mean_textblob_polarity','other_mean_textblob_polarity',
          'top_mean_textblob_subjectivity','other_mean_textblob_subjectivity',
          'top_mean_vader_compound','other_mean_vader_compound','long_mean_textblob_polarity',
          'long_sd_textblob_polarity','long_mean_vader_compound','long_sd_vader_compound'] + spec['frozen_estimands']['genre_indicators']
    frame=frame[keep]
    primary,sens,summaries=evaluate(frame,spec,spec['inference']['bootstrap_repetitions'])
    if len(primary)!=14 or len(sens)!=24 or len(summaries)!=2:
        raise ValueError('Incomplete predeclared result set')
    # Data artifacts are staged; no output files are changed before all analyses pass.
    with tempfile.TemporaryDirectory(prefix='phase6s_v04_') as scratch:
        tmp=Path(scratch)
        frame.to_parquet(tmp/'analysis_frame.parquet',index=False,engine='pyarrow',compression='zstd')
        as_csv(tmp/'primary_results.csv',primary)
        as_csv(tmp/'sensitivity_results.csv',sens)
        as_csv(tmp/'period_summary.csv',summaries)
        make_svg(tmp/'figure_primary_effects.svg',primary)
        shapes={'rows':len(frame),'review_rows':int(frame.review_count.sum()),'text_films':int((frame.review_count>0).sum()),
                'primary_ge5_films':int((frame.review_count>=5).sum()),
                'paired_ge3_films':int(((frame.top_critic_review_count>=3)&(frame.other_critic_review_count>=3)).sum())}
        hashes={a:sha256(tmp/a) for a in ['analysis_frame.parquet','primary_results.csv','sensitivity_results.csv','period_summary.csv','figure_primary_effects.svg']}
        report={'phase':'6S','version':'v0.4','status':'PASS_V04_FILM_LEVEL_OBSERVATIONAL',
                'spec_sha256':sha256(root/CONFIG),'upstream':pins,
                'data_shapes':shapes,'period_summary':summaries,
                'outcomes_tested':['S3_abs_gap','S4_audience_score','S5_top_minus_other'],
                'primary_results':primary,'sensitivity_results':sens,
                'multiplicity':'BH within (question, period); primary only',
                'inference':'499 exact film-level paired/OLS bootstrap resamples; sensitivities use HC3',
                'human_annotation_used':False,'human_sentiment_accuracy_claimed':False,
                'causal_or_prerelease_prediction_claimed':False,
                'no_previous_phase_files_modified':True,
                'output_sha256':hashes,
                'output_paths':{'analysis_frame':spec['outputs']['analysis_frame'],
                    **{k:str((Path(spec['outputs']['directory'])/v).as_posix()) for k,v in spec['outputs'].items() if k not in ('directory','analysis_frame')}},
                'limitations':['Algorithm-estimated lexical sentiment lacks independent human validation',
                    'Reviews reflect post-release textual excerpts, not pre-release knowledge',
                    'Reviewer selection, review length, and archival representation can vary by film and era',
                    'Rotten Tomatoes critic score mechanically overlaps review-based sentiment',
                    'Within-period incremental R2 is descriptive in-sample model fit, not out-of-sample forecasting',
                    'Descriptive conditional associations cannot identify causal mechanisms']}
        (tmp/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        lines=['DMC PHASE 6S v0.4 — FILM-LEVEL OBSERVATIONAL SENTIMENT ANALYSIS',
               'STATUS: PASS_V04_FILM_LEVEL_OBSERVATIONAL',
               f'Films: {shapes["rows"]}; scored excerpts represented: {shapes["review_rows"]}',
               'Human annotations: DEFERRED/NOT USED; original 400/80 design preserved',
               'Primary estimands: S3 dispersion vs absolute critic-audience gap; S4 conditional audience score; S5 paired Top Critic minus other critics',
               'Effects are computational associations, NOT human-validation accuracy, causal inference, or pre-release prediction.',
               'Primary results (BH q values are within question x period):']
        for v in primary:
            value=v['effect_per_one_sd'] if v['question']!='S5' else v['estimate']
            label='points per 1SD' if v['question']!='S5' else 'paired score units'
            lines.append(f'  {v["question"]} {v["period"]} {v["model"]}: N={v["n_films"]} effect={value:+.5f} {label}, p_boot={v["p_boot"]:.4g}, BH_q={v["bh_q"]:.4g}')
        lines.extend(['Primary bootstrap: 499 film-level replicates; exploratory support/length sensitivities: HC3.',
                      'No earlier phase artifacts overwritten or modified.'])
        (tmp/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        dest.mkdir(parents=True,exist_ok=True);feat.parent.mkdir(parents=True,exist_ok=True)
        mapping={'primary_results.csv':dest/'primary_results.csv','sensitivity_results.csv':dest/'sensitivity_results.csv',
                 'period_summary.csv':dest/'period_summary.csv','figure_primary_effects.svg':dest/'figure_primary_effects.svg',
                 'report.json':dest/'report.json','summary.txt':dest/'summary.txt','analysis_frame.parquet':feat}
        if any(p.exists() for p in mapping.values()): raise FileExistsError('Phase 6S v0.4 output raced with another process')
        for from_name,to_path in mapping.items(): os.replace(tmp/from_name,to_path)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    args=p.parse_args(argv)
    try:
        r=run(args.root.resolve())
        print('\n'.join((f'STATUS: {r["status"]}',f'Film rows: {r["data_shapes"]["rows"]}',
                         f'Primary tests: {len(r["primary_results"])}',
                         f'Sensitivity tests: {len(r["sensitivity_results"])}',
                         'Human annotation used: NO; prior model files changed: NO',
                         'Report: reports/phase6s/v04_film_level/report.json')))
        return 0
    except Exception as exc:
        print(f'PHASE 6S V0.4 FAIL: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 1

if __name__=='__main__':raise SystemExit(main())
