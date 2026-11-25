#!/usr/bin/env python3
"""DMC 6S v0.5, immutable and reversible post-outcome robustness extension.

Inputs: frozen v0.4 film-level analysis frame and report, never review text.
Outputs: separate v0.5 aggregate estimates (no film identifiers or annotations).
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, tempfile
from pathlib import Path

SPEC = Path('config/phase6s_v05_robustness_spec.json')
PERIODS=('discovery_1970_2014','replication_2015_2023')
GENRES=('genre_action','genre_comedy','genre_drama','genre_horror','genre_documentary','genre_animation','genre_romance','genre_mystery_thriller')
METHODS={'textblob':'mean_textblob_polarity','vader':'mean_vader_compound'}
TOP_COLUMNS={'textblob_polarity':('top_mean_textblob_polarity','other_mean_textblob_polarity'),
             'vader_compound':('top_mean_vader_compound','other_mean_vader_compound'),
             'textblob_subjectivity':('top_mean_textblob_subjectivity','other_mean_textblob_subjectivity')}


def sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): digest.update(b)
    return digest.hexdigest()


def read_json(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    if not rows:raise ValueError('Cannot export empty table')
    fields=list(rows[0])
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader();w.writerows(rows)


def choose_columns(cols, included, idx=None):
    """Match v0.4's ordered constant/collinearity exclusions, using training rows only.

    For cross-validation, selection only sees training-film covariates, not test films.
    """
    import numpy as np
    idx = np.arange(len(next(iter(cols.values())))) if idx is None else np.asarray(idx,dtype=int)
    chosen=[]; matrix=None; dropped=[]
    for name,col in cols.items():
        x=np.asarray(col,dtype=float)[idx]
        if not np.isfinite(x).all():raise ValueError('Non-finite covariate '+name)
        if name!='intercept' and np.ptp(x)<1e-12:
            if name in included:raise ValueError('Focal feature constant '+name)
            dropped.append(name);continue
        candidate=x[:,None] if matrix is None else np.column_stack([matrix,x])
        if np.linalg.matrix_rank(candidate)<candidate.shape[1]:
            if name in included:raise ValueError('Focal feature collinear '+name)
            dropped.append(name);continue
        matrix=candidate;chosen.append(name)
    if not all(name in chosen for name in ['intercept','critic_score_centered','critic_score_centered_squared','log1p_review_count']+included):
        raise ValueError('Required controls dropped')
    return chosen,dropped


def covariates(d, included):
    import numpy as np
    critic=d.critic_score.to_numpy(dtype=float)
    cols={'intercept':np.ones(len(d),dtype=float),
          'critic_score_centered':critic-50.,
          'critic_score_centered_squared':(critic-50.)**2,
          'log1p_review_count':np.log1p(d.review_count.to_numpy(dtype=float))}
    eras=d.era.astype(str).to_numpy()
    for k in ('1990_2004','2005_2014','2015_2023'):
        cols['era_'+k]=(eras==k).astype(float)
    for c in GENRES:cols[c]=d[c].to_numpy(dtype=float)
    for c in included:cols[c]=d[c].to_numpy(dtype=float)
    return cols


def matrix(cols,names,idx=None):
    import numpy as np
    if idx is None:return np.column_stack([cols[c] for c in names])
    return np.column_stack([cols[c][idx] for c in names])


def bh_adjust(p_values):
    import numpy as np
    p=np.asarray(p_values,dtype=float)
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):raise ValueError('Invalid p values')
    n=len(p);order=np.argsort(p,kind='stable')
    q=np.minimum(1.0,np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1])
    res=np.empty(n,dtype=float);res[order]=q
    return res.tolist()


def load_frozen(root,spec):
    import pandas as pd
    if spec.get('version')!='v0.5' or spec.get('phase')!='6S':raise ValueError('Wrong spec')
    for key,digest in spec['frozen_hashes'].items():
        p=root/spec['inputs'][key]
        if not p.is_file() or sha256(p)!=digest:raise ValueError('Changed or missing frozen upstream: '+key)
    report_path=root/spec['inputs']['v04_report'];v04=read_json(report_path)
    if v04.get('status')!='PASS_V04_FILM_LEVEL_OBSERVATIONAL' or v04.get('human_annotation_used') is not False:
        raise ValueError('v0.4 status or human-annotation handling invalid')
    for key,alias in [('v04_frame','analysis_frame.parquet'),('v04_primary','primary_results.csv'),('v04_sensitivity','sensitivity_results.csv')]:
        if v04['output_sha256'].get(alias)!=spec['frozen_hashes'][key]:
            raise ValueError('v0.4 report does not match pinned output: '+key)
    if v04.get('spec_sha256')!=spec['frozen_hashes']['v04_spec']:raise ValueError('v0.4 config has changed')
    frame=pd.read_parquet(root/spec['inputs']['v04_frame'])
    if len(frame)!=spec['expected']['films'] or not frame.film_id.is_unique or frame.film_id.isna().any():
        raise ValueError('Canonical film coverage invalid')
    if int(frame.review_count.sum())!=spec['expected']['review_rows']:
        raise ValueError('Review-support counts do not reconcile')
    if frame.loc[frame.review_count==0,['mean_textblob_polarity','mean_vader_compound']].notna().any().any():
        raise ValueError('Unreviewed film scored')
    if set(frame.period)!=set(PERIODS):raise ValueError('Unknown period')
    for period,n in zip(PERIODS,(spec['expected']['n_principal_discovery'],spec['expected']['n_principal_replication'])):
        p=frame[frame.period==period]
        if int((p.review_count>=5).sum())!=n:raise ValueError('Principal film counts changed')
    for period,n in zip(PERIODS,(spec['expected']['n_paired_discovery'],spec['expected']['n_paired_replication'])):
        p=frame[frame.period==period]
        if int(((p.top_critic_review_count>=3)&(p.other_critic_review_count>=3)).sum())!=n:
            raise ValueError('Paired critic counts changed')
    if any(col in frame.columns for col in ('reviewText','criticName','reviewId','annotation_id','notes')):
        raise ValueError('Prohibited review/private columns in v0.4 frame')
    return frame,v04


def ols_slope(df,focal,idx=None):
    import numpy as np
    incl=[focal];cols=covariates(df,incl);chosen,_=choose_columns(cols,incl,idx)
    X=matrix(cols,chosen,idx); y=df.audience_score.to_numpy(dtype=float)
    if idx is not None:y=y[idx]
    return float(np.linalg.lstsq(X,y,rcond=None)[0][chosen.index(focal)])


def check_reproduce(df,report,tolerance=1e-7):
    """Proof the v0.5 S4 specification exactly recovers all four frozen v0.4 OLS slopes."""
    out=[]
    for period in PERIODS:
        d=df[(df.period==period)&(df.review_count>=5)].sort_values('film_id')
        for model,focal in METHODS.items():
            observed=ols_slope(d,focal)
            rows=[r for r in report['primary_results'] if r['question']=='S4' and r['period']==period and r['model']==model]
            if len(rows)!=1 or not math.isclose(observed,rows[0]['estimate'],rel_tol=tolerance,abs_tol=tolerance):
                raise ValueError(f'Failed to reproduce frozen v0.4 S4 {period} {model}: {observed}')
            out.append({'period':period,'model':model,'slope':observed})
    return out


def era_comparison(frame,spec):
    """Within-era film bootstrap of cross-era S4 slopes using equal-film weighting.

    One paired resampling draw per era is shared between both sentiment instruments.
    Standardized differences scale each coefficient by its fixed within-era SD.
    """
    import numpy as np
    nboot=spec['analysis']['s4_interaction_bootstrap_reps']; seed=spec['analysis']['bootstrap_seed']
    rng=np.random.default_rng(seed)
    periods={p:frame[(frame.period==p)&(frame.review_count>=5)].sort_values('film_id') for p in PERIODS}
    fitted={};sds={};XY={};draws={m:{p:np.empty(nboot) for p in PERIODS} for m in METHODS}
    for p,d in periods.items():
        for m,focal in METHODS.items():
            cols=covariates(d,[focal]);names,_=choose_columns(cols,[focal]);X=matrix(cols,names)
            y=d.audience_score.to_numpy(dtype=float)
            XY[(m,p)]=(X,y,names.index(focal))
            fitted[(m,p)]=float(np.linalg.lstsq(X,y,rcond=None)[0][names.index(focal)])
            sds[(m,p)]=float(d[focal].std(ddof=1))
    for b in range(nboot):
        for p,d in periods.items():
            indices=rng.integers(0,len(d),size=len(d))
            for m in METHODS:
                X,y,ix=XY[(m,p)]
                # Rare rank deficiencies are rejected instead of silently dropping columns.
                if np.linalg.matrix_rank(X[indices])<X.shape[1]:raise ValueError('Bootstrap rank deficient')
                draws[m][p][b]=np.linalg.lstsq(X[indices],y[indices],rcond=None)[0][ix]
    out=[]
    for m in METHODS:
        pa,pb=PERIODS
        diff=draws[m][pb]-draws[m][pa]
        standardized=draws[m][pb]*sds[(m,pb)]-draws[m][pa]*sds[(m,pa)]
        pval=min(1.,2.*min(((diff<=0).sum()+1)/(nboot+1),((diff>=0).sum()+1)/(nboot+1)))
        lo,hi=np.quantile(diff,[0.025,0.975]);std_lo,std_hi=np.quantile(standardized,[0.025,0.975])
        out.append({'model':m,'n_discovery':len(periods[pa]),'n_replication':len(periods[pb]),
                    'discovery_slope_raw':fitted[(m,pa)],'replication_slope_raw':fitted[(m,pb)],
                    'replication_minus_discovery_slope_raw':fitted[(m,pb)]-fitted[(m,pa)],
                    'raw_diff_ci_low':float(lo),'raw_diff_ci_high':float(hi),'p_boot':float(pval),
                    'discovery_exposure_sd':sds[(m,pa)],'replication_exposure_sd':sds[(m,pb)],
                    'replication_minus_discovery_effect_per_era_sd':fitted[(m,pb)]*sds[(m,pb)]-fitted[(m,pa)]*sds[(m,pa)],
                    'standardized_diff_ci_low':float(std_lo),'standardized_diff_ci_high':float(std_hi),
                    'bootstrap_reps':nboot,'method':'stratified_film_bootstrap_period_slope_difference'})
    q=bh_adjust([r['p_boot'] for r in out])
    for row,value in zip(out,q):row['bh_q']=value
    return out


def folds_for_ids(ids,k,salt):
    """Deterministic, near-balanced film-level folds via stable salted SHA256 sort."""
    keyed=sorted(range(len(ids)),key=lambda i:(hashlib.sha256((salt+'|'+str(ids[i])).encode()).hexdigest(),str(ids[i])))
    group=[None]*len(ids)
    for rank,i in enumerate(keyed):group[i]=rank%k
    return group


def oof_metrics(d,features,groups):
    import numpy as np
    n=len(d);actual=d.audience_score.to_numpy(dtype=float)
    pred=np.full(n,np.nan)
    columns=covariates(d,features);groups=np.asarray(groups)
    for fold in sorted(set(groups)):
        train=np.flatnonzero(groups!=fold);test=np.flatnonzero(groups==fold)
        names,_=choose_columns(columns,features,train)
        Xtr=matrix(columns,names,train);Xte=matrix(columns,names,test)
        coeff=np.linalg.lstsq(Xtr,actual[train],rcond=None)[0]
        pred[test]=Xte@coeff
    if not np.isfinite(pred).all():raise ValueError('Missing out-of-fold predictions')
    sse=np.sum((actual-pred)**2);tss=np.sum((actual-actual.mean())**2)
    if tss<=0:raise ValueError('Constant outcome')
    return {'oof_r2':float(1-sse/tss),'oof_mae':float(np.mean(np.abs(actual-pred))),
            'oof_rmse':float(np.sqrt(np.mean((actual-pred)**2)))}


def heldout_cv(frame,spec):
    rows=[];k=spec['analysis']['s4_heldout_folds'];seed=spec['analysis']['fold_seed']
    for period in PERIODS:
        d=frame[(frame.period==period)&(frame.review_count>=5)].sort_values('film_id').reset_index(drop=True)
        folds=folds_for_ids(d.film_id.to_list(),k,seed+'|'+period)
        base=oof_metrics(d,[],folds)
        for model,features in [('baseline',[]),('textblob',[METHODS['textblob']]),('vader',[METHODS['vader']]),
                               ('both',[METHODS['textblob'],METHODS['vader']])]:
            metric=base if model=='baseline' else oof_metrics(d,features,folds)
            rows.append({'period':period,'model':model,'n_films':len(d),'folds':k,
                         **metric,'baseline_oof_r2':base['oof_r2'],'delta_oof_r2_vs_baseline':metric['oof_r2']-base['oof_r2'],
                         'baseline_oof_mae':base['oof_mae'],'delta_oof_mae_vs_baseline':metric['oof_mae']-base['oof_mae'],
                         'interpretation':'retrospective_held_out_not_prerelease_prediction'})
    return rows


def s5_support(frame,spec,report):
    import numpy as np
    rows=[];z=spec['analysis']['confidence_interval_normal_approx']
    for period in PERIODS:
        d=frame[frame.period==period]
        for min_each in spec['analysis']['s5_min_reviews_each']:
            matched=d[(d.top_critic_review_count>=min_each)&(d.other_critic_review_count>=min_each)]
            if len(matched)<100:raise ValueError('Too few paired films in S5 sensitivity')
            for method,(a,b) in TOP_COLUMNS.items():
                diffs=(matched[a]-matched[b]).to_numpy(dtype=float)
                if not np.isfinite(diffs).all():raise ValueError('Non-finite paired S5 comparisons')
                mean=float(diffs.mean());se=float(diffs.std(ddof=1)/np.sqrt(len(diffs)))
                pval=math.erfc(abs(mean/se)/math.sqrt(2)) if se>0 else (0. if mean!=0 else 1.)
                rows.append({'period':period,'method':method,'min_reviews_each':min_each,
                             'n_films':len(diffs),'mean_top_minus_other':mean,
                             'ci_low_normal':mean-z*se,'ci_high_normal':mean+z*se,
                             'p_normal_approx':pval,'mean_diff_se':se,
                             'interval_method':'normal_approx_over_equal_weight_film_differences_exploratory'})
                if min_each==3:
                    mkey='textblob' if method=='textblob_polarity' else ('vader' if method=='vader_compound' else 'subjectivity')
                    prev=[r for r in report['primary_results'] if r['question']=='S5' and r['period']==period and r['model']==mkey]
                    if len(prev)!=1 or not math.isclose(mean,prev[0]['estimate'],abs_tol=1e-9,rel_tol=1e-9):
                        raise ValueError('S5 baseline fails to reproduce frozen v0.4 estimate')
    return rows


def s3_closeout(report):
    rows=[{'period':r['period'],'model':r['model'],'effect_per_one_sd':r['effect_per_one_sd'],
           'p_boot':r['p_boot'],'bh_q':r['bh_q'],'ci_low':r['effect_per_one_sd_ci_low'],
           'ci_high':r['effect_per_one_sd_ci_high']} for r in report['primary_results'] if r['question']=='S3']
    if len(rows)!=4:raise ValueError('Expected four S3 primary estimates')
    stable=all(r['bh_q']<0.05 for r in rows) and len({math.copysign(1,r['effect_per_one_sd']) for r in rows})==1
    return {'research_question':'S3','status':'ROBUST_ASSOCIATION' if stable else 'NOT_ROBUST_IN_V04',
            'evidence_origin':'frozen_v04_primary_no_new_s3_refitting',
            'robustness_criterion':'BH_q_below_0.05_for_both_methods_and_periods_same_sign',
            'primary_estimates':rows,
            'interpretation':'Insufficient robust computational evidence of a stable dispersion/gap relationship' if not stable else 'Association meets predefined cross-method and cross-period criterion; not causal'}


def ensure_new_outputs(root,spec):
    out=root/spec['outputs']['directory']
    targets=[out/spec['outputs'][key] for key in ('s4_era_comparison','s4_heldout','s5_robustness','s3_closeout','report','summary')]
    if any(p.exists() for p in targets):raise FileExistsError('v0.5 output already exists; never overwrite. Preserve historical run.')
    return out,targets


def run(root:Path):
    import pandas as pd
    spec=read_json(root/SPEC)
    out,_=ensure_new_outputs(root,spec)
    frame,v04=load_frozen(root,spec)
    replication=check_reproduce(frame,v04)
    era=era_comparison(frame,spec)
    cv=heldout_cv(frame,spec)
    s5=s5_support(frame,spec,v04)
    s3=s3_closeout(v04)
    with tempfile.TemporaryDirectory(prefix='dmc_phase6s_v05_') as td:
        scratch=Path(td)
        entries={'s4_era_comparison':'s4_era_comparison.csv','s4_heldout':'s4_heldout_cv.csv',
                 's5_robustness':'s5_review_support.csv','s3_closeout':'s3_closeout.json',
                 'report':'report.json','summary':'summary.txt'}
        write_csv(scratch/entries['s4_era_comparison'],era)
        write_csv(scratch/entries['s4_heldout'],cv)
        write_csv(scratch/entries['s5_robustness'],s5)
        (scratch/entries['s3_closeout']).write_text(json.dumps(s3,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        hashes={key:sha256(scratch/entries[key]) for key in ('s4_era_comparison','s4_heldout','s5_robustness','s3_closeout')}
        report={'phase':'6S','version':'v0.5','status':'PASS_V05_ROBUSTNESS_COMPUTATIONAL_ONLY',
                'spec_sha256':sha256(root/SPEC),'v04_report_sha256':sha256(root/spec['inputs']['v04_report']),
                'upstream_pins':spec['frozen_hashes'],'reproduced_v04_s4':replication,
                's4_era_comparison':era,'s4_heldout_cv':cv,'s5_review_support':s5,'s3_closeout':s3,
                'output_sha256':hashes,'input_film_rows':len(frame),'score_support':int(frame.review_count.sum()),
                'human_annotation_used':False,'human_accuracy_claimed':False,'causal_or_prerelease_claimed':False,
                'previous_phase_outputs_modified':False,'new_output_path':str(spec['outputs']['directory']),
                'limitations':spec['analysis']['claim_limitations']}
        (scratch/entries['report']).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
        lines=['DMC Phase 6S v0.5 — Frozen v0.4 robustness extension',
               'STATUS: PASS_V05_ROBUSTNESS_COMPUTATIONAL_ONLY',
               f"Film rows={len(frame)} review support={int(frame.review_count.sum())}",
               'S4: formal film-bootstrap comparison of historical slopes (raw units and era-standardized effects):']
        for r in era:
            lines.append(f"  {r['model']}: raw period difference={r['replication_minus_discovery_slope_raw']:+.6f}; 95% CI [{r['raw_diff_ci_low']:+.6f}, {r['raw_diff_ci_high']:+.6f}]; BH q={r['bh_q']:.4g}")
        lines.append('S4: deterministic five-fold retrospective held-out film-level R2/MAE (not pre-release prediction):')
        for r in cv:
            lines.append(f"  {r['period']} {r['model']}: out-of-fold R2={r['oof_r2']:.6f}; delta vs baseline={r['delta_oof_r2_vs_baseline']:+.6f}; MAE delta={r['delta_oof_mae_vs_baseline']:+.6f}")
        lines.extend([f"S5: 18 paired support checks across 3/5/10 min reviews per critic group; numerical effects only, no accuracy claims.",
                      f"S3: {s3['status']}; no new S3 model selected.",
                      'No annotations consumed and no frozen artifacts overwritten.'])
        (scratch/entries['summary']).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        out.mkdir(parents=True,exist_ok=True)
        for key,filename in entries.items():
            target=out/spec['outputs'][key]
            if target.exists():raise FileExistsError('Output target race; refuse to overwrite '+str(target))
        for key,filename in entries.items():os.replace(scratch/filename,out/spec['outputs'][key])
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'))
    a=p.parse_args(argv)
    try:
        result=run(a.root.resolve())
        print(json.dumps({'status':result['status'],'film_rows':result['input_film_rows'],
                          's4_era_tests':len(result['s4_era_comparison']),'heldout_rows':len(result['s4_heldout_cv']),
                          's5_support_rows':len(result['s5_review_support']),
                          'report':str(result['new_output_path'])+'/report.json'},indent=2));return 0
    except Exception as ex:
        print(f'PHASE 6S v0.5 FAILED: {type(ex).__name__}: {ex}',file=sys.stderr);return 1

if __name__=='__main__':raise SystemExit(main())
