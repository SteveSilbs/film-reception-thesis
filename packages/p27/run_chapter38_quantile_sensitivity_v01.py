#!/usr/bin/env python3
"""DMC Chapter 3.8 v0.1: exploratory quantile bootstrap precision & era sensitivity.

Read-only continuation of two post-selected Phase 3.7 tests. Reuses all successful
prior resamples under the same seed/indices and creates an independent output
folder. Period restrictions compare coefficients; they are not new tests.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import chapter37_frozen_v01 as old

EXPECTED_OLD_SHA = '26de9226a95c2b603fa35ea3925db8f3716de6e4638896fd17797838534cd3f2'
DEFAULT_REPS = 299


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def check_frozen():
    if digest(Path(old.__file__)) != EXPECTED_OLD_SHA:
        raise ValueError('Frozen Phase 3.7 script mismatch; refusing to proceed')


def validate_prior(directory, source_hashes, f, X, *, min_draws=99):
    """Do not trust prior results solely because their expected filenames exist."""
    directory=Path(directory)
    names={'spec': 'chapter37_run_spec.json',
           'draws': 'chapter37_bootstrap_replicates.csv',
           'tests': 'chapter37_two_preselected_quantile_tests.csv',
           'parity': 'chapter37_estimator_parity.csv'}
    paths={k:directory/v for k,v in names.items()}
    missing=[str(p) for p in paths.values() if not p.is_file()]
    if missing:raise FileNotFoundError('Original Phase 3.7 output missing: '+', '.join(missing))
    spec=json.loads(paths['spec'].read_text(encoding='utf-8'))
    if spec.get('status')!='PASS_EXPLORATORY_POST_SELECTION_BOOTSTRAP':
        raise ValueError('Phase 3.7 run did not pass quality gate')
    if spec.get('input_hashes')!=source_hashes:
        raise ValueError('Phase 3.7 source hashes do not match current frozen inputs')
    if spec.get('frozen_script_sha256')!=old.SCRIPT_SHA:
        raise ValueError('Phase 3.7 frozen feature-engineering SHA mismatch')
    if spec.get('hypotheses')!=list(old.HYPOTHESES):
        raise ValueError('Phase 3.7 hypotheses do not match frozen specification')
    if spec.get('seed') != old.SEED:
        raise ValueError('Phase 3.7 seed differs from registered 2026')
    if spec.get('solver') != 'sklearn QuantileRegressor alpha=0 HiGHS exact LP':
        raise ValueError('Phase 3.7 solver mismatch')
    if spec.get('resample_unit')!='film':
        raise ValueError('Phase 3.7 resample unit mismatch')
    B=int(spec['bootstrap_reps'])
    if B<min_draws:raise ValueError('Phase 3.7 has too few bootstrap resamples')
    d=pd.read_csv(paths['draws'])
    if not {'replicate','status','D01_delta','G01_delta'}.issubset(d):
        raise ValueError('Phase 3.7 draws schema invalid')
    if len(d)!=B or d.replicate.isna().any() or d.replicate.duplicated().any() or set(d.replicate.astype(int))!=set(range(1,B+1)):
        raise ValueError('Phase 3.7 draw IDs not contiguous')
    if (d.status!='OK').any():raise ValueError('This Phase 3.8 release requires all original bootstrap replicates successful')
    if not np.isfinite(d[['D01_delta','G01_delta']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite original bootstrap estimates')
    tests=pd.read_csv(paths['tests']); parity=pd.read_csv(paths['parity'])
    if len(tests)!=2 or set(tests.hypothesis_id)!={'D01','G01'} or len(parity)!=2:
        raise ValueError('Original Phase 3.7 test/estimator rows invalid')
    if tests.source_estimator_parity_review.astype(str).str.lower().eq('true').any():
        raise ValueError('Historical estimator parity requires review')
    obs,_=old.fit_two_tests(f,X)
    reconstructed=old.family_inference(obs,d,minimum=min_draws).set_index('hypothesis_id')
    for row in tests.itertuples():
        ID=row.hypothesis_id
        if not np.isclose(float(row.observed_delta),obs[ID],atol=1e-5,rtol=0):
            raise ValueError('Original observed estimate does not reproduce for '+ID)
        if not np.isclose(float(row.p_holm_two_selected),reconstructed.loc[ID,'p_holm_two_selected'],atol=1e-10):
            raise ValueError('Original Holm p mismatch for '+ID)
    return d,tests,spec,{k:digest(v) for k,v in paths.items()},obs


def era_sensitivity(f,X, observed, minimum_rows=100):
    """Run exact unpenalized quantile specifications on selected release cohorts."""
    year=f['release_year'].to_numpy(dtype=int)
    splits=[('full_corpus',np.ones(len(f),dtype=bool)),
            ('exclude_1970s',year>=1980),
            ('exclude_2019_to_2023',year<=2018),
            ('years_1980_to_2018',(year>=1980)&(year<=2018))]
    rows=[]
    for label,mask in splits:
        n=int(mask.sum()); x=X.loc[mask]; fr=f.loc[mask]
        rank=np.linalg.matrix_rank(x.to_numpy(dtype=float)) if n>=minimum_rows else -1
        good=n>=minimum_rows and rank==X.shape[1]
        if good:
            try:
                effects,parts=old.fit_two_tests(fr,x)
                status='FIT'
            except Exception as ex:
                good=False; status='FIT_ERROR:'+str(ex)[:150]
        else:status='SKIP_INSUFFICIENT_ROWS' if n<minimum_rows else 'SKIP_RANK_DEFICIENT'
        for spec in old.HYPOTHESES:
            ID=spec['id']; est=float(effects[ID]) if good else np.nan
            rows.append({'period':label,'hypothesis_id':ID,'target':spec['target'],
                         'feature':spec['feature'],'n_films':n,'design_rank':int(rank),
                         'design_terms':X.shape[1],'status':status,'q10_coef':float(parts[ID]['q10']) if good else np.nan,
                         'q90_coef':float(parts[ID]['q90']) if good else np.nan,
                         'q90_minus_q10':est,'full_sample_delta':float(observed[ID]),
                         'change_vs_full':est-observed[ID] if good else np.nan,
                         'same_direction_as_full':bool(np.sign(est)==np.sign(observed[ID])) if good else False})
    return pd.DataFrame(rows)


def validate_checkpoint(checkpoint, old_draws, n_reps):
    d=pd.read_csv(checkpoint)
    if not {'replicate','status','D01_delta','G01_delta'}.issubset(d):
        raise ValueError('Phase 3.8 checkpoint lacks columns')
    if d.replicate.duplicated().any() or d.replicate.isna().any():
        raise ValueError('Duplicate/missing bootstrap IDs')
    if set(d.replicate.astype(int))!=set(range(1,len(d)+1)):
        raise ValueError('Noncontiguous Phase 3.8 bootstrap checkpoint')
    if len(d)>n_reps:raise ValueError('Checkpoint has more replicates than requested')
    head=d[d.replicate<=len(old_draws)].sort_values('replicate')
    if len(head)!=len(old_draws) or not head[['replicate','status']].reset_index(drop=True).equals(old_draws[['replicate','status']].reset_index(drop=True)):
        raise ValueError('Original Phase 3.7 bootstrap IDs have changed')
    for name in ['D01_delta','G01_delta']:
        if not np.allclose(head[name].to_numpy(dtype=float),old_draws[name].to_numpy(dtype=float),rtol=0,atol=1e-12):
            raise ValueError('Original Phase 3.7 bootstrap values changed: '+name)
    return d


def extend_bootstrap(f,X, old_draws, *, n_reps, seed, checkpoint, resume):
    checkpoint=Path(checkpoint)
    if n_reps<=len(old_draws):
        raise ValueError('Requested number of resamples must exceed original B')
    if resume:
        if not checkpoint.is_file():raise FileNotFoundError('Resume checkpoint missing')
        cur=validate_checkpoint(checkpoint,old_draws,n_reps)
    else:
        if checkpoint.exists():raise FileExistsError('Phase 3.8 checkpoint already exists')
        cur=old_draws.copy()
        cur.to_csv(checkpoint,index=False)
    entries={int(row['replicate']):row for row in cur.to_dict('records')}
    for r in range(len(cur)+1,n_reps+1):
        try: z=old.bootstrap_rep(f,X,r,seed)
        except Exception as ex:z={'replicate':r,'status':'FIT_ERROR','failure_reason':str(ex)[:300]}
        entries[r]=z
        pd.DataFrame([entries[k] for k in sorted(entries)]).to_csv(checkpoint,index=False)
        if r%10==0 or r==n_reps:
            print(f'Bootstrap {r}/{n_reps}; successful = {sum(x["status"]=="OK" for x in entries.values())}',flush=True)
    result=pd.DataFrame([entries[k] for k in sorted(entries)])
    if (result.status=='OK').sum()<math.ceil(.95*n_reps):
        raise ValueError('Quality gate failed: fewer than 95% resamples successful')
    return result


def summarize_results(results, periods, prior, new_B, old_B):
    lines=['DMC CHAPTER 3.8 — QUANTILE BOOTSTRAP PRECISION & PERIOD SENSITIVITY v0.1',
           'STATUS: PASS_POST_SELECTION_QUANTILE_SENSITIVITY' if all(results.bootstrap_successes>=math.ceil(.95*new_B)) else 'REVIEW',
           f'Frozen 13,180-film source; original bootstrap draws reused: {old_B}; total requested: {new_B}.',
           'ALL FINDINGS EXPLORATORY, SELECTED AFTER VIEWING EARLIER RESULTS.',
           'Identical pooled model specification, exact HiGHS LP quantile fits, paired film-row bootstrap.',
           'Holm correction for TWO previously chosen comparisons, NOT for earlier discovery search.',
           '', 'EXTENDED BOOTSTRAP:',results.round(6).to_string(index=False),
           '', 'PERIOD RESTRICTIONS (no new p-values):',periods.round(6).to_string(index=False),
           '', 'PRIOR CHAPTER 3.7 (99 bootstrap draws):',prior.round(6).to_string(index=False),
           '', 'CAUTIONS:',
           '* A larger B improves Monte Carlo resolution but is not independent replication.',
           '* Period-restricted coefficients are not paired causal effects or equivalence tests.',
           '* Era shifts, retrospective score updating, selective records and 0–100 score bounds persist.',
           '* Derived target Absolute Gap is algebraically related to other scores.',
           '* Phase 5L writer-stage historical specification discrepancy remains open.']
    return '\n'.join(lines)+'\n'


def run(args):
    check_frozen()
    paths=old.file_inputs(args.input,args.phase34_dir)
    f,X,coeff,fit_audit,hashes,audit=old.verify_source(paths)
    prior,prior_tests,prior_spec,prior_hashes,observed=validate_prior(args.phase37_dir,hashes,f,X)
    total=int(args.bootstrap_reps)
    if total<=len(prior):raise ValueError('Bootstrap goal must exceed original count')
    if total>1000:raise ValueError('Maximum 1000 resamples')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Output directory not empty; use --resume or choose new output directory')
    out.mkdir(parents=True,exist_ok=True)
    spec_path=out/'chapter38_run_spec.json'
    spec={'phase':'CH38_QUANTILE_SENSITIVITY_V01','source_hashes':hashes,
          'original_phase37_hashes':prior_hashes,'bootstrap_reps':total,'seed':int(prior_spec['seed']),
          'original_phase37_bootstrap_reps':len(prior),'hypotheses':list(old.HYPOTHESES),
          'frozen_ch37_script_sha256':EXPECTED_OLD_SHA,'status':'RUNNING'}
    if args.resume:
        if not spec_path.exists():raise FileNotFoundError('Run spec missing for resume')
        last=json.loads(spec_path.read_text(encoding='utf-8'))
        for key in ('phase','source_hashes','original_phase37_hashes','bootstrap_reps','seed','original_phase37_bootstrap_reps','hypotheses','frozen_ch37_script_sha256'):
            if last.get(key)!=spec[key]:raise ValueError('Resume blocked: modified '+key)
    else:
        spec_path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    boot=extend_bootstrap(f,X,prior,n_reps=total,seed=spec['seed'],
                          checkpoint=out/'chapter38_bootstrap_replicates.csv',resume=args.resume)
    res=old.family_inference(observed,boot,minimum=max(99,math.ceil(total*.95)))
    res['status']='EXPLORATORY_POST_SELECTION'
    res['original_B']=len(prior)
    res['total_B']=total
    res.to_csv(out/'chapter38_extended_bootstrap_tests.csv',index=False)
    periods=era_sensitivity(f,X,observed)
    periods.to_csv(out/'chapter38_period_restriction_sensitivity.csv',index=False)
    prior_tests.to_csv(out/'chapter38_prior_phase37_tests_read_only_copy.csv',index=False)
    nsuccess=int((boot.status=='OK').sum())
    spec['status']='PASS_POST_SELECTION_QUANTILE_SENSITIVITY'
    spec['bootstrap_successes']=nsuccess
    spec['period_comparisons_evaluable']=int((periods.status=='FIT').sum())
    spec['interpretation']='EXPLORATORY_ONLY_NOT_CONFIRMATORY_OR_CAUSAL'
    spec_path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    (out/'chapter38_summary.txt').write_text(summarize_results(res,periods,prior_tests,total,len(prior)),encoding='utf-8')
    print(spec['status'])
    print(res[['hypothesis_id','observed_delta','ci95_percentile_low','ci95_percentile_high','p_holm_two_selected']].round(5).to_string(index=False))
    print(periods[['period','hypothesis_id','n_films','q90_minus_q10','status']].round(5).to_string(index=False))
    print('Saved:',out/'chapter38_summary.txt')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--phase34-dir',type=Path,required=True)
    p.add_argument('--phase37-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bootstrap-reps',type=int,default=DEFAULT_REPS)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    run(a)

if __name__=='__main__':main()
