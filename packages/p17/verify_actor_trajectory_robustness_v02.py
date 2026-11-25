#!/usr/bin/env python3
"""Independent saved-output arithmetic verifier (does not refit data/models)."""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

def redo(observed,reps,alpha):
    d=np.abs(reps-observed);n=len(reps)
    radius=np.sort(d)[min(n-1,max(0,math.ceil((1-alpha)*(n+1))-1))]
    ci=[float(observed-radius),float(observed+radius)]
    p=(1+int(np.sum(d>=abs(observed))))/(n+1)
    return ci,p

def verify(d:Path)->dict:
    summary=json.loads((d/'analysis_summary.json').read_text(encoding='utf-8'))
    reps=pd.read_csv(d/'paired_bootstrap_replicates.csv')
    periods=pd.read_csv(d/'period_sensitivity.csv')
    fe=pd.read_csv(d/'fixed_effects_summary.csv')
    annual=pd.read_csv(d/'annual_period_trends.csv')
    checks=0
    for unit in ('shared_film','release_year'):
      for target in ('critic_score','audience_score'):
        z=reps[(reps.bootstrap_unit==unit)&(reps.target==target)]
        assert len(z)==summary['bootstrap_replicates_per_unit'], (unit,target,len(z))
        assert z.replicate.is_unique
        for adj in ('raw','annual_mean_centered','annual_median_centered'):
          item=summary['bootstrap']['intervals'][unit][target][adj]
          observed=item['observed']
          for which,alpha in [('ci95',.05),('ci97_5_two_targets',.025)]:
            a=item[which];ci,p=redo(observed,z[adj].to_numpy(float),alpha)
            assert np.allclose(ci,a['ci'],atol=1e-10), (unit,target,adj,which,'CI')
            assert abs(p-a['two_sided_centered_p'])<1e-12
            assert (ci[0]>0 or ci[1]<0)==a['exclude_zero']
            assert (p<alpha)==a['p_less_alpha']
            assert a['decision_consistent']
            checks+=1
        diff=(z.annual_mean_centered-z.raw).to_numpy()
        assert np.allclose(diff,z.delta_centered_minus_raw)
    assert len(periods)==8
    assert len(fe)==2
    assert len(annual)==16
    assert set(fe.target)=={'critic_score','audience_score'}
    assert set(periods.restriction)=={
       'all_1970_to_2023_04','exclude_partial_2023','exclude_pandemic_2020_2021','exclude_2020_to_2023'}
    assert int(summary['master_films'])>0 and int(summary['primary']['n_actors'])>=2
    status={'status':'PASS_INDEPENDENT_SAVED_OUTPUT_ARITHMETIC_V02',
      'verified_ci_p_comparisons':checks,'bootstrap_records':len(reps),
      'period_records':len(periods),'annual_rows':len(annual),'FE_models':len(fe),
      'limitations':'Does not reconstruct actor-film linkages, rerun fixed effects, or validate source semantics; those require raw source records.'}
    (d/'independent_verification_summary.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    return status

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    print(json.dumps(verify(Path(args.output_dir)),indent=2))
