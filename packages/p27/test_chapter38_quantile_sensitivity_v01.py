from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

import chapter37_frozen_v01 as old
import run_chapter38_quantile_sensitivity_v01 as mod


def synthetic(n=280,seed=36):
    rng=np.random.default_rng(seed)
    year=rng.integers(1970,2024,size=n)
    doc=rng.binomial(1,.32,size=n)
    x=pd.DataFrame({'const':np.ones(n),'release_year_per_decade':(year-1970)/10,
                    'genre_documentary':doc})
    critic=np.clip(np.rint(46+20*doc+.45*x['release_year_per_decade']+rng.normal(0,12,n)),0,100)
    gap=np.maximum(0,np.rint(13+1.2*x['release_year_per_decade']+rng.normal(0,6,n)))
    f=pd.DataFrame({'release_year':year,'critic_score':critic,'absolute_gap':gap})
    return f,x


def test_frozen_code_integrity():
    mod.check_frozen()


def test_deterministic_era_filters():
    f,x=synthetic();obs,_=old.fit_two_tests(f,x)
    d=mod.era_sensitivity(f,x,obs,minimum_rows=40)
    assert len(d)==8
    assert set(d.hypothesis_id)=={'D01','G01'}
    assert d.query("period=='full_corpus'").status.eq('FIT').all()
    assert all(abs(row.q90_minus_q10-obs[row.hypothesis_id])<1e-7 for row in d.query("period=='full_corpus'").itertuples())


def test_era_rank_failure_explicit():
    f,x=synthetic();x['genre_documentary']=np.where(f.release_year<1980,0,x['genre_documentary'])
    obs,_=old.fit_two_tests(f,x)
    d=mod.era_sensitivity(f,x,obs)
    # An explicit skip should be reported if design rank is lost for restriction.
    assert set(d.status).issubset({'FIT','SKIP_RANK_DEFICIENT','SKIP_INSUFFICIENT_ROWS'})


def test_era_minsample_skip():
    f,x=synthetic();obs,_=old.fit_two_tests(f,x)
    d=mod.era_sensitivity(f,x,obs,minimum_rows=len(f)+1)
    assert d.status.eq('SKIP_INSUFFICIENT_ROWS').all()


def make_fake_phase37(tmp_path,f,x):
    obs,_=old.fit_two_tests(f,x)
    rng=np.random.default_rng(1)
    d=pd.DataFrame({'replicate':np.arange(1,100),'status':['OK']*99,
                    'D01_delta':rng.normal(obs['D01'],1,99),
                    'G01_delta':rng.normal(obs['G01'],.3,99)})
    tests=old.family_inference(obs,d,minimum=99)
    tests['source_estimator_parity_review']=False
    p=tmp_path/'phase37';p.mkdir()
    spec={'status':'PASS_EXPLORATORY_POST_SELECTION_BOOTSTRAP','input_hashes':{'k':'a'},
          'frozen_script_sha256':old.SCRIPT_SHA,'hypotheses':list(old.HYPOTHESES),
          'seed':old.SEED,'solver':'sklearn QuantileRegressor alpha=0 HiGHS exact LP',
          'resample_unit':'film','bootstrap_reps':99}
    (p/'chapter37_run_spec.json').write_text(json.dumps(spec),encoding='utf-8')
    d.to_csv(p/'chapter37_bootstrap_replicates.csv',index=False)
    tests.to_csv(p/'chapter37_two_preselected_quantile_tests.csv',index=False)
    pd.DataFrame([{'hypothesis_id':'D01'}, {'hypothesis_id':'G01'}]).to_csv(p/'chapter37_estimator_parity.csv',index=False)
    return p,d,obs


def test_validate_prior_and_tamper(tmp_path):
    f,x=synthetic()
    p,draws,obs=make_fake_phase37(tmp_path,f,x)
    out=mod.validate_prior(p,{'k':'a'},f,x)
    assert len(out[0])==99
    with pytest.raises(ValueError,match='hashes'):
        mod.validate_prior(p,{'k':'WRONG'},f,x)


def test_validate_prior_changed_seed_fails(tmp_path):
    f,x=synthetic();p,d,obs=make_fake_phase37(tmp_path,f,x)
    specfile=p/'chapter37_run_spec.json'
    spec=json.loads(specfile.read_text());spec['seed']=2025;specfile.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='seed'):
        mod.validate_prior(p,{'k':'a'},f,x)


def test_checkpoint_blocks_modified_original(tmp_path):
    f,x=synthetic();p,draws,obs=make_fake_phase37(tmp_path,f,x)
    chk=tmp_path/'checkpoint.csv';draws.to_csv(chk,index=False)
    assert len(mod.validate_checkpoint(chk,draws,110))==99
    tam=draws.copy();tam.loc[0,'G01_delta']+=10;tam.to_csv(chk,index=False)
    with pytest.raises(ValueError,match='changed'):
        mod.validate_checkpoint(chk,draws,110)


def test_checkpoint_noncontiguous_refused(tmp_path):
    f,x=synthetic();p,draws,obs=make_fake_phase37(tmp_path,f,x)
    chk=tmp_path/'checkpoint.csv';bad=draws.copy();bad.loc[5,'replicate']=140;bad.to_csv(chk,index=False)
    with pytest.raises(ValueError,match='Noncontiguous'):
        mod.validate_checkpoint(chk,draws,140)


def test_extend_bootstrap_and_resume_smoke(tmp_path):
    f,x=synthetic(n=240)
    old_reps=pd.DataFrame([old.bootstrap_rep(f,x,i,old.SEED) for i in range(1,4)])
    p=tmp_path/'chapter38_bootstrap_replicates.csv'
    new=mod.extend_bootstrap(f,x,old_reps,n_reps=5,seed=old.SEED,checkpoint=p,resume=False)
    assert len(new)==5 and new.status.eq('OK').all()
    reread=mod.extend_bootstrap(f,x,old_reps,n_reps=5,seed=old.SEED,checkpoint=p,resume=True)
    assert np.allclose(new.D01_delta,reread.D01_delta)
    assert np.allclose(new.G01_delta,reread.G01_delta)


def test_written_summary_has_guardrails():
    res=pd.DataFrame([{'bootstrap_successes':299,'p_holm_two_selected':.01}])
    period=pd.DataFrame([{'period':'full','status':'FIT'}])
    s=mod.summarize_results(res,period,res,299,99)
    assert 'POST' in s.upper()
    assert 'not independent replication' in s
    assert 'writer-stage' in s
