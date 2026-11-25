import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from run_chapter37_quantile_bootstrap_v01 import (
    HYPOTHESES, EXPECTED_SHA, SCRIPT_SHA, bootstrap_rep, family_inference,
    file_inputs, fit_quantile, fit_two_tests, historical_contrasts,
    process, sha256, verify_source, legacy,
)


@pytest.fixture(autouse=True)
def synthetic_parquet_reader(monkeypatch):
    """Synthetic test fixture uses CSV bytes instead of optional pyarrow."""
    monkeypatch.setattr(pd,'read_parquet',lambda path:pd.read_csv(path))


def toy(n=240,seed=37):
    rng=np.random.default_rng(seed)
    years=rng.integers(1970,2024,size=n)
    documentary=rng.binomial(1,.35,n)
    critic=np.clip(np.rint(42+documentary*21+(years-2000)*.15+rng.normal(0,20,n)),0,100)
    audience=np.clip(np.rint(55+documentary*8+(years-2000)*.04+rng.normal(0,16,n)),0,100)
    f=pd.DataFrame({'film_id':np.arange(n).astype(str),'release_year':years,
                    'critic_score':critic,'audience_score':audience,
                    'genre_documentary':documentary,'mpa_rating_group':rng.choice(['R','PG','PG-13'],n),
                    'tmdb_release_pattern':rng.choice(['theatrical_only','limited_only'],n)})
    return legacy.validate(f,expected_n=n)


def fixture_sources(tmp_path,n=240):
    f=toy(n)
    X,refs,groups=legacy.design(f,['genre_documentary'])
    master=tmp_path/'master.parquet';f.to_csv(master,index=False)
    prior=tmp_path/'ch34';prior.mkdir()
    rows=[]; audit=[]
    for target in ['critic_score','absolute_gap']:
        for q in (.1,.9):
            b=fit_quantile(X.to_numpy(),f[target].to_numpy(),q)
            for name,val in zip(X.columns,b):rows.append({'target':target,'quantile':q,'feature':name,'estimate':val})
            audit.append({'target':target,'quantile':q,'status':'CONVERGED'})
    pd.DataFrame(rows).to_csv(prior/'chapter34_conditional_quantile_coefficients.csv',index=False)
    pd.DataFrame(audit).to_csv(prior/'chapter34_quantile_fit_audit.csv',index=False)
    report={'input_sha256':sha256(master),'canonical_films':len(f),'outcome_leakage_features_used':0,
            'quantile_fit_warnings':0,'genre_features':['genre_documentary'],
            'reference_categories':refs,'model_features':list(X.columns)}
    (prior/'chapter34_run_audit.json').write_text(json.dumps(report),encoding='utf-8')
    return f,X,master,prior


def test_original_script_source_is_exact():
    assert sha256(legacy.__file__)==SCRIPT_SHA
    assert len(HYPOTHESES)==2
    assert EXPECTED_SHA.startswith('d8365233')


def test_source_parity_and_audit(tmp_path):
    _,X,master,prior=fixture_sources(tmp_path)
    paths=file_inputs(master,prior)
    f,actual,coeff,fit,hashes,audit=verify_source(paths,strict_master=False)
    assert list(X)==list(actual)
    assert len(coeff)==4*X.shape[1]
    assert all(r['status']=='CONVERGED' for r in fit)


def test_hash_guardrail(tmp_path):
    _,X,master,prior=fixture_sources(tmp_path)
    paths=file_inputs(master,prior)
    with pytest.raises(ValueError,match='immutable'):
        verify_source(paths,strict_master=True)
    audit_path=prior/'chapter34_run_audit.json'
    audit=json.loads(audit_path.read_text());audit['input_sha256']='wrong'
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError,match='audit does not match'):
        verify_source(paths,strict_master=False)


def test_weighted_and_unweighted_quantile_fit():
    f=toy(260)
    X,_,_=legacy.design(f,['genre_documentary'])
    y=f['critic_score'].to_numpy()
    b1=fit_quantile(X.to_numpy(),y,.1)
    b2=fit_quantile(X.to_numpy(),y,.1,np.ones(len(f),dtype=int))
    assert np.allclose(b1,b2,atol=1e-5)


def test_frozen_coefficient_design_and_difference(tmp_path):
    _,X,master,prior=fixture_sources(tmp_path)
    paths=file_inputs(master,prior)
    f,X,coeff,_,_,_=verify_source(paths,strict_master=False)
    old=historical_contrasts(coeff)
    obs,part=fit_two_tests(f,X)
    for item in HYPOTHESES:
        key=item['id']
        assert abs(obs[key]-old[key]['delta'])<1e-4
        assert obs[key]==pytest.approx(part[key]['q90']-part[key]['q10'])


def test_paired_bootstrap_reproducible(tmp_path):
    f=toy(175)
    X,_,_=legacy.design(f,['genre_documentary'])
    a=bootstrap_rep(f,X,rep=2,seed=2026)
    b=bootstrap_rep(f,X,rep=2,seed=2026)
    assert a==b
    assert a['status']=='OK'
    assert np.isfinite(a['D01_delta']) and np.isfinite(a['G01_delta'])


def test_familywise_holm_and_small_sample_gate():
    good=pd.DataFrame([{'status':'OK','D01_delta':v,'G01_delta':1-v,'replicate':i+1} for i,v in enumerate(np.linspace(-.5,.5,15))])
    o=family_inference({'D01':3.,'G01':1.},good,minimum=10)
    assert set(o['hypothesis_id'])=={'D01','G01'}
    assert (o['p_holm_two_selected']>=o['p_centered_bootstrap']).all()
    with pytest.raises(ValueError,match='minimum'):
        family_inference({'D01':3.,'G01':1.},good,minimum=99)


def test_end_to_end_smoke_and_checkpoint(tmp_path):
    f,X,master,prior=fixture_sources(tmp_path,n=180)
    _,_,coeff,_,_,_=verify_source(file_inputs(master,prior),strict_master=False)
    out=tmp_path/'output'
    results,parity,boot=process(f,X,coeff,out,reps=7,seed=2026,allow_smoke=True)
    assert len(boot)==7
    assert set(boot.status)=={'OK'}
    assert (out/'chapter37_estimator_parity.csv').exists()
    assert (out/'chapter37_two_preselected_quantile_tests.csv').exists()
    assert all(results.status=='SYNTHETIC_SMOKE_ONLY')
    res2,_,boot2=process(f,X,coeff,out,reps=7,seed=2026,allow_smoke=True,existing=pd.read_csv(out/'chapter37_bootstrap_replicates.csv'))
    assert np.allclose(res2['observed_delta'],results['observed_delta'])
    assert len(boot2)==7


def test_minimum_replicate_requirement(tmp_path):
    f=toy(180)
    X,_,_=legacy.design(f,['genre_documentary'])
    _,_,master,prior=fixture_sources(tmp_path,n=180)
    priorcoef=pd.read_csv(prior/'chapter34_conditional_quantile_coefficients.csv')
    with pytest.raises(ValueError,match='99'):
        process(f,X,priorcoef,tmp_path/'not_inferred',reps=6,allow_smoke=False)
