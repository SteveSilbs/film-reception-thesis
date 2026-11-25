from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import patsy
import pytest
import statsmodels.api as sm

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('ch35',HERE/'run_chapter3_5_robustness_v01.py')
ch=importlib.util.module_from_spec(spec); spec.loader.exec_module(ch)

class MiniFrozen:
    @staticmethod
    def validate(df,expected_n):
        assert len(df)==expected_n
        f=df.copy().reset_index(drop=True)
        f['signed_gap_audience_minus_critic']=f.audience_score-f.critic_score
        f['absolute_gap']=abs(f['signed_gap_audience_minus_critic'])
        return f
    @staticmethod
    def design(f,genre_cols,reference=None):
        b=pd.DataFrame({'const':np.ones(len(f)), 'release_year_per_decade':(f.release_year-2000).to_numpy()/10.,'genre_drama':f.genre_drama.to_numpy()})
        return b,{}, {'release_year':['release_year_per_decade'],'genre_drama':['genre_drama']}
    @staticmethod
    def build_spline_basis(f):
        x=patsy.dmatrix('0 + bs(release_year, df=5, degree=3, include_intercept=False)',f[['release_year']],return_type='dataframe')
        x.columns=['year_spline_'+str(i+1) for i in range(x.shape[1])]
        return x,x.design_info

@pytest.fixture
def inputs(tmp_path):
    rng=np.random.default_rng(10)
    n=600
    year=rng.integers(1970,2024,size=n).astype(float)
    drama=rng.binomial(1,.55,size=n)
    critic=np.clip(50+.3*(year-2000)+.025*(year-2000)**2+8*drama+rng.normal(0,12,n),0,100)
    audience=np.clip(55+.18*(year-2000)-.018*(year-2000)**2+4*drama+rng.normal(0,13,n),0,100)
    f=pd.DataFrame(dict(film_id=[f'f{i}' for i in range(n)],release_year=year,genre_drama=drama,critic_score=critic,audience_score=audience))
    f=MiniFrozen.validate(f,n)
    b,_,_=MiniFrozen.design(f,['genre_drama'])
    spline,_=MiniFrozen.build_spline_basis(f)
    x=pd.concat([b.drop(columns='release_year_per_decade'),spline],axis=1)
    comp=[]
    for t in ch.TARGETS:
        fl=sm.OLS(f[t],b).fit();fs=sm.OLS(f[t],x).fit()
        comp.append(dict(target=t,linear_r2=fl.rsquared,spline_r2=fs.rsquared,delta_aic_linear_minus_spline=fl.aic-fs.aic))
    d=tmp_path/'prior';d.mkdir()
    (d/'chapter34_run_audit.json').write_text(json.dumps(dict(status='PASS_CH34_DESCRIPTIVE_NONLINEAR',canonical_films=n,input_targets=list(ch.TARGETS),genre_features=['genre_drama'],reference_categories={},model_features=list(b.columns),input_sha256='TEST_SYNTHETIC')))
    pd.DataFrame(comp).to_csv(d/'chapter34_spline_model_comparisons.csv',index=False)
    rows=[]
    for t in ch.TARGETS:
        for k in range(1,6):rows.append(dict(target=t,fold=k,standardized_1980=20+k,standardized_2000=23+k,standardized_2020=26+k,delta_2020_minus_1980=6))
    pd.DataFrame(rows).to_csv(d/'chapter34_spline_fold_stability.csv',index=False)
    q=[];a=[]
    for t in ch.TARGETS:
        for v in (.1,.5,.9):
            a.append(dict(target=t,quantile=v,status='CONVERGED'))
            for feat in ('release_year_per_decade','genre_drama'):
                q.append(dict(target=t,quantile=v,feature=feat,estimate=v*10,se=.2,status='CONVERGED'))
    pd.DataFrame(a).to_csv(d/'chapter34_quantile_fit_audit.csv',index=False)
    pd.DataFrame(q).to_csv(d/'chapter34_conditional_quantile_coefficients.csv',index=False)
    p=[]
    for t in ch.TARGETS:
        for m in ('hgb','random_forest'):
            for j in range(7):p.append(dict(target=t,method=m,feature_group=f'g{j}',importance_delta_mse=float(7-j),repeats=2,inspected_films=100))
    pd.DataFrame(p).to_csv(d/'chapter34_tree_permutation_dependence.csv',index=False)
    return f,d

def test_targets():assert len(ch.TARGETS)==4

def test_validation(inputs):
    f,p=inputs
    f,b,rep=ch.validate_source(f,MiniFrozen,p,strict=False)
    assert len(f)==600 and len(b.columns)==3

def test_validation_reject_modified_design(inputs):
    f,p=inputs;raw=json.loads((p/'chapter34_run_audit.json').read_text())
    raw['model_features'].append('unverified')
    (p/'chapter34_run_audit.json').write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='design column mismatch'):ch.validate_source(f,MiniFrozen,p,strict=False)

def test_subset_comparison(inputs):
    f,p=inputs;b,_1,_2=MiniFrozen.design(f,['genre_drama'])
    ref=pd.read_csv(p/'chapter34_spline_model_comparisons.csv')
    x=ch.model_sensitivities(f,b,MiniFrozen,ref)
    assert len(x)==20 and x.delta_r2.notna().all()

def test_bad_parity_fails(inputs):
    f,p=inputs;b,_1,_2=MiniFrozen.design(f,['genre_drama'])
    ref=pd.read_csv(p/'chapter34_spline_model_comparisons.csv');ref.loc[0,'spline_r2']+=.05
    with pytest.raises(ValueError,match='Historical spline parity fail'):ch.model_sensitivities(f,b,MiniFrozen,ref)

def test_fold(inputs):
    _,p=inputs;d=ch.kfold_stability(p)
    assert len(d)==4 and d.unanimous_direction.all()

def test_quantile(inputs):
    _,p=inputs;d=ch.quantile_heterogeneity(p)
    assert len(d)==8 and (d.q90_minus_q10>0).all()

def test_tree(inputs):
    _,p=inputs;s,r=ch.permutation_consensus(p)
    assert len(s)==4 and set(s.overlap_n)=={5} and len(r)==56

def test_endtoend(inputs,tmp_path):
    f,p=inputs
    res=ch.run(f,MiniFrozen,p,tmp_path/'out',strict=False)
    assert res['status'].startswith('PASS_')
    assert (tmp_path/'out'/'chapter35_summary.txt').exists()
    assert len(pd.read_csv(tmp_path/'out'/'chapter35_subset_spline_comparisons.csv'))==20
