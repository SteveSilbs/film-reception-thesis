"""Chapter 3.4 tests. Synthetic examples only; no assertion about thesis corpus results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
import run_chapter3_4_nonlinear_v01 as mod

def synthetic(n=420,seed=31):
    r=np.random.default_rng(seed)
    year=r.integers(1970,2024,size=n)
    year[0]=1970;year[1]=2023
    doc=(r.random(n)<0.24).astype(int)
    horror=(r.random(n)<0.24).astype(int)
    critic=np.clip(55+0.6*(year-1990)+15*doc-8*horror+r.normal(0,12,n),0,100)
    audience=np.clip(66+0.2*(year-1990)+6*doc-12*horror+r.normal(0,12,n),0,100)
    return pd.DataFrame(dict(film_id=[f'film_{i}' for i in range(n)],release_year=year,
       critic_score=critic,audience_score=audience,score_gap=audience-critic,
       genre_documentary=doc,genre_horror=horror,genre_literal_set_match_rt_imdb=r.integers(0,2,size=n),
       mpa_rating_group=r.choice(['PG','PG-13','R'],size=n),
       tmdb_release_pattern=r.choice(['limited-only','wide','limited+theatrical'],size=n)))

def test_validation_canonical_parity():
    f=mod.validate(synthetic(),420)
    assert np.allclose(f['absolute_gap'],(f.audience_score-f.critic_score).abs())
    assert len(f)==420

def test_reject_tampered_gap_or_duplicate():
    f=synthetic()
    f.loc[0,'score_gap']+=1
    with pytest.raises(ValueError,match='inconsistent'):mod.validate(f,420)
    f=synthetic();f.loc[0,'film_id']=f.loc[1,'film_id']
    with pytest.raises(ValueError,match='unique'):mod.validate(f,420)

def test_feature_exclusions_and_explicit_references():
    f=mod.validate(synthetic(),420)
    gg=mod.get_genres(f,min_n=30)
    assert gg==['genre_documentary','genre_horror'] or set(gg)=={'genre_documentary','genre_horror'}
    x,refs,groups=mod.design(f,gg)
    assert x.shape[0]==len(f)
    assert 'release_year_per_decade' in x
    assert not (set(x.columns)&set(mod.TARGETS))
    assert not any('literal' in c for c in x.columns)
    assert refs['mpa_rating_group']['reference'] in refs['mpa_rating_group']['levels']
    assert 'release_year' in groups

def test_spline_shapes_and_stability():
    f=mod.validate(synthetic(),420)
    gg=mod.get_genres(f,30)
    x,_,_=mod.design(f,gg)
    curves,summary,stability=mod.spline_models(f,x,fold_count=3)
    assert len(curves)==4*10
    assert len(summary)==4
    assert len(stability)==4*3
    assert all(np.isfinite(summary['spline_r2']))
    assert curves['year'].between(1975,2020).all()
    assert (curves['hc3_95_low']<=curves['hc3_95_high']).all()

def test_conditional_quantile_rows():
    f=mod.validate(synthetic(n=230),230)
    x,_,_=mod.design(f,mod.get_genres(f,30))
    coeff,audit=mod.quantile_models(f,x,max_iter=150)
    assert len(audit)==12
    assert len(coeff)==12*x.shape[1]
    assert set(audit['status'])<= {'CONVERGED','CONVERGENCE_WARNING'}
    assert set(coeff['feature'])==set(x.columns)

def test_permutation_importance_well_defined():
    f=mod.validate(synthetic(),420)
    x,_,g=mod.design(f,mod.get_genres(f,30))
    x=x.drop(columns='const')
    rf=RandomForestRegressor(n_estimators=12,random_state=5,min_samples_leaf=5,n_jobs=1)
    rf.fit(x,f['critic_score'])
    results=mod.permutation_groups(rf,x,f['critic_score'],{'release_year':g['release_year'],'genre_documentary':g['genre_documentary']},subsample=120,reps=2)
    assert len(results)==2
    assert all(np.isfinite(item['importance_delta_mse']) for item in results)

def test_end_to_end_synthetic_io(tmp_path):
    f=synthetic(n=360)
    result=mod.run(f,tmp_path,folds=3,skip_trees=True,skip_quantiles=True,genre_min_n=30)
    assert result['status']=='PASS_CH34_DESCRIPTIVE_NONLINEAR'
    assert len(pd.read_csv(tmp_path/'chapter34_unconditional_quantiles.csv'))==28
    assert len(pd.read_csv(tmp_path/'chapter34_spline_fold_stability.csv'))==12
    assert (tmp_path/'chapter34_summary.txt').exists()
    assert len(list(tmp_path.glob('figure_spline_*.png')))==4
    audit=json.loads((tmp_path/'chapter34_run_audit.json').read_text())
    assert audit['outcome_leakage_features_used']==0

def test_reject_bad_release_year():
    f=synthetic();f.loc[20,'release_year']=1920
    with pytest.raises(ValueError,match='release years'):mod.validate(f,len(f))
