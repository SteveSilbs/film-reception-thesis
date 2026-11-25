from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import build_chapter3_2_inference_v01 as m
import audit_career_bridge_v01 as career


def demo(n=270,seed=28):
    rng=np.random.default_rng(seed)
    years=rng.integers(1980,2024,size=n)
    mpa=rng.choice(['PG','PG-13','R'],n)
    patterns=rng.choice(['limited','wide','other'],n)
    genre=rng.integers(0,2,size=n)
    genre2=rng.integers(0,2,size=n)
    critic=np.clip(45+8*genre+4*(mpa=='R')+rng.normal(0,16,n),0,100)
    audience=np.clip(52+5*genre2+3*(mpa=='PG')+rng.normal(0,16,n),0,100)
    return pd.DataFrame(dict(film_id=[f'film{i}' for i in range(n)],release_year=years,
        mpa_rating_group=mpa,tmdb_release_pattern=patterns,
        genre_drama=genre,genre_comedy=genre2,critic_score=critic,audience_score=audience,
        score_gap=audience-critic))


def test_profile_contract_exact_gap_and_unique_ids():
    f=demo(120)
    v=m.validate(f,120)
    assert np.allclose(v.absolute_gap,abs(f.score_gap))
    f.loc[0,'score_gap']+=1
    with pytest.raises(ValueError,match='inconsistent'):
        m.validate(f,120)
    f=demo(120);f.loc[1,'film_id']=f.loc[0,'film_id']
    with pytest.raises(ValueError,match='unique'):
        m.validate(f,120)


def test_bh_global_family_adjustment():
    p=[.01,.02,.30,np.nan]
    q=m.bh_qvalues(p)
    assert np.isclose(q[0],.03)
    assert np.isclose(q[1],.03)
    assert np.isclose(q[2],.30)
    assert np.isnan(q[3])


def test_welch_difference_ci_and_order():
    a=np.array([11.,12.,13.,14.,15.])
    b=np.array([1.,2.,3.,4.,5.])
    d,lo,hi,p,df=m.welch_difference(a,b)
    assert d==10
    assert lo>0 and hi>lo and p<.001


def test_full_model_never_uses_outcome_fields():
    f=m.add_group_vars(m.validate(demo(),270))
    X,dropped=m.build_design(f,m.get_genres(f))
    assert 'const' in X
    assert not set(m.TARGETS).intersection(X.columns)
    assert 'score_gap' not in X
    for t in m.TARGETS:
        assert np.isfinite(f[t].to_numpy()).all()
    terms,summary,excluded=m.adjusted_models(f,m.get_genres(f))
    assert len(summary)==4
    assert summary.n.eq(270).all()
    assert summary.r2.between(0,1).all()


def test_group_tests_exploratory_q_values_and_genre_overlap():
    f=m.add_group_vars(m.validate(demo(),270))
    omn,pairs,genres=m.infer_groups(f,m.get_genres(f),min_n=15)
    assert set(omn.test)=={'welch_anova','kruskal_wallis'}
    assert (omn.q_bh_family>=0).all() and (omn.q_bh_family<=1).all()
    assert (genres.n_yes+genres.n_no==270).all()
    assert len(pairs)>0


def test_kfold_selection_repeatable_and_full_size():
    f=m.add_group_vars(m.validate(demo(),270))
    a=m.kfold_group_stability(f,m.get_genres(f),min_n=15,k=5)
    b=m.kfold_group_stability(f,m.get_genres(f),min_n=15,k=5)
    pd.testing.assert_frame_equal(a,b)
    assert a.folds_evaluated.eq(5).all()


def test_career_bridge_refuses_unverified_ids_and_detects_mismatch():
    f=demo(120)
    b=pd.DataFrame(dict(film_id=['film1','film2','film3','film4'],person_id=['nm1','nm1','nm2','nm3'],role=['actor','director','writer','actor'],birth_year=[1970,1970,1980,np.nan],first_professional_credit_year=[1993,1993,2010,np.nan]))
    table,qc=career.audit(b,f)
    assert qc['total_links']==4
    assert len(table)==3
    assert qc['birth_missing']==1
    b.loc[0,'film_id']='nonexistent'
    with pytest.raises(ValueError,match='absent'):
        career.audit(b,f)


def test_end_to_end_writes_only_numeric_outputs_and_refuses_overwrite(tmp_path):
    df=demo(270)
    source=tmp_path/'test.csv';df.to_csv(source,index=False)
    original=source.read_bytes()
    out=tmp_path/'out'
    m.run(df,source,out,expected_rows=270,min_n=15,folds=5)
    assert source.read_bytes()==original
    assert (out/'chapter3_2_summary.txt').exists()
    assert (out/'career_data_readiness.txt').exists()
    assert (out/'genre_unadjusted_critic_score.png').exists()
    assert (out/'adjusted_ols_hc3.csv').exists()
    assert json.loads((out/'run_spec.json').read_text())['career_models_fitted'] is False
    with pytest.raises(FileExistsError):
        m.run(df,source,out,expected_rows=270,min_n=15,folds=5)
