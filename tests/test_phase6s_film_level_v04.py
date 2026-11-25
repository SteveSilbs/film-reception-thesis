"""Unit tests for v0.4. Integration against full Parquets runs on user's machine."""
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts'/'build_phase6s_film_level_v04.py'
spec=importlib.util.spec_from_file_location('phase6s_film_v04',SCRIPT)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)

CONFIG=json.loads((ROOT/'config'/'phase6s_v04_analysis_spec.json').read_text())


def fixture_frame(n=260):
    rng=np.random.default_rng(43)
    y=np.concatenate([rng.integers(1975,2015,size=n),rng.integers(2015,2024,size=n)])
    years=pd.Series(y)
    critics=rng.uniform(10,95,size=2*n)
    audience=np.clip(critics+rng.normal(2,14,size=2*n),0,100)
    counts=rng.integers(20,150,size=2*n)
    means_tb=rng.normal(.1,.2,size=2*n)
    means_vd=rng.normal(.15,.2,size=2*n)
    sd_tb=rng.uniform(.04,.5,size=2*n)
    sd_vd=rng.uniform(.04,.6,size=2*n)
    d=pd.DataFrame({
        'film_id':[str(i) for i in range(2*n)],
        'release_year_us':y,'critic_score':critics,'audience_score':audience,
        'review_count':counts,'top_critic_review_count':np.full(2*n,6),
        'other_critic_review_count':np.full(2*n,6),
        'mean_textblob_polarity':means_tb,'mean_vader_compound':means_vd,
        'sd_textblob_polarity':sd_tb,'sd_vader_compound':sd_vd,
        'long_review_count':counts-4,'long_mean_textblob_polarity':means_tb+.02,
        'long_mean_vader_compound':means_vd+.02,
        'long_sd_textblob_polarity':sd_tb,'long_sd_vader_compound':sd_vd,
        'top_mean_textblob_polarity':means_tb+.05,'other_mean_textblob_polarity':means_tb-.02,
        'top_mean_vader_compound':means_vd+.06,'other_mean_vader_compound':means_vd-.03,
        'top_mean_textblob_subjectivity':np.full(2*n,.6),
        'other_mean_textblob_subjectivity':np.full(2*n,.4),
    })
    for c in CONFIG['frozen_estimands']['genre_indicators']:
        d[c]=rng.integers(0,2,size=2*n).astype(float)
    d['era']=d.release_year_us.map(mod.release_era)
    d['period']=d.release_year_us.map(mod.period_for_year)
    d['absolute_gap']=(d.audience_score-d.critic_score).abs()
    return d


def test_year_boundaries():
    assert mod.period_for_year(2014)=='discovery_1970_2014'
    assert mod.period_for_year(2015)=='replication_2015_2023'
    assert mod.release_era(1989)=='1970_1989'
    assert mod.release_era(1990)=='1990_2004'
    assert mod.release_era(2005)=='2005_2014'
    assert mod.release_era(2023)=='2015_2023'
    with pytest.raises(ValueError):mod.period_for_year(1969)
    with pytest.raises(ValueError):mod.release_era(2024)


def test_bh_adjust_controls_monotone_and_boundaries():
    p=[.03,.001,.02,.8]
    q=mod.bh_adjust(p)
    assert all(0<=x<=1 for x in q)
    assert q[1]<=q[2]<=q[0]<=q[3]
    assert mod.bh_adjust([])==[]
    with pytest.raises(ValueError):mod.bh_adjust([-0.01,.1])


def test_ols_bootstrap_recovers_known_linear_relation():
    rng=np.random.default_rng(9)
    x=rng.normal(size=300)
    X=np.column_stack([np.ones(300),x])
    y=3+2*x+rng.normal(0,.1,300)
    result=mod.bootstrap_linear(X,y,1,reps=70,seed=420)
    assert result['ci_low']<2<result['ci_high']
    assert abs(result['estimate']-2)<.04
    assert result['p_boot']<.05


def test_bootstrap_reproducible_on_same_seed():
    rng=np.random.default_rng(3);X=np.column_stack([np.ones(250),rng.normal(size=250)])
    y=1+X[:,1]
    a=mod.bootstrap_linear(X,y,1,reps=20,seed=42)
    b=mod.bootstrap_linear(X,y,1,reps=20,seed=42)
    assert a==b


def test_paired_critic_effect_and_seed_reproducibility():
    d=np.full(140,.2)
    a=mod.bootstrap_paired(d,50,42); b=mod.bootstrap_paired(d,50,42)
    assert a==b and a['estimate']==pytest.approx(.2)
    assert a['ci_low']==pytest.approx(.2)


def test_model_matrix_no_focal_omission():
    d=fixture_frame(150).query("period=='discovery_1970_2014'")
    X,names,dropped=mod.design_matrix(d,CONFIG,include=['mean_textblob_polarity'])
    assert X.shape[0]==len(d)
    assert names[-1]=='mean_textblob_polarity'
    assert 'intercept' in names and 'critic_score_centered' in names
    assert 'era_2015_2023' in dropped


def test_zerovariance_focal_raises():
    d=fixture_frame(110)
    d['sd_textblob_polarity']=0.5
    with pytest.raises(ValueError,match='Focal feature'):
        mod.design_matrix(d,CONFIG,include=['sd_textblob_polarity'])


def test_duplicate_era_collinearity_dropped_deterministically():
    d=fixture_frame(150).query("period=='replication_2015_2023'")
    X,names,dropped=mod.design_matrix(d,CONFIG,include=['mean_vader_compound'])
    assert 'era_2015_2023' in dropped
    assert len(names)==X.shape[1]


def test_s3_s4_primary_split_models_have_both_methods():
    d=fixture_frame(130)
    out,sens,summ=mod.evaluate(d,CONFIG,reps=12)
    assert len(out)==14 and len(sens)==24 and len(summ)==2
    assert sum(x['question']=='S3' for x in out)==4
    assert sum(x['question']=='S4' for x in out)==4
    assert sum(x['question']=='S5' for x in out)==6
    assert all(x['n_films']>=100 for x in out)
    assert all(0<=x['bh_q']<=1 for x in out)


def test_s5_paired_mean_unweighted_by_review_count():
    d=fixture_frame(150)
    out,_,_=mod.evaluate(d,CONFIG,reps=12)
    s5=[x for x in out if x['question']=='S5' and x['model']=='textblob']
    assert len(s5)==2
    assert all(x['estimate']==pytest.approx(.07) for x in s5)


def test_min_count_sensitivity_is_reported_not_fitted_on_missing():
    d=fixture_frame(160)
    d.loc[d.index[:20],'review_count']=4
    out,_,_=mod.evaluate(d,CONFIG,reps=12)
    # At least some reviews are below threshold; primary sample must decline.
    ndiscovery=sum((d.period=='discovery_1970_2014')&(d.review_count>=5))
    assert next(x for x in out if x['question']=='S3' and x['model']=='vader' and x['period']=='discovery_1970_2014')['n_films']==ndiscovery


def test_svg_generated_without_sensitive_text(tmp_path):
    rows=[dict(question='S3',model='vader',period='discovery_1970_2014',
           effect_per_one_sd=2.,effect_per_one_sd_ci_low=1.,effect_per_one_sd_ci_high=3.)]
    target=tmp_path/'figure.svg';mod.make_svg(target,rows)
    text=target.read_text()
    assert '<svg' in text and 'Film-level' not in text
    assert 'Post-outcome associations' in text


def test_existing_outputs_are_immutable(tmp_path):
    dest=tmp_path/'reports/phase6s/v04_film_level';dest.mkdir(parents=True)
    (dest/'report.json').write_text('do not overwrite')
    with pytest.raises(FileExistsError): mod.ensure_no_outputs(tmp_path,CONFIG)


def test_frozen_schema_field_counts():
    assert CONFIG['expected']['films']==13180
    assert CONFIG['expected']['eligible_review_rows']==949675
    assert CONFIG['inference']['bootstrap_repetitions']==499
    assert CONFIG['frozen_upstream']['v02_review_parquet_sha256']== '87db6650f05f34d8e6195c4048d82f7cccc78f85e547d6721c1eeef581ae344e'


def test_safe_float_handles_nonfinite():
    assert mod.safe_float(np.float64('nan')) is None
    assert mod.safe_float(np.float64('inf')) is None
    assert mod.safe_float(.2)==.2


def test_review_level_auxiliaries_no_raw_text_and_correct_paired_means(monkeypatch,tmp_path):
    reviews=pd.DataFrame({
        'film_id':['01','01','01','02','02'],
        'is_top_critic':[True,True,False,True,False],
        'words_in_excerpt':[15,9,32,11,6],
        'textblob_polarity':[.2,.4,-.1,.5,-.5],
        'textblob_subjectivity':[.7,.5,.6,.8,.2],
        'vader_compound':[.1,.2,-.2,.4,-.4]
    })
    original=pd.read_parquet
    def mock_read_parquet(path,columns=None,**kwargs):
        assert 'reviewText' not in columns and 'reviewId' not in columns
        return reviews[columns]
    monkeypatch.setattr(pd,'read_parquet',mock_read_parquet)
    spec0=json.loads(json.dumps(CONFIG))
    spec0['expected']['eligible_review_rows']=5
    spec0['expected']['top_critic_review_rows']=3
    base=pd.Series([3,2],index=pd.Index(['01','02'],name='film_id'))
    df=mod.auxiliary_review_aggregates(tmp_path,spec0,base).set_index('film_id')
    assert df.loc['01','top_mean_textblob_polarity']==pytest.approx(.3)
    assert df.loc['01','other_mean_textblob_polarity']==pytest.approx(-.1)
    assert df.loc['01','long_review_count']==2
    assert df.loc['01','long_mean_vader_compound']==pytest.approx(-.05)
    assert df.loc['02','long_review_count']==1
    assert math.isnan(df.loc['02','long_sd_textblob_polarity'])


def test_score_support_and_canonical_join_not_silent(monkeypatch,tmp_path):
    master=fixture_frame(120).copy()
    req=['film_id','critic_score','audience_score','release_year_us']+CONFIG['frozen_estimands']['genre_indicators']
    md=master[req].rename(columns={'release_year_us':'us_theatrical_release_year'})
    old=master[['film_id','review_count','top_critic_review_count','other_critic_review_count',
                'mean_textblob_polarity','sd_textblob_polarity','mean_vader_compound','sd_vader_compound']]
    spec0=json.loads(json.dumps(CONFIG))
    spec0['expected']={'films':len(md),'eligible_review_rows':int(old.review_count.sum()),
                        'top_critic_review_rows':int(old.top_critic_review_count.sum()),
                        'films_with_reviews':len(md),'principal_ge5_films':len(md),'top_ge3_films':len(md)}
    def read(path, columns=None, **kwargs):
        if 'master' in str(path): return md[columns].copy()
        return old.copy()
    monkeypatch.setattr(pd,'read_parquet',read)
    result=mod.validate_master_and_films(tmp_path,spec0)
    assert len(result)==len(md)
    assert result.film_id.is_unique
    assert (result.absolute_gap==(result.critic_score-result.audience_score).abs()).all()
    oldbad=old.iloc[:-1]
    def readbad(path,columns=None,**kwargs):
        if 'master' in str(path):return md[columns].copy()
        return oldbad.copy()
    monkeypatch.setattr(pd,'read_parquet',readbad)
    with pytest.raises(ValueError,match='row counts'):
        mod.validate_master_and_films(tmp_path,spec0)
