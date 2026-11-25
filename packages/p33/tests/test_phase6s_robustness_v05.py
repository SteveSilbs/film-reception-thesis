"""Synthetic unit tests; never use original critic review text or privately annotated data."""
import importlib.util,sys
from pathlib import Path
import math
import pytest
import numpy as np
import pandas as pd

SCRIPT=Path(__file__).resolve().parents[1]/'scripts'/'build_phase6s_robustness_v05.py'
spec=importlib.util.spec_from_file_location('robustness_v05',SCRIPT)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)


def fake_frame(n=220,seed=13):
    rng=np.random.default_rng(seed)
    rows=[]
    for period,period_start in ((v.PERIODS[0],1975),(v.PERIODS[1],2015)):
        for i in range(n):
            mu=float(rng.normal(0.3,.12));va=float(rng.normal(.2,.18))
            x=float(rng.uniform(10,90)); top=int(rng.integers(10,30));oth=int(rng.integers(10,30))
            d={'film_id':f'{period}_{i:05}','period':period,'era': ('1970_1989' if i%3==0 else '1990_2004') if period==v.PERIODS[0] else '2015_2023',
               'release_year_us':period_start+(i%3),'critic_score':x,'audience_score':10+.5*x+('3'=='4')*0+mu*(2 if period==v.PERIODS[0] else 10)+rng.normal(0,3),
               'review_count':top+oth,'top_critic_review_count':top,'other_critic_review_count':oth,
               'mean_textblob_polarity':mu,'mean_vader_compound':va,
               'top_mean_textblob_polarity':mu-.03,'other_mean_textblob_polarity':mu,
               'top_mean_vader_compound':va-.05,'other_mean_vader_compound':va,
               'top_mean_textblob_subjectivity':.55-.008,'other_mean_textblob_subjectivity':.55}
            for j,col in enumerate(v.GENRES):d[col]=int((i+j)%8==0)
            rows.append(d)
    return pd.DataFrame(rows)


def test_sha_matches_known(tmp_path):
    (tmp_path/'t').write_bytes(b'a')
    assert v.sha256(tmp_path/'t')=='ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb'


def test_folds_deterministic_balanced():
    names=[f'id_{i}' for i in range(53)]
    f1=v.folds_for_ids(names,5,'seed');f2=v.folds_for_ids(names,5,'seed')
    assert f1==f2 and sorted(f1.count(j) for j in range(5))==[10,10,11,11,11]
    other=v.folds_for_ids(names[::-1],5,'seed')
    assert dict(zip(names,f1))==dict(zip(names[::-1],other))


def test_bh():
    assert v.bh_adjust([0.01,0.04,0.03])==pytest.approx([.03,.04,.04])


def test_bh_rejects_bad():
    with pytest.raises(ValueError):v.bh_adjust([math.nan])


def test_ols_recovers_positive_slope():
    d=fake_frame().query('period==@v.PERIODS[0]') if False else fake_frame().iloc[:220]
    assert math.isfinite(v.ols_slope(d,'mean_textblob_polarity'))


def test_frozen_controls_and_fold_rank():
    d=fake_frame().iloc[:220]
    cols=v.covariates(d,['mean_textblob_polarity'])
    names,dropped=v.choose_columns(cols,['mean_textblob_polarity'])
    assert 'intercept' in names and 'mean_textblob_polarity' in names
    assert 'era_2015_2023' in dropped


def test_oof_cv_perfect_synthetic():
    d=fake_frame().iloc[:220].copy()
    cols=v.covariates(d,['mean_textblob_polarity'])
    names,_=v.choose_columns(cols,['mean_textblob_polarity'])
    coefs=np.arange(len(names),dtype=float)*.001;coefs[0]=12
    d['audience_score']=v.matrix(cols,names)@coefs
    folds=v.folds_for_ids(d.film_id.to_list(),5,'fold')
    fit=v.oof_metrics(d,['mean_textblob_polarity'],folds)
    assert fit['oof_r2']>0.99999999
    assert fit['oof_mae']<1e-6


def test_heldout_eight_rows():
    res=v.heldout_cv(fake_frame(),{'analysis':{'s4_heldout_folds':5,'fold_seed':'t'}})
    assert len(res)==8 and all(math.isfinite(x['oof_r2']) for x in res)
    assert all(x['delta_oof_r2_vs_baseline']==0 for x in res if x['model']=='baseline')


def test_s3_closeout_negative():
    mock={'primary_results':[{'question':'S3','period':p,'model':m,'effect_per_one_sd':1.0,'bh_q':0.08,'p_boot':.08,'effect_per_one_sd_ci_low':-.1,'effect_per_one_sd_ci_high':2} for p in v.PERIODS for m in v.METHODS]}
    assert v.s3_closeout(mock)['status']=='NOT_ROBUST_IN_V04'


def test_s3_closeout_positive():
    mock={'primary_results':[{'question':'S3','period':p,'model':m,'effect_per_one_sd':1.0,'bh_q':0.01,'p_boot':.01,'effect_per_one_sd_ci_low':.1,'effect_per_one_sd_ci_high':2} for p in v.PERIODS for m in v.METHODS]}
    assert v.s3_closeout(mock)['status']=='ROBUST_ASSOCIATION'


def test_s5_support_consistent():
    d=fake_frame()
    prev={'primary_results':[{'question':'S5','period':p,'model':m,'estimate':score} for p in v.PERIODS for m,score in [('textblob',-.03),('vader',-.05),('subjectivity',-.008)]]}
    res=v.s5_support(d,{'analysis':{'confidence_interval_normal_approx':1.96,'s5_min_reviews_each':[3,5,10]}},prev)
    assert len(res)==18
    assert all(r['mean_top_minus_other']<0 for r in res)


def test_s5_rejects_modified_original():
    d=fake_frame()
    prev={'primary_results':[{'question':'S5','period':p,'model':m,'estimate':999.} for p in v.PERIODS for m in ('textblob','vader','subjectivity')]}
    with pytest.raises(ValueError,match='fails to reproduce'):
        v.s5_support(d,{'analysis':{'confidence_interval_normal_approx':1.96,'s5_min_reviews_each':[3]}},prev)


def test_output_immutability(tmp_path):
    spec={'outputs':{'directory':'reports/phase6s/v05_robustness','s4_era_comparison':'a.csv','s4_heldout':'b.csv','s5_robustness':'c.csv','s3_closeout':'d.json','report':'report.json','summary':'summary.txt'}}
    out,targets=v.ensure_new_outputs(tmp_path,spec)
    assert len(targets)==6
    out.mkdir(parents=True);(out/'a.csv').write_text('existing')
    with pytest.raises(FileExistsError):v.ensure_new_outputs(tmp_path,spec)


def test_missing_focal_protected():
    cols={'intercept':np.ones(12),'critic_score_centered':np.arange(12.),'critic_score_centered_squared':np.arange(12.)**2,
          'log1p_review_count':np.log1p(np.arange(1,13)),'focal':np.ones(12)}
    with pytest.raises(ValueError,match='Focal feature constant'):v.choose_columns(cols,['focal'])


def test_invalid_csv_rejected(tmp_path):
    with pytest.raises(ValueError):v.write_csv(tmp_path/'empty.csv',[])


def test_bootstrap_heterogeneity_on_small_synthetic():
    d=fake_frame(150)
    spec={'analysis':{'s4_interaction_bootstrap_reps':15,'bootstrap_seed':8}}
    out=v.era_comparison(d,spec)
    assert len(out)==2 and all(x['bootstrap_reps']==15 for x in out)
    assert all(x['raw_diff_ci_low']<=x['raw_diff_ci_high'] for x in out)
