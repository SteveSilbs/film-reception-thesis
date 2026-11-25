"""Synthetic-only tests; never read the real user's datasets."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

F=Path(__file__).resolve().parents[1]/'scripts'/'build_chapter2_2_tfidf_uncertainty_closeout_v07.py'
spec=importlib.util.spec_from_file_location('v07_build',F)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
T=['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']
CFG={'targets':T,'bootstrap':{'replicates':200,'seed':5307,'batch_size':13,'ci_quantiles':[.025,.975]},'decision':{'model_change_threshold_fraction':.01}}

def sample():
    n=40
    a=np.arange(n,dtype=float)
    tr=pd.DataFrame({'film_id':[f'f{i:03d}' for i in range(n)],
      'description_text':['same film' if i in (0,1) else f'unique description {i}' for i in range(n)],
      'critic_score':40+a*.7,'audience_score':60+a*.4})
    tr['signed_gap_audience_minus_critic']=tr.audience_score-tr.critic_score
    tr['absolute_gap']=tr.signed_gap_audience_minus_critic.abs()
    ridge=pd.DataFrame({'film_id':tr.film_id})
    svr=pd.DataFrame({'film_id':tr.film_id})
    for t in T:
        y=tr[t].to_numpy(float)
        ridge[f'pred_{t}']=y+2
        svr[f'pred__linear_svr_c0p1__{t}']=y+1
    return tr,ridge,svr

@pytest.mark.parametrize('target',T)
def test_positive_gain(target):
    tr,r,s=sample();x=mod.paired_bootstrap(tr,r,s,CFG).set_index('target').loc[target]
    assert x.point_improvement_pct==pytest.approx(50)
    assert x.bootstrap_ci_low_pct==pytest.approx(50)
    assert x.bootstrap_ci_high_pct==pytest.approx(50)

def test_groups_keep_duplicate():
    tr,_,_=sample();g=mod.groups_for(tr)
    assert g[0]==g[1] and len(set(g))==len(tr)-1

def test_blank_text_not_grouped():
    tr,_,_=sample();tr.loc[0,'description_text']='';tr.loc[1,'description_text']=''
    g=mod.groups_for(tr)
    assert g[0]!=g[1]

def test_case_space_normalization():
    tr,_,_=sample();tr.loc[0,'description_text']='  SAME   FILM ';g=mod.groups_for(tr)
    assert g[0]==g[1]

def test_bootstrap_reproducible():
    tr,r,s=sample();a=mod.paired_bootstrap(tr,r,s,CFG);b=mod.paired_bootstrap(tr,r,s,CFG)
    pd.testing.assert_frame_equal(a,b)

def test_bootstrap_no_extra_rows():
    tr,r,s=sample();out=mod.paired_bootstrap(tr,r,s,CFG)
    assert len(out)==4 and set(out.target)==set(T)

def test_fold_sizes():
    tr,r,s=sample();out=mod.fold_comparisons(tr,r,s,CFG)
    assert len(out)==12
    assert out[out.target==T[0]].holdout_films.sum()==40

def test_fold_positive_gain():
    tr,r,s=sample();out=mod.fold_comparisons(tr,r,s,CFG)
    assert np.allclose(out.svr_improvement_pct,50)

def test_closeout_never_promotes():
    tr,r,s=sample();boot=mod.paired_bootstrap(tr,r,s,CFG);fold=mod.fold_comparisons(tr,r,s,CFG)
    dec=mod.build_closeout(boot,fold,CFG)
    assert all(x['model_promotion'] is False for x in dec['recommendations'])

def test_require_fails():
    with pytest.raises(ValueError): mod.require(False,'test')

def test_zero_improvement_and_interval():
    tr,r,s=sample()
    for t in T:s[f'pred__linear_svr_c0p1__{t}']=r[f'pred_{t}']
    out=mod.paired_bootstrap(tr,r,s,CFG)
    assert np.allclose(out.point_improvement_pct,0)
    assert np.allclose(out.bootstrap_ci_low_pct,0)

def test_negative_gain():
    tr,r,s=sample()
    for t in T:s[f'pred__linear_svr_c0p1__{t}']=tr[t]+4
    out=mod.paired_bootstrap(tr,r,s,CFG)
    assert np.allclose(out.point_improvement_pct,-100)

def test_group_cluster_count():
    tr,r,s=sample();out=mod.paired_bootstrap(tr,r,s,CFG)
    assert (out.plot_groups==39).all()

def test_model_outputs_target_set():
    tr,r,s=sample();d=mod.build_closeout(mod.paired_bootstrap(tr,r,s,CFG),mod.fold_comparisons(tr,r,s,CFG),CFG)
    assert {x['target'] for x in d['recommendations']}==set(T)

def test_end_to_end_synthetic_read_only(tmp_path,monkeypatch):
    import json
    verify_file=F.with_name('verify_chapter2_2_tfidf_uncertainty_closeout_v07.py')
    v_spec=importlib.util.spec_from_file_location('v07_verify',verify_file)
    ver=importlib.util.module_from_spec(v_spec);v_spec.loader.exec_module(ver)
    n=9002
    ids=[f'film{i:05d}' for i in range(n)]
    f=np.arange(n)
    a=60+15*np.sin(f/17)
    c=50+20*np.cos(f/29)
    corpus=pd.DataFrame({'film_id':ids,'split':['train']*n,'description_text':[f'plot {i//11}' for i in range(n)]})
    targets=pd.DataFrame({'film_id':ids,'split':['train']*n,'critic_score':c,'audience_score':a,
                          'signed_gap_audience_minus_critic':a-c,'absolute_gap':np.abs(a-c)})
    ridge=pd.DataFrame({'film_id':ids});svr=pd.DataFrame({'film_id':ids})
    for t in T:
        y=targets[t].to_numpy(float)
        ridge[f'pred_{t}']=y+2.0
        svr[f'pred__linear_svr_c0p1__{t}']=y+1.999
    paths={
        'corpus':'data/processed/chapter2_2_plot_corpus_v02.parquet',
        'targets':'data/processed/chapter2_2_four_targets_v02.parquet',
        'v04_oof':'reports/chapter2/tfidf_feature_selection_v04/selected_train_oof_predictions.csv',
        'v06_oof':'reports/chapter2/tfidf_alternative_models_v06/train_oof_predictions.csv',
        'v06_cv':'reports/chapter2/tfidf_alternative_models_v06/cv_results.csv',
        'v06_selected':'reports/chapter2/tfidf_alternative_models_v06/selected_train_only.csv',
        'v06_report':'reports/chapter2/tfidf_alternative_models_v06/report.json'}
    for k,rel in paths.items():
        dest=tmp_path/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if k in ('corpus','targets'):dest.write_bytes(b'synthetic parquet placeholder')
    ridge.to_csv(tmp_path/paths['v04_oof'],index=False)
    svr.to_csv(tmp_path/paths['v06_oof'],index=False)
    rows=[]
    for t in T:
        y=targets[t].to_numpy(float)
        for name,p in [('ridge_v04_frozen',ridge[f'pred_{t}']),('linear_svr_c0p1',svr[f'pred__linear_svr_c0p1__{t}'])]:
            rows.append({'target':t,'candidate':name,'mae':float(np.mean(np.abs(y-p)))})
    pd.DataFrame(rows).to_csv(tmp_path/paths['v06_cv'],index=False)
    pd.DataFrame([{'target':t,'model_change_warranted':False,'recommended_reference':'ridge_v04_frozen'} for t in T]).to_csv(tmp_path/paths['v06_selected'],index=False)
    rep={'status':'PASS_V06_TRAIN_ONLY_ALTERNATIVE_MODELS',
         'validation_films_not_transformed_or_scored':2297,'test_films_not_transformed_or_scored':1881,
         'output_sha256':{name:mod.sha(tmp_path/paths[key]) for key,name in [('v06_oof','train_oof_predictions.csv'),('v06_cv','cv_results.csv'),('v06_selected','selected_train_only.csv')]}}
    (tmp_path/paths['v06_report']).write_text(json.dumps(rep))
    config={'targets':T,'inputs':{k:{'path':rel,'sha256':mod.sha(tmp_path/rel)} for k,rel in paths.items()},
            'bootstrap':{'replicates':100,'seed':5307,'batch_size':20,'ci_quantiles':[.025,.975]},
            'decision':{'model_change_threshold_fraction':.01},'no_validation_or_test_access':True,
            'output_dir':'reports/chapter2/tfidf_uncertainty_closeout_v07'}
    cpath=tmp_path/mod.SPEC;cpath.parent.mkdir(parents=True,exist_ok=True);cpath.write_text(json.dumps(config))
    original=pd.read_parquet
    def fake_read(path,columns=None,filters=None,**kwargs):
        assert filters==[('split','==','train')]
        x=corpus if 'plot_corpus' in str(path) else targets
        return x[columns].copy()
    monkeypatch.setattr(pd,'read_parquet',fake_read)
    assert mod.run(tmp_path)['status']=='PASS_V07_TRAIN_OOF_UNCERTAINTY_CLOSEOUT'
    assert ver.independent_verify(tmp_path)['status']=='PASS_V07_TRAIN_OOF_CLOSEOUT_VERIFY'
    with pytest.raises(ValueError,match='refusing overwrite'):
        mod.run(tmp_path)
