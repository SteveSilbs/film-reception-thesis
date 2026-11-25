"""Chapter 2.2 v0.5 synthetic diagnostic and policy regression tests."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/build_chapter2_2_tfidf_diagnostics_v05.py'
SPEC=importlib.util.spec_from_file_location('v05_diagnostics',SCRIPT)
mod=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)
TARGETS=['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']

def fake_frames(n=18):
    x=np.arange(n,dtype=float)
    critics=50 + x*1.3
    audience=45 + 1.4*x + np.sin(x)*10
    signed=audience-critics
    absolute=np.abs(signed)
    df=pd.DataFrame({'film_id':[f'F{i:03d}' for i in range(n)],
       'split':['train']*n,'description_text':['An imaginative action story about a seaside artist']*(n-1)+[''],
       'has_text':[True]*(n-1)+[False], 'source_conflict_flag':[False]*n,
       'critic_score':critics,'audience_score':audience,'signed_gap_audience_minus_critic':signed,
       'absolute_gap':absolute,
       'pred_critic_score':critics+np.linspace(-3,6,n),
       'pred_audience_score':audience+np.linspace(5,-8,n),
       'pred_signed_gap_audience_minus_critic':signed+np.linspace(8,-14,n),
       'pred_absolute_gap':absolute+.5})
    return df


def test_num_metrics_perfect():
    r=mod.num_metrics([1,2,3],[1,2,3]);assert r['mae']==0 and r['rmse']==0 and r['r2']==1

def test_num_metrics_biased():
    r=mod.num_metrics([1,2,3],[2,3,4]);assert r['mae']==1 and r['bias_pred_minus_actual']==1

def test_num_metrics_reject_nonfinite():
    with pytest.raises(ValueError):mod.num_metrics([1,2],[1,np.nan])

def test_length_band_edges():
    assert [mod.length_band(i) for i in (0,1,9,10,24,25,49,50)]==[
        '00_empty','01_1_to_9','01_1_to_9','02_10_to_24','02_10_to_24',
        '03_25_to_49','03_25_to_49','04_50_plus']

def test_gap_band_edges():
    assert [mod.gap_band(i) for i in (0,9,10,19,20,39,40)]==[
        '00_0_to_9','00_0_to_9','01_10_to_19','01_10_to_19','02_20_to_39','02_20_to_39','03_40_plus']

def test_quantile_median():
    assert mod.quantile([1,3,5],0.5)==3

def test_shift_same():
    d=fake_frames();r=mod.describe_shift(d,d,TARGETS)
    assert len(r)==4 and np.max(np.abs(r.standardized_mean_difference))<1e-9
    assert np.max(np.abs(r.empirical_ks_distance))==0

def test_shift_detects_era_change():
    a=fake_frames();b=a.copy();b['critic_score']+=10
    r=mod.describe_shift(a,b,['critic_score']).iloc[0]
    assert r.validation_minus_train_mean==pytest.approx(10)
    assert r.empirical_ks_distance>0

def test_signed_gap_error_identity():
    d=fake_frames();r=mod.decompose_gap(d,'train')
    assert r['derived_signed_gap_mse']==pytest.approx(r['identity_mse_a_plus_mse_c_minus_2product'])
    assert r['derived_signed_gap_mse']==pytest.approx(r['signed_gap_mse_from_direct_model'])

def test_correlation_valid():
    r=mod.decompose_gap(fake_frames(),'train')
    assert -1<=r['error_pearson_corr']<=1

def test_error_summary_rows():
    d=fake_frames();r=mod.summarize_prediction_errors({'train':d,'validation':d},TARGETS)
    assert len(r)==8 and set(r.target)==set(TARGETS)

def test_gap_group_counts():
    d=fake_frames();r=mod.grouped_errors({'train':d},TARGETS,'gap')
    assert r.groupby('target')['n'].sum().eq(len(d)).all()

def test_length_group_counts():
    d=fake_frames();r=mod.grouped_errors({'train':d},TARGETS,'length')
    assert r.groupby('target')['n'].sum().eq(len(d)).all()

def test_decisions_do_not_select_model():
    d=fake_frames();e=mod.summarize_prediction_errors({'validation':d},TARGETS)
    s=mod.describe_shift(d,d,TARGETS)
    result=mod.decisions(e,s)
    assert result['next_experiments_must_be_preregistered_train_cv_only'] is True
    assert result['final_test_remains_unscored'] is True

def test_combine_train_predictions():
    df=fake_frames();
    frame=df[['film_id','split','description_text','has_text','source_conflict_flag',*TARGETS]]
    pred=df[['film_id',*(f'pred_{t}' for t in TARGETS)]]
    out=mod.combine_predictions(frame,pred,'train',TARGETS)
    assert len(out)==len(df)

def test_combine_validation_predictions():
    df=fake_frames();df['split']='validation'
    frame=df[['film_id','split','description_text','has_text','source_conflict_flag',*TARGETS]]
    preds=df[['film_id',*(f'pred_{t}' for t in TARGETS)]].rename(columns={f'pred_{t}':f'pred_selected_{t}' for t in TARGETS})
    out=mod.combine_predictions(frame,preds,'validation',TARGETS)
    assert len(out)==len(df)
    assert out['pred_critic_score'].equals(df['pred_critic_score'])

def test_combine_rejects_duplicate_id():
    df=fake_frames();frame=df[['film_id','split','description_text','has_text','source_conflict_flag',*TARGETS]]
    preds=df[['film_id',*(f'pred_{t}' for t in TARGETS)]].copy()
    preds.loc[1,'film_id']=preds.loc[0,'film_id']
    with pytest.raises(ValueError,match='Nonunique IDs'):mod.combine_predictions(frame,preds,'train',TARGETS)

def test_combine_rejects_mismatched_id():
    df=fake_frames();frame=df[['film_id','split','description_text','has_text','source_conflict_flag',*TARGETS]]
    preds=df[['film_id',*(f'pred_{t}' for t in TARGETS)]].copy()
    preds.loc[1,'film_id']='ANOTHER'
    with pytest.raises(ValueError,match='prediction IDs mismatch'):mod.combine_predictions(frame,preds,'train',TARGETS)

def test_char_vocab_diagnostics_training_only():
    a=fake_frames(18); b=fake_frames(10)
    b['description_text']='New and unseen words in a very different scene'
    b['has_text']=True
    spec={'selection':{'representations':[{'name':'char_wb_3to5','params':{
      'analyzer':'char_wb','ngram_range':[3,5],'min_df':1,'max_features':25000,
      'sublinear_tf':True,'lowercase':True,'norm':'l2'}}]}}
    r=mod.text_diagnostics(a,b,spec)
    assert len(r)==2 and r.iloc[0].vocabulary_size_fit_on_training_only==r.iloc[1].vocabulary_size_fit_on_training_only
    assert r.iloc[0].missing_count==1
    assert 0<=r.iloc[1].char_ngram_occurrence_coverage<=1

def test_config_is_four_target_and_blocks_test():
    config=json.loads((SCRIPT.parents[1]/'config/chapter2_2_tfidf_diagnostics_v05.json').read_text())
    assert config['no_test_transform_or_prediction'] is True
    assert config['target_names']==TARGETS
    assert config['split_n']['test']==1881

def test_all_expected_output_names_unique():
    assert len(mod.OUT_FILES)==len(set(mod.OUT_FILES))

def test_synthetic_end_to_end_builder_no_parquet(tmp_path,monkeypatch):
    cfg=json.loads((SCRIPT.parents[1]/'config/chapter2_2_tfidf_diagnostics_v05.json').read_text())
    cfg['out_dir']='reports/chapter2/tfidf_diagnostics_v05'
    cfg['master_n']=30
    cfg['split_n']={'train':18,'validation':12,'test':0}
    config_path=tmp_path/mod.CONFIG
    config_path.parent.mkdir(parents=True)
    config_path.write_text(json.dumps(cfg))
    a=fake_frames(18)
    b=fake_frames(12);b['film_id']=[f'V{i:03d}' for i in range(len(b))];b['split']='validation'
    cfg04={'selection':{'representations':[{'name':'char_wb_3to5','params':{
      'analyzer':'char_wb','ngram_range':[3,5],'min_df':1,'max_features':25000,
      'sublinear_tf':True,'lowercase':True,'norm':'l2'}}]}}
    monkeypatch.setattr(mod,'load_inputs',lambda root,configuration:(a,b,cfg04))
    result=mod.run(tmp_path)
    assert result['status']=='PASS_V05_TFIDF_DIAGNOSTICS_NO_MODEL_SELECTION'
    assert result['model_fitted'] is False and result['model_selected'] is False
    assert result['final_test_transformed_or_predicted'] is False
    for f in mod.OUT_FILES:
        assert (tmp_path/cfg['out_dir']/f).exists()
    with pytest.raises(ValueError,match='refusing overwrite'):mod.run(tmp_path)
