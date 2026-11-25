from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('baseline', ROOT/'scripts/build_chapter2_2_tfidf_baseline_v03.py')
baseline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
spec2=importlib.util.spec_from_file_location('verify', ROOT/'scripts/verify_chapter2_2_tfidf_baseline_v03.py')
verify=importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(verify)
CFG=json.loads((ROOT/'config/chapter2_2_tfidf_word_baseline_v03.json').read_text())


def sample_frame():
    # On purpose, a test-only unique term must not enter the train-only vocabulary.
    features=[]; targets=[]
    for split,n in [('train',15),('validation',5),('test',4)]:
        for i in range(n):
            filmid=f'{split}-{i:02d}'
            if split=='test':txt='quixoticmosquito unicornunique banana'
            elif i==0 and split=='train':txt=None
            else:txt=(['An ocean adventure with a marine hero and a storm',
                       'A family drama about childhood and difficult choices',
                       'A futuristic fantasy adventure set in a distant city'][i%3])
            critic=50 + (i%5)*4 + (3 if split=='test' else 0)
            audience=52 + (i%3)*6
            features.append({'film_id':filmid,'split':split,'description_text':txt,
                             'has_text':txt is not None,'description_words':len(txt.split()) if txt else 0,
                             'historically_prerelease_verified':False,'source_conflict_flag':False})
            targets.append({'film_id':filmid,'split':split,'critic_score':critic,
                            'audience_score':audience,'signed_gap_audience_minus_critic':audience-critic,
                            'absolute_gap':abs(audience-critic)})
    return pd.DataFrame(features),pd.DataFrame(targets)


def cfg_for_fixture():
    cfg=json.loads(json.dumps(CFG))
    cfg['master_n']=24
    cfg['split_n']={'train':15,'validation':5,'test':4}
    cfg['source_n']={'usable_text':23,'missing_or_held':1}
    return cfg


def test_frozen_spec():
    assert CFG['master_n']==13180
    assert CFG['split_n']=={'train':9002,'validation':2297,'test':1881}
    assert CFG['evaluation']['test_split_policy']=='LOCKED_NOT_SCORED_NOT_TRANSFORMED'
    assert CFG['preprocessing']['tfidf']['ngram_range']==[1,2]
    assert CFG['target_names']==['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']


def test_data_reconciles():
    c,t=sample_frame()
    frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    assert len(frame)==24 and frame.film_id.nunique()==24


def test_missing_text_kept():
    c,t=sample_frame();frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    assert frame.has_text.sum()==23
    assert frame.description_text.isna().sum()==1


def test_wrong_gap_fails():
    c,t=sample_frame(); t.loc[0,'signed_gap_audience_minus_critic']=100
    with pytest.raises(ValueError,match='Signed gap'): baseline.validate_input_frames(c,t,cfg_for_fixture())


def test_wrong_split_fails():
    c,t=sample_frame();c.loc[0,'split']='test'
    with pytest.raises(ValueError,match='Split counts'): baseline.validate_input_frames(c,t,cfg_for_fixture())


def test_duplicate_ids_fail():
    c,t=sample_frame();c.loc[0,'film_id']=c.loc[1,'film_id']
    with pytest.raises(ValueError,match='Duplicated'):baseline.validate_input_frames(c,t,cfg_for_fixture())


def test_prerelease_false():
    c,t=sample_frame();c.loc[0,'historically_prerelease_verified']=True
    with pytest.raises(ValueError,match='pre-release'): baseline.validate_input_frames(c,t,cfg_for_fixture())


def test_fit_and_predictions():
    c,t=sample_frame();frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    metrics,preds,diag=baseline.fit_and_evaluate(frame,cfg_for_fixture())
    assert len(metrics)==10
    assert len(preds)==5
    assert diag['n_train']==15 and diag['n_test_not_scored']==4
    assert set(preds.film_id)==set(c.loc[c.split=='validation','film_id'])
    assert diag['vocabulary_size']>0
    assert diag['missing_train']==1
    assert not diag['test_transform_or_prediction_performed']
    assert (np.abs(preds['pred_ridge_audience_score']-preds['pred_ridge_critic_score']) - preds['pred_derived_ridge_absolute_gap']).abs().max()<1e-10


def test_train_only_vocabulary():
    c,t=sample_frame();frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    train=frame.loc[frame.split=='train']
    vec=baseline.vectorizer_from_spec(cfg_for_fixture())
    vec.fit(train.description_text.fillna(''))
    assert 'quixoticmosquito' not in vec.vocabulary_
    assert 'unicornunique' not in vec.vocabulary_


def test_gap_models_distinct():
    c,t=sample_frame();frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    metrics,preds,diag=baseline.fit_and_evaluate(frame,cfg_for_fixture())
    assert set(metrics.loc[metrics.target=='absolute_gap','model'])=={'dummy','ridge','derived_ridge'}


def test_metric_independent():
    y=[0,2,4];p=[1,3,5]
    x=verify.recomputed_metrics(y,p)
    assert x['mae']==1.0 and x['rmse']==1.0 and x['r2']<1.0


def test_finite_prediction_check():
    with pytest.raises(ValueError,match='Invalid'):baseline.metric_values([1,2],[np.nan,3])


def test_no_train_validation_overlap():
    c,t=sample_frame();frame=baseline.validate_input_frames(c,t,cfg_for_fixture())
    train=frame[frame.split=='train'].copy();val=frame[frame.split=='validation'].copy()
    val.loc[val.index[0],'film_id']=train.film_id.iloc[0]
    with pytest.raises(ValueError,match='overlap'):baseline.check_train_only_fit(train,val)


def test_sha256(tmp_path):
    f=tmp_path/'b';f.write_bytes(b'abc')
    assert baseline.sha256(f)==verify.digest(f)


def test_no_fixed_test_evaluation_in_code():
    source=(ROOT/'scripts/build_chapter2_2_tfidf_baseline_v03.py').read_text()
    assert "val = frame.loc[frame.split.eq('validation')]" in source
    assert 'vectorizer.fit_transform(train_text)' in source
    assert 'vectorizer.transform(val_text)' in source


def test_full_synthetic_build_and_independent_verify(tmp_path, monkeypatch):
    c,t=sample_frame()
    cfg=cfg_for_fixture()
    base=tmp_path
    conf=base/'config';conf.mkdir()
    cp=base/'data/processed/chapter2_2_plot_corpus_v02.parquet';cp.parent.mkdir(parents=True)
    tp=base/'data/processed/chapter2_2_four_targets_v02.parquet'
    cp.write_bytes(b'synthetic corpus parquet placeholder; no real data')
    tp.write_bytes(b'synthetic target parquet placeholder; no real data')
    cfg['inputs']['corpus_sha256']=baseline.sha256(cp)
    cfg['inputs']['targets_sha256']=baseline.sha256(tp)
    (conf/'chapter2_2_tfidf_word_baseline_v03.json').write_text(json.dumps(cfg))
    report=base/'reports/chapter2/tfidf_plot_corpus_v02/report.json';report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'status':'PASS_V02_RETROSPECTIVE_CORPUS_NOT_PRERELEASE_CERTIFIED',
       'output_sha256':{cp.name:baseline.sha256(cp),tp.name:baseline.sha256(tp)}}))
    def mock_parquet(path,columns=None):
        f=c if str(path).endswith(cp.name) else t
        return f[columns].copy() if columns is not None else f.copy()
    with monkeypatch.context() as m:
        m.setattr(baseline.pd,'read_parquet',mock_parquet)
        r=baseline.run(base)
        assert r['status']=='PASS_V03_RETROSPECTIVE_TFIDF_TRAIN_VALIDATION_ONLY'
        check=verify.verify(base)
        assert check['status']=='PASS_V03_TFIDF_BASELINE_VERIFY'
        assert check['test_film_count_unscored']==4
    # The test is deliberately storage-backend independent; local user runs actual Parquet.
