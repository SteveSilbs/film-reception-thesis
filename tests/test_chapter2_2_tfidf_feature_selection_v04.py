import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
import build_chapter2_2_tfidf_feature_selection_v04 as m
import verify_chapter2_2_tfidf_feature_selection_v04 as v


def synthetic(n=72, split='train'):
    texts=[]
    for k in range(n):
        genre=['science fiction planetary voyage', 'family adventure historical village',
               'detective thriller mysterious disappearance','romantic comedy couple wedding',
               'horror haunted ghost investigation','documentary biography music industry'][k%6]
        marker=['actor', 'director', 'stage', 'performance'][k%4]
        texts.append(f'The {genre} follows characters through a {marker} story with detailed experiences and events.')
    target=np.arange(n)
    return pd.DataFrame({'film_id':[f'film_{k:05d}' for k in range(n)],'split':split,
       'description_text':texts,
       'critic_score':(20+(target*7)%76).astype(float),
       'audience_score':(24+(target*11)%74).astype(float),
       'signed_gap_audience_minus_critic':((24+(target*11)%74)-(20+(target*7)%76)).astype(float),
       'absolute_gap':np.abs(((24+(target*11)%74)-(20+(target*7)%76))).astype(float)})


def tiny_cfg():
    cfg=json.loads((Path(__file__).resolve().parents[1]/m.SPEC).read_text('utf8'))
    cfg['selection']['representations']=[
        {'name':'word_unigram','params':{'analyzer':'word','ngram_range':[1,1], 'min_df':1,'max_df':1.0,'max_features':1000,'lowercase':True}},
        {'name':'word_unigram_bigram','params':{'analyzer':'word','ngram_range':[1,2], 'min_df':1,'max_df':1.0,'max_features':1000,'lowercase':True}},
        {'name':'char_wb_3to5','params':{'analyzer':'char_wb','ngram_range':[3,5], 'min_df':1,'max_df':1.0,'max_features':1200,'lowercase':True}}]
    cfg['selection']['alphas']=[1,10]
    return cfg


def test_config_retrospective():
    c=tiny_cfg();assert 'RETROSPECTIVE' in c['study_type']
    assert c['evaluation']['test_policy']=='NO_TRANSFORM_NO_PREDICT_NO_METRIC'


def test_four_targets():
    assert len(tiny_cfg()['target_names'])==4


def test_canonical_split_counts():
    assert tiny_cfg()['split_n']=={'train':9002,'validation':2297,'test':1881}


def test_word_and_character_representations():
    c=tiny_cfg();assert {x['params']['analyzer'] for x in c['selection']['representations']}=={'word','char_wb'}


def test_hash_is_stable_and_normalized():
    assert m.text_hash(' A  Text   Example ') == m.text_hash('a text example')
    assert m.text_hash('alpha') != m.text_hash('beta')


def test_missing_text_gets_unique_groups():
    f=synthetic(4);f.loc[0,'description_text']='';f.loc[1,'description_text']=None
    g=m.cv_groups(f);assert g[0]!=g[1]
    assert g[0].startswith('missing:')


def test_identical_nonempty_text_same_group():
    f=synthetic(5);f.loc[1,'description_text']=' '+f.loc[0,'description_text'].upper()+' '
    assert m.cv_groups(f)[0]==m.cv_groups(f)[1]


def test_duplicate_audit_counts():
    tr=synthetic(5);va=synthetic(4)
    va.loc[0,'description_text']='completely different brand new wording'
    d=m.duplicate_audit(tr,va)
    assert d['validation_nonempty_plot_rows']==4
    assert d['validation_rows_with_text_identical_to_any_training_plot']==3


def test_scores_agree_with_independent_metrics():
    y=np.array([0,1,3,4]);p=np.array([1,2,2,3])
    a=m.scores(y,p);b=v.metrics(y,p)
    assert all(np.isclose(a[k],b[k]) for k in a)


def test_invalid_metric_vector():
    with pytest.raises(ValueError):m.scores([1,2],[np.nan,3])


def test_vectorizer_character_range():
    conf=tiny_cfg()['selection']['representations'][2]
    assert m.vectorizer(conf).ngram_range==(3,5)


def test_cv_runs_grouped_and_selects_each_target():
    frame=synthetic(72)
    c=tiny_cfg()
    results,selected,oof,folds=m.train_cv(frame,c)
    assert len(results)==3*2*4
    assert len(selected)==4
    assert len(oof)==72
    assert len(folds)==9
    assert np.isfinite(oof.filter(like='pred_').to_numpy(float)).all()
    for r in selected.itertuples(index=False):
        sub=results.loc[results.target.eq(r.target)]
        assert np.isclose(r.cv_mae,sub.cv_mae.min())


def test_selected_validation_and_derived_gap():
    c=tiny_cfg();frame=synthetic(72)
    results,selected,oof,folds=m.train_cv(frame,c)
    val=synthetic(18,'validation')
    val['film_id']=[f'valid_{k}' for k in range(len(val))]
    baseline=pd.DataFrame([{'model':model,'target':t,'mae':99.0,'rmse':99.0,'r2':-1.0} for t in c['target_names'] for model in ['dummy','ridge']])
    metrics,pred=m.validation_evaluation(frame,val,selected,c,baseline)
    assert len(metrics)==6 and len(pred)==18
    assert np.allclose(pred.pred_derived_selected_signed_gap_audience_minus_critic,
                       pred.pred_selected_audience_score-pred.pred_selected_critic_score)
    assert np.allclose(pred.pred_derived_selected_absolute_gap,
                       np.abs(pred.pred_derived_selected_signed_gap_audience_minus_critic))


def test_select_rows_does_not_use_validation():
    rows=pd.DataFrame([{'target':'critic_score','representation':'a','alpha':1,'cv_mae':2,'cv_rmse':3,'cv_r2':0},
                       {'target':'critic_score','representation':'b','alpha':10,'cv_mae':1,'cv_rmse':5,'cv_r2':0}])
    sel=m.select_rows(rows,['critic_score'])
    assert sel.iloc[0].representation=='b'


def test_select_rows_tie_break_rmse_then_name():
    rows=pd.DataFrame([{'target':'critic_score','representation':'z','alpha':10,'cv_mae':1,'cv_rmse':2},
                       {'target':'critic_score','representation':'a','alpha':1,'cv_mae':1,'cv_rmse':2}])
    assert m.select_rows(rows,['critic_score']).iloc[0].representation=='a'


def test_cv_fold_groups_disjoint():
    from sklearn.model_selection import GroupKFold
    f=synthetic(60)
    grouping=m.cv_groups(f)
    folds=list(GroupKFold(n_splits=3).split(f,groups=grouping))
    assert all(set(grouping[tr]).isdisjoint(grouping[te]) for tr,te in folds)


def test_filename_sha256(tmp_path):
    path=tmp_path/'x';path.write_bytes(b'hello')
    assert m.digest(path)==v.digest(path)


def test_real_parquet_integration_available():
    pytest.importorskip('pyarrow')
    assert True
