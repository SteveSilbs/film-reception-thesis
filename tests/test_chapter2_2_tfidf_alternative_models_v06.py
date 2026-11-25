from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import build_chapter2_2_tfidf_alternative_models_v06 as m
import verify_chapter2_2_tfidf_alternative_models_v06 as v

HERE=Path(__file__).resolve().parents[1]

def config():
    d=json.loads((HERE/m.SPEC).read_text('utf8'))
    return d

def sample(n=63):
    names=['science fiction alien spaceships','romantic comedy city lovers','historical drama soldiers conflict',
           'documentary interviews learning','thriller detective homicide','fantasy magic enchanted kingdom',
           'family musical singing friendship','crime mystery police investigation','horror haunted ghost house']
    rows=[]
    for i in range(n):
        critic=30+(i*7)%62
        audience=28+(i*11)%70
        gap=audience-critic
        rows.append({'film_id':f'film_{i:05d}',
          'description_text':f'The {names[i%len(names)]} travels through an adventurous original story about families and the future of the world {i%7}.',
          'critic_score':float(critic),'audience_score':float(audience),
          'signed_gap_audience_minus_critic':float(gap),'absolute_gap':float(abs(gap))})
    return pd.DataFrame(rows)

def tinyconfig():
    c=config()
    c['model_space']['candidates']=[c['model_space']['candidates'][0],c['model_space']['candidates'][2]]
    c['model_space']['sgd']['max_iter']=200
    c['model_space']['linear_svr']['max_iter']=1000
    return c

def rep():
    return {'name':'char_wb_3to5','params':{'analyzer':'char_wb','ngram_range':[3,5],
                                         'min_df':1,'max_df':1.0,'max_features':1000}}

def with_ridge(train,config):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    tr=train.copy()
    ys=tr[config['target_names']].to_numpy(float)
    groups=m.groups_for(tr)
    folds=list(m.GroupKFold(n_splits=3).split(np.arange(len(tr)),groups=groups))
    arr=np.full((len(tr),4),np.nan)
    for fit,hold in folds:
        vec=m.make_vectorizer(rep())
        x=vec.fit_transform(tr.iloc[fit].description_text)
        h=vec.transform(tr.iloc[hold].description_text)
        r=Ridge(alpha=10, solver='lsqr')
        r.fit(x,ys[fit]);arr[hold]=r.predict(h)
    out=pd.DataFrame({'film_id':tr.film_id})
    for j,t in enumerate(config['target_names']):out[f'pred_{t}']=arr[:,j]
    return out

def test_phase_and_targets():
    c=config();assert c['split_n']=={'train':9002,'validation':2297,'test':1881}
    assert len(c['target_names'])==4 and c['assessment']['no_test_transforms_or_predictions']

def test_algorithms_fixed():
    c=config()
    assert len(c['model_space']['candidates'])==4
    assert {a['family'] for a in c['model_space']['candidates']}=={'sgd_elasticnet','linear_svr'}

def test_text_hash_normalization():
    assert m.text_hash(' A   B ') == m.text_hash('a b')
    assert m.text_hash('A B') != m.text_hash('A C')

def test_duplicate_grouping():
    df=sample(5);df.loc[1,'description_text']=' '+str(df.loc[0,'description_text']).upper()+'  '
    assert m.groups_for(df)[0]==m.groups_for(df)[1]

def test_missing_text_unique():
    df=sample(3);df.loc[0,'description_text']='';df.loc[1,'description_text']=np.nan
    assert m.groups_for(df)[0]!=m.groups_for(df)[1]

def test_vectorizer_ngrams():
    assert m.make_vectorizer(rep()).ngram_range==(3,5)

def test_svr_and_sgd_correct_family():
    c=tinyconfig();assert m.estimator(c['model_space']['candidates'][0],c).__class__.__name__=='LinearSVR'
    assert m.estimator(c['model_space']['candidates'][1],c).__class__.__name__=='SGDRegressor'

def test_metrics_reconcile():
    r=m.metrics([1,2,3],[1,3,4]);s=v.eval_metrics([1,2,3],[1,3,4]);
    assert all(np.isclose(r[k],s[k]) for k in s)

def test_reject_invalid_metrics():
    with pytest.raises(ValueError):m.metrics([0,1],[np.nan,4])

def test_oof_train_only_and_fold_counts():
    train=sample(63);c=tinyconfig()
    oof,folds=m.model_oof(train,c,rep())
    assert len(oof)==63 and len(folds)==3 and sum(folds.n_holdout)==63
    assert oof.shape[1]==1+2*4
    assert np.isfinite(oof.iloc[:,1:].to_numpy(float)).all()

def test_metrics_selection_and_verifier_consistency():
    train=sample(63);c=tinyconfig()
    oof,folds=m.model_oof(train,c,rep());ridge=with_ridge(train,c)
    cv=m.candidate_metrics(train,oof,ridge,c)
    selected=m.select_from_cv(cv,c)
    assert len(cv)==3*4 and len(selected)==4
    assert v.verify_tables(train,oof,ridge,cv,selected,c,folds)

def test_perturbed_prediction_fails_verifier():
    train=sample(63);c=tinyconfig()
    oof,folds=m.model_oof(train,c,rep());ridge=with_ridge(train,c)
    cv=m.candidate_metrics(train,oof,ridge,c);sel=m.select_from_cv(cv,c)
    col=oof.columns[1];oof.loc[0,col]+=10
    with pytest.raises(ValueError):v.verify_tables(train,oof,ridge,cv,sel,c,folds)

def test_perturbed_selection_fails_verifier():
    train=sample(63);c=tinyconfig()
    oof,folds=m.model_oof(train,c,rep());ridge=with_ridge(train,c)
    cv=m.candidate_metrics(train,oof,ridge,c);sel=m.select_from_cv(cv,c)
    sel.loc[0,'primary_cv_candidate']='some_other_model'
    with pytest.raises(ValueError):v.verify_tables(train,oof,ridge,cv,sel,c,folds)

def test_selection_is_train_only_and_threshold():
    c=tinyconfig();t='critic_score'
    rows=pd.DataFrame([{'target':t,'candidate':'ridge_v04_frozen','family':'ridge','mae':10,'rmse':11,'r2':0,'ridge_v04_cv_mae':10,'relative_mae_improvement_vs_ridge':0},
                       {'target':t,'candidate':'a','family':'linear_svr','mae':9.95,'rmse':11,'r2':0,'ridge_v04_cv_mae':10,'relative_mae_improvement_vs_ridge':.005}])
    c['target_names']=[t];sel=m.select_from_cv(rows,c)
    assert sel.iloc[0].primary_cv_candidate=='a' and sel.iloc[0].recommended_reference=='ridge_v04_frozen'

def test_sha():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'test.bin';path.write_bytes(b'12345')
        assert m.digest(path)==v.digest(path)

def test_pyarrow_available_for_local_full_run():
    pytest.importorskip('pyarrow')
