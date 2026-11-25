import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import divisive_review_tfidf_v01 as m
from cross_corpus_analysis import aggregate_review_text


def sample_data(n=72):
    rows=[]
    for i in range(n):
        cat=i%3
        if cat==0:
            crit,aud=32+i%7,88-i%4
            doc='delightful popcorn rollercoaster crowd pleaser wildly entertaining satisfying cheering audience joyful'
        elif cat==1:
            crit,aud=91-i%4,22+i%5
            doc='daring formal artistry profound direction complex challenging divisive sophisticated masterpiece'
        else:
            crit,aud=61+i%3,62-i%3
            doc='ordinary adequate competent film steady predictable routine familiar moderate middle'
        doc=doc+' distinct pattern '+('brilliant' if i%2 else 'average')
        rows.append({'film_id':f'film_{i:03d}','title':f'Title {i}',
            'critic_score':crit,'audience_score':aud,'reviews_in_document':i%7+5,
            'document':doc,'release_year':1990+(i%24)})
    return pd.DataFrame(rows)


def config(**kwargs):
    args=dict(min_reviews=5,min_doc_freq=3,film_id='',film_title='',alpha=10.0,
              min_df=2,vocab=100,cv_folds=3,seed=2026)
    args.update(kwargs)
    return SimpleNamespace(**args)


def test_targets_and_cleaning():
    x=m.validate_and_derive(sample_data())
    assert len(x)==72
    assert (x.absolute_gap == x.signed_gap.abs()).all()
    assert x.signed_gap.min()<0 and x.signed_gap.max()>0


def test_duplicate_film_id_rejected():
    x=sample_data()
    x.loc[1,'film_id']=x.loc[0,'film_id']
    with pytest.raises(ValueError,match='duplicate'):
        m.validate_and_derive(x)


def test_missing_score_rejected():
    x=sample_data();x.loc[2,'critic_score']=np.nan
    with pytest.raises(ValueError,match='critic_score'):
        m.validate_and_derive(x)


def test_min_review_filter():
    x=sample_data();x.loc[0,'reviews_in_document']=0
    d=m.validate_and_derive(x,5)
    assert len(d)==71 and 'film_000' not in d.film_id.tolist()


def test_film_selection_exact_and_ambiguous():
    d=m.validate_and_derive(sample_data())
    ix,_=m.select_film(d,'film_007',None)
    assert d.iloc[ix].film_id=='film_007'
    ix,_=m.select_film(d,None,'Title 7')
    assert d.iloc[ix].film_id=='film_007'
    d.loc[d.film_id=='film_008','title']='Title 7'
    with pytest.raises(ValueError,match='matches 2'):
        m.select_film(d,None,'Title 7')


def test_local_contribution_exact():
    d=m.validate_and_derive(sample_data())
    vec,reg,x=m.train_ridge(d.iloc[:60],10,100,2)
    for idx in (0,1):
        terms,pred,intercept=m.local_contributions(vec,reg,d.iloc[70].document,idx)
        assert np.isclose(pred,intercept+terms.contribution_points.sum(),atol=1e-5)
        assert np.allclose(terms.contribution_points,terms.ridge_coefficient*terms.tfidf_value)


def test_global_direction_and_support():
    d=m.validate_and_derive(sample_data())
    vec,reg,x=m.train_ridge(d,10,100,2)
    table=m.all_global_terms(vec,reg,x)
    assert table.film_document_frequency.min()>=2
    pos=m.top_terms(table,'signed_gap_coefficient','positive',10,3)
    neg=m.top_terms(table,'signed_gap_coefficient','negative',10,3)
    assert len(pos)>0 and len(neg)>0
    assert (pos.signed_gap_coefficient>0).all() and (neg.signed_gap_coefficient<0).all()


def test_exact_review_id_duplicate_conflict(tmp_path):
    r=tmp_path/'reviews.csv'
    pd.DataFrame({'id':['key1','key1'],'reviewId':['r1','r1'],
                  'reviewText':['great movie','different review']}).to_csv(r,index=False)
    with pytest.raises(ValueError,match='Conflicting duplicate reviewId'):
        aggregate_review_text(r,{'key1':'film_001'},{'film_001'},tmp_path,'id','reviewText','reviewId',0,0)


def test_end_to_end_oof_plots_and_metrics(tmp_path):
    d=sample_data()
    result=m.run_analysis(d,tmp_path,config(film_id='film_017'))
    assert result['status'].startswith('PASS_')
    assert result['selected_film']['was_excluded_from_local_training'] is True
    assert result['selected_film']['film_id']=='film_017'
    assert result['selected_film']['outer_fold'] in (1,2,3)
    for f in ('01_corpus_top10_divisive_terms.png',
              '02_corpus_top10_audience_favored_terms.png',
              '03_corpus_top10_critic_favored_terms.png',
              '04_selected_film_absolute_gap_terms.png',
              '05_selected_film_signed_gap_terms.png','06_oof_gap_reconstruction.png',
              'global_term_coefficients.csv','film_oof_predictions.csv',
              'analysis_summary.json','RESULTS_AND_INTERPRETATION.txt'):
        assert (tmp_path/f).is_file(),f
    oof=pd.read_csv(tmp_path/'film_oof_predictions.csv')
    assert len(oof)==72 and oof.film_id.is_unique
    for t in m.TARGETS:
        err=np.abs(oof[t]-oof[f'oof_{t}_pred']).mean()
        assert np.isclose(err,result['cv_performance'][t]['tfidf_ridge_oof']['mae'])
        loc=result['selected_film']['local_predictions'][t]
        assert np.isclose(loc['predicted'],loc['intercept']+loc['all_term_contributions_sum'],atol=1e-5)


def test_auto_film_is_max_gap():
    d=m.validate_and_derive(sample_data())
    ix,why=m.select_film(d,None,None)
    assert d.iloc[ix].absolute_gap==d.absolute_gap.max()
    assert why.startswith('AUTO_')


def test_independent_verifier_accepts_and_rejects_tampering(tmp_path):
    from verify_divisive_review_tfidf_v01 import check
    m.run_analysis(sample_data(),tmp_path,config(film_id='film_018'))
    assert check(tmp_path)['status'].startswith('PASS_')
    df=pd.read_csv(tmp_path/'film_all_signed_gap_contributions.csv')
    df.loc[0,'contribution_points']+=.25
    df.to_csv(tmp_path/'film_all_signed_gap_contributions.csv',index=False)
    with pytest.raises(AssertionError,match='Incorrect TF-IDF'):
        check(tmp_path)


def test_independent_verifier_detects_oof_tampering(tmp_path):
    from verify_divisive_review_tfidf_v01 import check
    m.run_analysis(sample_data(),tmp_path,config(film_id='film_017'))
    df=pd.read_csv(tmp_path/'film_oof_predictions.csv')
    df.loc[10,'oof_absolute_gap_pred']+=3
    df.to_csv(tmp_path/'film_oof_predictions.csv',index=False)
    with pytest.raises(AssertionError,match='Out-of-fold metric mismatch'):
        check(tmp_path)


def test_real_input_loader_exact_movie_keys_and_review_counts(tmp_path):
    d=sample_data(72)
    master=d[['film_id','title','critic_score','audience_score','release_year']].copy()
    mp=tmp_path/'master.csv';master.to_csv(mp,index=False)
    rr=[]
    for item in d.itertuples():
        for j in range(5):
            rr.append({'id':item.film_id,'reviewId':item.film_id+f'_{j}',
                       'reviewText':item.document})
    rp=tmp_path/'reviews.csv';pd.DataFrame(rr).to_csv(rp,index=False)
    args=config()
    args.repo=str(tmp_path);args.master=str(mp);args.reviews=str(rp)
    args.review_movie_key='';args.master_review_key='';args.review_map=''
    frame,info=m.load_real_files(args,tmp_path)
    assert len(frame)==72
    assert int(frame.reviews_in_document.sum())==360
    assert info['canonical_films']==72
    s=m.run_analysis(frame,tmp_path,args,info)
    assert s['eligible_films']==72
    from verify_divisive_review_tfidf_v01 import check
    assert check(tmp_path)['status'].startswith('PASS_')
