from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from matched_tfidf import (paired_bootstrap,fit_and_predict,load_plot_docs,
                           compare,get_args)
from verify_matched_results import verify


def make_fixture(tmp_path:Path):
    repo=tmp_path/'repo'
    (repo/'data'/'processed').mkdir(parents=True)
    (repo/'data'/'raw').mkdir(parents=True)
    films=[];split=[];plots=[];reviews=[]
    for i in range(60):
        fid=f'film_{i:03d}'
        part='train' if i<36 else ('validation' if i<48 else 'test')
        score=float([18,30,45,65,80,95][i%6])
        films.append({'film_id':fid,'critic_score':score,'audience_score':min(100,score+3),
                      'split':'train' if i%2==0 else 'validation'})  # deliberately WRONG
        split.append({'film_id':fid,'split':part})
        if i!=39:
            plots.append({'film_id':fid,'description_text':
                          (f'An adventurous hero and a rival fight for justice in city {i}. '
                           'A surprising journey leads them to a difficult moral question.')})
        if i!=12:
            for j in range(6):
                reviews.append({'id':fid,'reviewId':f'R{i}-{j}',
                                'reviewText':('Fantastic great wonderful magnificent impressive cinema. '
                                             if score>=50 else 'Terrible bad awful boring disappointment film. ')+
                                             f'This movie follows many choices in chapter {j}.'})
    # Duplicate ID with identical text must be ignored.
    reviews.append(reviews[0].copy())
    master=repo/'data'/'processed'/'master.csv'
    sp=repo/'data'/'processed'/'splits.csv'
    pp=repo/'data'/'processed'/'plots.csv'
    rev=repo/'data'/'raw'/'reviews.csv'
    pd.DataFrame(films).to_csv(master,index=False)
    pd.DataFrame(split).to_csv(sp,index=False)
    pd.DataFrame(plots).to_csv(pp,index=False)
    pd.DataFrame(reviews).to_csv(rev,index=False)
    return repo,master,sp,pp,rev


def test_bootstrap_constant_win_has_positive_interval():
    y=np.array([0.,20.,40.,60.,80.,100.])
    plot=y+10
    review=y+3
    res, draws=paired_bootstrap(y,review,plot,B=100,seed=99,permutations=199)
    assert res['point_improvement_points']==7
    assert res['bootstrap_2p5']==7
    assert res['bootstrap_97p5']==7
    assert len(draws)==100
    assert res['films_review_smaller_abs_error']==len(y)


def test_bootstrap_size_mismatch_raises():
    with pytest.raises(ValueError,match='identical length'):
        paired_bootstrap(np.arange(5),np.arange(4),np.arange(5))


def test_fitting_separate_corpora_same_rows():
    x=pd.DataFrame({'critic_score':np.arange(20)*4.,
                    'review_document':['awesome good']*10+['awful bad']*10,
                    'plot_document':[f'hero journey plot number {i}' for i in range(20)]})
    v=x.iloc[-5:].copy()
    p,meta,_,_=fit_and_predict(x.iloc[:15],v,source='review',min_df=1,
                               max_features=200,ridge_alpha=10.0)
    assert len(p)==5
    assert meta['training_matrix_shape'][0]==15
    assert meta['validation_matrix_shape'][0]==5


def test_end_to_end_official_splits_and_test_protection(tmp_path):
    repo,master,split,plot,rev=make_fixture(tmp_path)
    out=tmp_path/'results'
    args=get_args(['--repo-root',str(repo),'--master',str(master),'--splits',str(split),
                  '--plot-corpus',str(plot),'--review-corpus',str(rev),
                  '--output',str(out),'--bootstrap-repetitions','45',
                  '--randomization-repetitions','99'])
    result=compare(args)
    assert result==out.resolve()
    report=json.loads((out/'analysis_summary.json').read_text(encoding='utf8'))
    assert report['status']=='PASS_COMPLETE'
    assert report['matched_training_films']==35  # one train film has no reviews
    assert report['matched_validation_films']==11  # one validation film lacks plot
    assert report['review_extraction_audit']['duplicate_review_ids_ignored']==1
    assert report['shared_training_and_validation_ids'] is True
    assert report['final_test_evaluated'] is False
    preds=pd.read_csv(out/'matched_validation_predictions.csv')
    assert len(preds)==11
    assert set(preds.film_id)=={f'film_{i:03d}' for i in range(36,48) if i != 39}
    assert set(preds.film_id).isdisjoint({f'film_{i:03d}' for i in range(48,60)})
    metrics=pd.read_csv(out/'matched_validation_metrics.csv')
    assert len(metrics)==3
    assert all(metrics.n == 11)
    assert set(metrics.model)=={'training_mean','plot_description_tfidf_ridge','review_excerpt_tfidf_ridge'}
    assert (out/'01_matched_actual_vs_predicted.png').exists()
    assert (out/'04_paired_film_absolute_errors.png').exists()
    assert (out/'paired_bootstrap_summary.json').exists()
    id_audit=pd.read_csv(out/'review_identifier_match_audit.csv')
    assert id_audit.matched_unique_films.max()==59  # one synthetic film has zero archive reviews


def test_bad_mapping_fails_without_making_predictions(tmp_path):
    repo,master,split,plot,rev=make_fixture(tmp_path)
    altered=pd.read_csv(rev)
    altered['id']='not_a_valid_id'
    altered.to_csv(rev,index=False)
    out=tmp_path/'error'
    args=get_args(['--repo-root',str(repo),'--master',str(master),'--splits',str(split),
                   '--plot-corpus',str(plot),'--review-corpus',str(rev),
                   '--output',str(out),'--bootstrap-repetitions','10',
                   '--randomization-repetitions','19'])
    with pytest.raises(ValueError,match='LOW COVERAGE'):
        compare(args)
    report=json.loads((out/'analysis_summary.json').read_text(encoding='utf8'))
    assert report['status']=='FAILED_REQUIRES_CORRECTION'
    assert not (out/'matched_validation_predictions.csv').exists()


def test_independent_verification_and_tamper_detection(tmp_path):
    repo,master,split,plot,rev=make_fixture(tmp_path)
    # Verification uses the official default Phase 1C path.
    import shutil
    target=repo/'data'/'processed'/'phase1c_temporal_split_assignments_v01.parquet'
    # The test environment has no parquet dependency. Mock read_table to use the CSV.
    import verify_matched_results as verifier
    src=verifier.read_table
    def load(path):
        if str(path)==str(target):
            return pd.read_csv(split)
        return src(path)
    out=tmp_path/'verify_out'
    args=get_args(['--repo-root',str(repo),'--master',str(master),'--splits',str(split),
                   '--plot-corpus',str(plot),'--review-corpus',str(rev),'--output',str(out),
                   '--bootstrap-repetitions','15','--randomization-repetitions','19'])
    compare(args)
    from unittest.mock import patch
    with patch.object(verifier,'read_table',side_effect=load):
        check=verify(repo,out)
        assert check['status']=='PASS_INDEPENDENT_OUTPUT_AUDIT'
        bad=pd.read_csv(out/'matched_validation_predictions.csv')
        bad.loc[0,'abs_err_review']=bad.loc[0,'abs_err_review']+5
        bad.to_csv(out/'matched_validation_predictions.csv',index=False)
        with pytest.raises(ValueError,match='saved per-film error mismatch'):
            verify(repo,out)
