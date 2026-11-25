"""Integration, chronology/regime labeling, fallback and independent-output tests."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import all_data_review_metadata_fusion_v01 as m
from verify_all_data_review_metadata_fusion_v01 import verify


def source_data(base):
    rows=[];spl=[];revs=[];n=0
    rng=np.random.default_rng(1921)
    for year in range(1980,2022):
        for j in range(4):
            n+=1;fid=f'rt_film_{n:04d}'
            sentiment=(year*3+j*13+n)%5-2
            cr=float(np.clip(51+sentiment*9+(n%9-4)*2,3,99))
            au=float(np.clip(54+sentiment*5+(n%11-5)*2,3,99))
            rec={f:float((n*(k+3))%17) for k,f in enumerate(m.ALL_63) if f not in ('mpa_rating_group','tmdb_release_pattern','language_base')}
            rec.update({'mpa_rating_group':'PG' if n%2 else 'R',
                        'tmdb_release_pattern':'wide' if n%2 else 'limited',
                        'language_base':'en'})
            rec.update({'film_id':fid,'release_date_theaters':f'{year}-07-{j+1:02d}',
                        'critic_score':cr,'audience_score':au,
                        'split':'test'})  # Deliberately incorrect; authoritative splits override.
            rows.append(rec)
            group='train' if year<=2014 else ('validation' if year<=2018 else 'test')
            spl.append({'film_id':fid,'split':group})
            rcount=0 if n%13==0 else (2 if n%11==0 else 6)
            for k in range(rcount):
                token='fantastic amazing exciting' if sentiment>0 else ('terrible boring awful' if sentiment<0 else 'adequate average acceptable')
                revs.append({'id':fid,'reviewId':f'rev_{n}_{k}',
                             'reviewText':f'{token} film drama {k%3} {year} {j}'})
    # Identical duplicate review key must be ignored.
    revs.append(dict(revs[0]))
    ma=base/'master.csv';sp=base/'splits.csv';re=base/'reviews.csv'
    pd.DataFrame(rows).to_csv(ma,index=False)
    pd.DataFrame(spl).to_csv(sp,index=False)
    pd.DataFrame(revs).to_csv(re,index=False)
    return ma,sp,re


def sample_args(base,files,out):
    a,b,c=files
    return m.parse_args(['--repo',str(base),'--master',str(a),'--splits',str(b),
                         '--reviews',str(c),'--output',str(out),'--quick',
                         '--quick-film-limit','150','--rf-trees','3',
                         '--rf-seeds','163','--jobs','1','--bootstrap','20'])


def test_five_fold_all_data_and_independent_verifier(tmp_path):
    src=source_data(tmp_path)
    args=sample_args(tmp_path,src,tmp_path/'run')
    # Explicitly test complete input, not quick subset; preserve reduced estimators.
    args.quick=False
    args.rf_trees=3;args.rf_seeds=[163]
    args.hgb_iter=12;args.hgb_min_leaf=5
    args.outer_folds=3;args.inner_folds=3
    args.min_df=1;args.vocab=300;args.bootstrap=20
    args.min_review_train=5;args.min_second_train=3
    m.run(args)
    audit=verify(args.output)
    assert audit['status']=='PASS_INDEPENDENT_NONCHRONOLOGICAL_ALL_DATA_AUDIT'
    d=pd.read_csv(Path(args.output)/'all_data_oof_predictions.csv')
    assert set(d.split)=={'train','validation','test'}
    assert set(d.target)==set(m.TARGETS)
    assert len(d)==4*168
    assert d.groupby('target').film_id.nunique().eq(168).all()
    assert (~d.review_eligible).any()
    x=d[~d.review_eligible]
    for method in ('equal_blend','convex','ridge_stack'):
        assert np.allclose(x['pred_'+method],x.pred_metadata)
    assert x.pred_selected.notna().all()
    summ=json.loads((Path(args.output)/'analysis_summary.json').read_text())
    assert summ['original_phase1c_test_reused_for_exploratory_CV'] is True
    assert summ['status']=='PASS_ALL_CANONICAL_NONCHRONOLOGICAL_OOF'
    assert summ['coverage']['canonical_films']==168
    m.run(args)  # signature-locked checkpoint resume
    assert verify(args.output)['outer_folds']==3


def test_tampered_prediction_detected(tmp_path):
    src=source_data(tmp_path)
    args=sample_args(tmp_path,src,tmp_path/'run')
    m.run(args);verify(args.output)
    fp=Path(args.output)/'all_data_oof_predictions.csv'
    d=pd.read_csv(fp)
    d.loc[0,'pred_selected']+=12
    d.to_csv(fp,index=False)
    with pytest.raises(AssertionError):verify(args.output)


def test_signature_refuses_source_changes(tmp_path):
    src=source_data(tmp_path)
    args=sample_args(tmp_path,src,tmp_path/'run')
    m.run(args)
    with open(src[2],'a',encoding='utf8') as f:
        f.write('different,not_a_real_review,changed text\n')
    with pytest.raises(ValueError,match='signature'):
        m.run(args)


def test_conflicting_duplicate_review_rejected(tmp_path):
    ma,sp,rev=source_data(tmp_path)
    r=pd.read_csv(rev)
    one=r.iloc[0].copy()
    one['reviewText']='conflicting rewritten text'
    r=pd.concat([r,pd.DataFrame([one])],ignore_index=True)
    r.to_csv(rev,index=False)
    args=sample_args(tmp_path,(ma,sp,rev),tmp_path/'run')
    args_out=tmp_path/'out';args_out.mkdir()
    with pytest.raises(ValueError,match='Conflicting duplicate reviewId'):
        m.load_full(ma,sp,rev,args_out,args)


def test_film_target_outcomes_and_no_review_fallback():
    g=pd.DataFrame({'film_id':['a','b'],'target':['audience_score']*2,
                    'actual':[72.,42.],'pred_metadata':[70.,45.],
                    'pred_review':[60.,55.],'pred_dummy_median':[52.,52.],
                    'review_eligible':[True,False]})
    info={'final_ridge_stack':{'intercept':5.,'coef_metadata':0.5,'coef_review':0.5},
          'final_convex_review_weight':.3,'selected_method':'ridge_stack',
          'best_standalone':'review'}
    d=m.apply_models(g,info)
    assert d.loc[1,'pred_selected']==45.
    assert d.loc[1,'pred_ridge_stack']==45.
    assert d.loc[1,'pred_review']==55.
    assert d.loc[1,'pred_training_selected_standalone']==45.


def test_crossfit_selection_guardrail_on_training_only():
    rng=np.random.default_rng(5)
    n=100
    g=pd.DataFrame({'film_id':[str(i) for i in range(n)],
                    'actual':rng.normal(50,10,n),
                    'pred_metadata':rng.normal(50,8,n),
                    'pred_review':rng.normal(50,9,n),
                    'pred_dummy_median':np.full(n,50.),
                    'review_eligible':True})
    a=type('Args',(),{'min_gain_pct':.01,'stack_alpha':10.,'second_folds':3,
                      'min_second_train':4,'seed':19})()
    sel,cal=m.select_model(g,a)
    assert len(cal)==n
    assert set(sel['level2_scores'])==set(['dummy_median','metadata','review','equal_blend','convex','ridge_stack'])
    assert sel['selected_method'] in m.MODELS


def test_full_five_fold_partition():
    d=pd.DataFrame({'release_date_theaters':pd.date_range('1980-01-01',periods=110,freq='140D')})
    folds=m.outer_splits(d,5,981)
    all_eval=np.concatenate([j for _,j in folds])
    assert len(all_eval)==len(set(all_eval))==110
    assert set(all_eval)==set(range(110))
    assert all(not(set(tr)&set(te)) for tr,te in folds)


def test_default_five_outer_and_five_inner_actual_run(tmp_path):
    sources=source_data(tmp_path)
    a=sample_args(tmp_path,sources,tmp_path/'five_fold')
    a.quick=False
    a.outer_folds=5;a.inner_folds=5;a.second_folds=3
    a.rf_trees=2;a.rf_seeds=[163]
    a.hgb_iter=10;a.hgb_min_leaf=5
    a.min_review_train=5;a.min_second_train=3
    a.vocab=250;a.min_df=1;a.bootstrap=20
    m.run(a)
    result=verify(a.output)
    assert result['outer_folds']==5
    assert result['target_predictions']==168*4
    assert result['all_original_test_films_explicitly_included']
