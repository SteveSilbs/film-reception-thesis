from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import metadata_review_stacking_v01 as m
from verify_metadata_review_stacking_v01 import verify


def synthetic(tmp_path):
    """Full small data with intentionally WRONG master split and exact review-ID dupes."""
    records=[];splits=[];revs=[]
    i=0
    for year in range(1970,2022):
        for k in range(3):
            i+=1
            fid=f'rt_film_{i:04d}'
            sentiment=((year*7+k*11)%5)-2
            critic=float(np.clip(55+sentiment*8+(i%7-3)*2,1,99))
            audience=float(np.clip(56+sentiment*7+(i%5-2)*4,1,99))
            d={f:float((i*(j+3))%19) for j,f in enumerate(m.ALL_63) if f not in m.CATEGORICAL}
            d.update({f:'A' if i%2 else 'B' for f in m.CATEGORICAL})
            d.update({'film_id':fid,'release_date_theaters':f'{year}-06-{(k+1):02d}',
                      'critic_score':critic,'audience_score':audience,
                      # Deliberately wrong split; official split file must win.
                      'split':'test'})
            records.append(d)
            split='train' if year<=2014 else ('validation' if year<=2018 else 'test')
            splits.append({'film_id':fid,'split':split})
            vocab='fantastic moving engaging wonderful' if sentiment>0 else ('bad dull boring awful' if sentiment<0 else 'normal adequate')
            for j in range(6):
                revs.append({'id':fid,'reviewId':f'{fid}_{j}','reviewText':f'{vocab} movie film {j%3} {year}'})
            if i==1:
                revs.append(dict(revs[-1])) # identical duplicate review ID is safe
    master=tmp_path/'master.csv';split=tmp_path/'splits.csv';reviews=tmp_path/'reviews.csv'
    pd.DataFrame(records).to_csv(master,index=False)
    pd.DataFrame(splits).to_csv(split,index=False)
    pd.DataFrame(revs).to_csv(reviews,index=False)
    return master,split,reviews


def args(tmp_path,src,output):
    ma,sp,re=src
    a=m.parse_args(['--repo',str(tmp_path),'--master',str(ma),'--splits',str(sp),
                    '--reviews',str(re),'--output',str(output),
                    '--quick','--rf-seeds','163','--rf-trees','5','--bootstrap','20',
                    '--quick-per-year','3'])
    return a


def test_guardrail_uses_past_only():
    def sample(yy):
        return pd.DataFrame({'actual':yy,'pred_metadata':np.zeros(len(yy)),
                'pred_review':yy,'fold':['inner_1_1985_1989']*len(yy),
                'film_id':[str(i) for i in range(len(yy))],
                'release_date_theaters':pd.Timestamp('1988-01-01')})
    o=sample(np.arange(10,dtype=float))
    weight,_=m.convex_fit(o)
    assert weight==1
    inter=m.stack_fit(o)
    assert np.isfinite(inter['intercept'])


def test_end_to_end_independent_verifier(tmp_path):
    sources=synthetic(tmp_path)
    output=tmp_path/'output'
    a=args(tmp_path,sources,output)
    m.run(a)
    status=verify(output)
    assert status['status']=='PASS_INDEPENDENT_FOUR_TARGET_STACKING_AUDIT'
    summary=json.loads((output/'analysis_summary.json').read_text())
    assert summary['quick_smoke_test']
    assert summary['coverage']['official_final_test_EXCLUDED']==9
    assert set(summary['targets'])==set(m.TARGETS)
    original=pd.read_csv(output/'paired_predictions.csv')
    assert not original.split.eq('test').any()
    assert set(original.target)==set(m.TARGETS)
    assert set(original.fold)=={'BT3','PHASE1C_VALIDATION_EXPOSED'}
    # Previous predictions resume instead of repeating expensive forest fits.
    m.run(a)
    assert verify(output)['status']=='PASS_INDEPENDENT_FOUR_TARGET_STACKING_AUDIT'
    # Tampering with an output prediction must make the independent verifier fail.
    original.loc[0,'pred_selected']+=4
    original.to_csv(output/'paired_predictions.csv',index=False)
    with pytest.raises(AssertionError):verify(output)


def test_official_assignment_over_master_column(tmp_path):
    src=synthetic(tmp_path)
    d,s,audit=m.read_development(src[0],src[1])
    assert len(d)==(2019-1970)*3
    assert set(d.split)=={'train','validation'}
    assert audit['official_final_test_EXCLUDED']==9
    assert d.loc[d.split=='train','release_date_theaters'].dt.year.max()==2014


def test_split_overlap_and_chronology_rejected(tmp_path):
    src=synthetic(tmp_path)
    d,_,_=m.read_development(src[0],src[1])
    t=d[d.release_date_theaters.dt.year<=1999]
    e=d[d.release_date_theaters.dt.year.between(2000,2004)]
    m.validate_chronology(t,e,'BT2')
    with pytest.raises(ValueError,match='CHRONOLOGY'):
        m.validate_chronology(e,t,'BT2')
    with pytest.raises(ValueError,match='overlap'):
        m.validate_chronology(t,t,'BT2')


def test_run_signature_rejects_changed_inputs(tmp_path):
    src=synthetic(tmp_path)
    output=tmp_path/'output'
    a=args(tmp_path,src,output)
    m.run(a)
    # Invalidating archive hash must reject stale cached model fits.
    with open(src[2],'a',encoding='utf8') as f:
        f.write('modified,not_a_review,a different review\n')
    with pytest.raises(ValueError,match='signature'):
        m.run(a)


def test_multifold_historical_and_validation_comparisons(tmp_path):
    src=synthetic(tmp_path)
    a=args(tmp_path,src,tmp_path/'full_test')
    a.quick=False
    a.rf_trees=4
    a.rf_seeds=[163]
    a.hgb_iter=12
    a.hgb_min_leaf=5
    a.vocab=400
    a.min_df=1
    a.min_inner_train=15
    a.min_inner_eval=5
    a.bootstrap=20
    m.run(a)
    results=verify(a.output)
    assert results['fold_target_models_checked']==20
    meta=pd.read_csv(Path(a.output)/'metrics.csv')
    assert len(meta)==2*4*len(m.MODELS)
    js=json.loads((Path(a.output)/'fold_summaries.json').read_text())
    assert any(x['metadata_spec'].get('algorithm')=='EXPLORATORY_RF_absolute_gap' for x in js['folds'])
    assert all(x['train_films']>x['eval_films'] for x in js['folds'])


def test_review_conflicting_duplicate_id_fatal(tmp_path):
    ma,sp,re=synthetic(tmp_path)
    z=pd.read_csv(re)
    bad=z.iloc[0].copy()
    bad['reviewText']='new and conflicting film criticism'
    z=pd.concat([z,pd.DataFrame([bad])],ignore_index=True)
    z.to_csv(re,index=False)
    with pytest.raises(ValueError,match='Conflicting duplicate reviewId'):
        m.build_review_corpus(ma,sp,re,tmp_path)
