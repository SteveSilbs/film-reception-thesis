import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'audit_phase6s_predictive_cohort_v051.py'
spec = importlib.util.spec_from_file_location('audit_v051', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_id_normalization():
    x, d = module.cleaned_ids([' a ','b'], 'fixture')
    assert x == ['a','b'] and d == 0


def test_duplicate_film_ids_stop():
    with pytest.raises(ValueError, match='duplicated'):
        module.cleaned_ids(['f1','f1'], 'fixture')


def test_missing_film_ids_stop():
    with pytest.raises(ValueError, match='null'):
        module.cleaned_ids(['f1',None], 'fixture')


def test_comparison_match_and_missing_reviews():
    r=module.compare_sets(['a','b','c'],['a','b','c'],['a','b','c'],['a','a','b'],['a','b','c'])
    assert r['canonical_equals_predictive'] and r['n_predictive_films_without_text']==1
    assert r['n_reviews_distinct_film_ids']==2


def test_comparison_subset_reports_nonpredictive():
    r=module.compare_sets(['a','b','c'],['a','b','c'],['a','b','c'],['a','b','b'],['a','b'])
    assert not r['canonical_equals_predictive'] and r['n_canonical_not_predictive']==1
    assert r['n_reviews_not_predictive_unique_films']==0


def test_comparison_extra_predictive_id_not_silent():
    r=module.compare_sets(['a','b'],['a','b'],['a','b'],['a'],['a','b','x'])
    assert not r['predictive_within_canonical'] and r['n_predictive_not_canonical']==1


def fixture_repo(tmp_path, pred=('a','b','c')):
    d=tmp_path/'data'/'processed'; d.mkdir(parents=True)
    def save(name, ids):
        path=d/(name+'.csv')
        pd.DataFrame({'film_id': ids, 'review_count': [sum(1 for y in ['a','a','b','c'] if y==i) for i in ids]}).to_csv(path,index=False)
        return str(path.relative_to(tmp_path))
    master=save('master',['a','b','c']); films=save('films',['a','b','c']); frame=save('frame',['a','b','c'])
    reviews=save('reviews',['a','a','b','c']); predictive=save('pred',list(pred))
    return SimpleNamespace(root=str(tmp_path), predictive=[predictive], predictive_id_column='film_id',
                           canonical_master=master, v02_films=films,v02_reviews=reviews,v04_frame=frame,
                           export_matched=False,allow_split_overlap=False,allow_other_canonical_size=True)


def test_run_exact_same_film_ids(tmp_path):
    args=fixture_repo(tmp_path)
    assert module.run(args)==0
    j=json.loads(next((tmp_path/'reports'/'phase6s'/'v051_predictive_alignment').glob('audit_*.json')).read_text())
    assert j['status']=='PASS_EXACT_PREDICTIVE_ID_PARITY'
    assert j['counts']['predictive_unique_films']==3


def test_run_subset_flags_need_refit(tmp_path):
    args=fixture_repo(tmp_path,pred=('a','c'))
    assert module.run(args)==0
    j=json.loads(next((tmp_path/'reports'/'phase6s'/'v051_predictive_alignment').glob('audit_*.json')).read_text())
    assert j['status']=='COHORT_SUBSET_REQUIRES_SEPARATE_REESTIMATION'
    assert j['comparison']['n_canonical_not_predictive']==1


def test_run_disallows_uncanonical_predictive(tmp_path):
    args=fixture_repo(tmp_path,pred=('a','x'))
    assert module.run(args)==2


def test_run_detects_duplicates_across_predictive_files(tmp_path):
    args=fixture_repo(tmp_path,pred=('a','b'))
    other=tmp_path/'data'/'processed'/'part2.csv'
    pd.DataFrame({'film_id':['a','c']}).to_csv(other,index=False)
    args.predictive.append(str(other.relative_to(tmp_path)))
    with pytest.raises(ValueError,match='repeated across'):
        module.run(args)


def test_digest_order_invariant():
    assert module.digest_ids(['f2','f1']) == module.digest_ids(['f1','f2'])


def test_read_csv_id_preserved(tmp_path):
    f=tmp_path/'cohort.csv'; f.write_text('film_id\n00123\n00057\n',encoding='utf-8')
    ids,_=module.source_ids(f,'film_id')
    assert ids==['00123','00057']


def test_review_count_mismatch_stops(tmp_path):
    args=fixture_repo(tmp_path)
    film_path=tmp_path/args.v02_films
    df=pd.read_csv(film_path,dtype={'film_id':'string'})
    df.loc[0,'review_count']=999
    df.to_csv(film_path,index=False)
    assert module.run(args)==2
    j=json.loads(next((tmp_path/'reports'/'phase6s'/'v051_predictive_alignment').glob('audit_*.json')).read_text())
    assert 'Review-level and film-level review counts do not reconcile' in j['errors']


def test_canonical_master_as_reference_is_not_model_proof(tmp_path):
    args=fixture_repo(tmp_path)
    args.predictive=[args.canonical_master]
    assert module.run(args)==0
    j=json.loads(next((tmp_path/'reports'/'phase6s'/'v051_predictive_alignment').glob('audit_*.json')).read_text())
    assert j['status']=='MASTER_SELF_COMPARISON_NOT_PREDICTIVE_PROOF'
    assert j['reference_warning']


def test_missing_prediction_key_is_not_implicitly_inferred(tmp_path):
    args=fixture_repo(tmp_path)
    args.predictive_id_column='imdb_id'
    with pytest.raises(ValueError):
        module.run(args)
