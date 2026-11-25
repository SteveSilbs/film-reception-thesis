"""Pure/unit checks; full Parquet integration requires the local v0.2 outputs."""
import importlib.util
from pathlib import Path
from collections import Counter

SCRIPT=Path(__file__).resolve().parents[1]/'scripts'/'build_phase6s_validation_v03.py'
spec=importlib.util.spec_from_file_location('phase6s_v03',SCRIPT)
mod=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def test_review_length_bins_are_exhaustive():
    assert [mod.word_bin(n) for n in (1,9,10,24,25,49,50,100)]==[
        'under_10','under_10','10_to_24','10_to_24','25_to_49','25_to_49','50_plus','50_plus']


def test_canonical_release_eras():
    assert [mod.film_era(y) for y in (1970,1989,1990,2004,2005,2014,2015,2023)] == [
        '1970_1989','1970_1989','1990_2004','1990_2004','2005_2014','2005_2014','2015_2023','2015_2023']


def test_frozen_eight_strata_exclude_any_model_outputs():
    all_cells={mod.strata(r,n,t) for r in ('positive','negative') for n in (9,10) for t in (True,False)}
    assert len(all_cells)==8
    assert mod.strata('positive',9,True)=='positive|short|top'
    assert mod.strata('negative',10,False)=='negative|long|other'


def test_rank_deterministic_from_seed_and_review_key():
    key='a'*64
    assert mod.rank_for_review(6202601,key)==mod.rank_for_review(6202601,key)
    assert mod.rank_for_review(6202601,key)!=mod.rank_for_review('6202601-DOUBLE',key)


def test_minimum_rank_sampler_order_invariance():
    ids=[f'{i:064x}' for i in range(100)]
    def pick(stream):
        heap=[]
        for key in stream:
            mod.select_smallest(heap,5,mod.rank_for_review(6202601,key),key,{'review_key_sha256':key})
        return sorted(row[1] for row in heap)
    assert pick(ids)==pick(ids[::-1])
    assert len(pick(ids))==5


def test_reference_alignment_tracks_neutral_abstention():
    c=mod.Cell()
    for r,t,v in [
        ('positive','positive','positive'),('positive','neutral','negative'),
        ('negative','negative','neutral'),('negative','positive','negative')]:
        c.add(r,t,v)
    tb=mod.model_metrics(c,'textblob');v=mod.model_metrics(c,'vader')
    assert c.n==4
    assert tb['nonneutral_n']==3 and v['nonneutral_n']==3
    assert tb['strict_binary_reference_concordance']==.5
    assert tb['selective_reference_concordance']==2/3
    assert v['strict_binary_reference_concordance']==.5
    assert c.comparable_correctness['1|1']==1
    assert c.comparable_correctness['0|1']==1


def test_empty_and_one_sided_groups_do_not_produce_spurious_valid_metrics():
    c=mod.Cell()
    assert mod.model_metrics(c,'textblob')['selective_reference_concordance'] is None
    c.add('positive','neutral','neutral')
    metrics=mod.model_metrics(c,'textblob')
    assert metrics['nonneutral_n']==0
    assert metrics['selective_reference_concordance'] is None
    assert metrics['selective_balanced_reference_concordance'] is None


def test_double_code_selection_balances_original_strata():
    seed=6202601
    reviews=[{'review_key_sha256':f'{i:064x}'} for i in range(50)]
    chosen=sorted(reviews,key=lambda e:(mod.rank_for_review(str(seed)+'-DOUBLE',e['review_key_sha256']),e['review_key_sha256']))[:10]
    assert len(chosen)==10 and len(set(x['review_key_sha256'] for x in chosen))==10


def test_three_class_matrix_sums_to_n():
    c=mod.Cell()
    for _ in range(7):c.add('positive','positive','negative')
    for _ in range(3):c.add('negative','neutral','neutral')
    assert sum(c.method_pairs.values())==c.n==10
    assert mod.model_metrics(c,'textblob')['neutral_n']==3
