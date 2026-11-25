import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_phase3_3_reuse_phase5l_v01 import validate,profiles

def examples():
    master=pd.DataFrame(dict(film_id=['a','b','c','d'],critic_score=[30,40,50,60],audience_score=[50,60,20,80],release_year=[2000,2010,2020,2021],imdb_id=['tt1','tt2','tt3','tt4']))
    bridge=pd.DataFrame(dict(film_key=['tt1','tt2','tt3','tt4'],person_id=['n1','n1','n2','n2'],role=['actor','actor','writer','writer'],age_at_release=[25,35,57,60],release_year=[2000,2010,2020,2021],career_age_years=[0,10,20,21],critic_score=[30,40,50,60],audience_score=[50,60,20,80],score_gap=[20,20,-30,20],absolute_score_gap=[20,20,30,20]))
    return master,bridge

def test_correct_crosswalk_and_four_targets():
    a,b=examples();_,o,key,info=validate(a,b,.75)
    assert key=='imdb_id' and info['status'].startswith('READY')
    assert list(o.signed_gap_audience_minus_critic)==[20,20,-30,20]
    assert list(o.absolute_gap)==[20,20,30,20]
    assert len(profiles(o))>0

def test_mismatched_score_must_not_join():
    a,b=examples();b.loc[0,'critic_score']=99
    _,o,key,info=validate(a,b,.75)
    assert o is None and info['status'].startswith('STOP')

def test_duplicate_creator_film_role_rejected():
    a,b=examples();b=pd.concat([b,b.iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match='duplicate'):validate(a,b,.75)

def test_incorrect_gap_must_fail():
    a,b=examples();b.loc[0,'score_gap']=777
    with pytest.raises(ValueError,match='gap parity'):validate(a,b,.75)

def test_unknown_roles_rejected():
    a,b=examples();b.loc[0,'role']='producer'
    with pytest.raises(ValueError,match='role'):validate(a,b,.75)

def test_empty_crosswalk_stops():
    a,b=examples();b['film_key']=['wrong1','wrong2','wrong3','wrong4']
    _,o,key,info=validate(a,b,.75)
    assert o is None and info['status'].startswith('STOP')

def test_stage_boundaries():
    a,b=examples();_,o,_,_=validate(a,b,.75)
    assert list(o.age_stage.astype(str))==['young_lt35','mid_35_54','older_55plus','older_55plus']
    assert list(o.observed_career_stage.astype(str))==['early_0_9','middle_10_19','late_20plus','late_20plus']
