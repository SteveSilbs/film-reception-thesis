import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from build_chapter3_1_corpus_audit_v01 import profile_data,describe_targets,group_profiles,genre_profiles,run

def mini(n=20):
    return pd.DataFrame({'film_id':[f'f{i}' for i in range(n)],'critic_score':np.arange(n)*4,'audience_score':np.arange(n)*3,'score_gap':-np.arange(n),'release_year':[1980+i%5 for i in range(n)],'mpa_rating_group':['PG','R']*(n//2),'genre_comedy':[1,0]*(n//2),'genre_count':[1]*n})

def test_targets_exact():
    p,checks=profile_data(mini(),expected_rows=20)
    assert (p['signed_gap_audience_minus_critic']==-np.arange(20)).all()
    assert (p['absolute_gap']==np.arange(20)).all()
    assert checks['score_gap']['inconsistent_rows']==0

def test_duplicate_id_rejected():
    d=mini(); d.loc[1,'film_id']='f0'
    with pytest.raises(ValueError,match='unique'):profile_data(d,expected_rows=20)

def test_gap_mismatch_rejected():
    d=mini(); d.loc[3,'score_gap']=999
    with pytest.raises(ValueError,match='disagrees'):profile_data(d,expected_rows=20)

def test_score_out_of_bounds_rejected():
    d=mini(); d.loc[3,'audience_score']=120
    with pytest.raises(ValueError,match='outside'):profile_data(d,expected_rows=20)

def test_stats_group_genre():
    d,_=profile_data(mini(),expected_rows=20)
    s=describe_targets(d,100,3)
    assert len(s)==4 and s.loc[s.target=='absolute_gap','mean'].iloc[0]==9.5
    assert len(group_profiles(d,'mpa_rating_group'))==8
    assert len(genre_profiles(d))==4

def test_end_to_end(monkeypatch):
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        data=root/'mini.parquet';data.write_bytes(b'synthetic fixture; read patched')
        monkeypatch.setattr(pd, 'read_parquet', lambda ignored: mini())
        run(data,root/'out',reps=100,expected=20)
        assert (root/'out'/'chapter3_1_summary.txt').exists()
        assert (root/'out'/'critic_vs_audience_hexbin.png').exists()
        assert (root/'out'/'target_descriptives.csv').exists()
