from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from actor_career_trajectories import build_panel, career_table, categorize, run, parse_args


def sample():
    # 10 films across a 20-year period, with two actors and a director row.
    films=[]; credits=[]
    for i in range(10):
        films.append({'imdb_id':f'tt{i:07d}', 'film_id':f'f{i}', 'title':f'Film {i}',
                      'release_year':2000+2*i, 'critic_score':10+7*i,
                      'audience_score':70-5*i,'release_date_us_preferred':f'{2000+2*i}-06-01'})
        credits.append({'person_id':'nm1','person_name':'Alpha Actor','role':'actor','film_key':f'tt{i:07d}'})
        if i % 2 == 0:
            credits.append({'person_id':'nm2','person_name':'Beta Actor','role':'actor','film_key':f'tt{i:07d}'})
        credits.append({'person_id':'dir1','person_name':'Not Actor','role':'director','film_key':f'tt{i:07d}'})
    credits.append(credits[0].copy())
    return pd.DataFrame(films), pd.DataFrame(credits)


def test_actor_filter_and_join():
    master, bridge = sample()
    panel,audit=build_panel(master,bridge)
    assert audit['join_column_master']=='imdb_id'
    assert audit['duplicate_actor_film_credit_rows_removed']==1
    assert panel.person_id.nunique()==2
    assert len(panel)==15
    assert 'dir1' not in set(panel.person_id)


def test_first_last_endpoints_and_slope():
    panel,_=build_panel(*sample())
    a=career_table(panel).set_index('person_id').loc['nm1']
    assert a.n_films==10 and a.first_critic_score==10 and a.last_critic_score==73
    assert a.critic_score_change_first_last==63
    assert a.audience_score_change_first_last == -45
    assert a.endpoint_eligible and a.slope_eligible and a.robust_career_eligible
    assert abs(a.critic_score_slope_per_decade-35) < .01
    assert abs(a.audience_score_slope_per_decade+25) < .01


def test_two_films_usable_endpoint_not_full_regression():
    master,bridge=sample()
    bridge=bridge[bridge.person_id!='nm2'].copy()
    p=bridge[bridge.person_id=='nm1'].iloc[:2].copy()
    p['person_id']='nm3'
    bridge=pd.concat([bridge,p],ignore_index=True)
    panel,_=build_panel(master,bridge)
    t=career_table(panel).set_index('person_id').loc['nm3']
    assert t.endpoint_eligible and not t.slope_eligible
    assert pd.notna(t.critic_score_slope_per_year) # algebraically defined; excluded from all-film plots


def test_same_year_excluded():
    master,bridge=sample()
    master.loc[master.imdb_id.isin(['tt0000000','tt0000001']),'release_year']=2000
    master.loc[master.imdb_id.eq('tt0000001'),'release_date_us_preferred']='2000-08-01'
    bridge=bridge[bridge.person_id=='nm1'].iloc[:2].copy()
    panel,_=build_panel(master,bridge)
    assert not career_table(panel).endpoint_eligible.iloc[0]


def test_category_threshold():
    s=pd.Series([-6,-5,-1,0,1,5,6])
    assert list(categorize(s,5))==['Down','Neutral','Neutral','Neutral','Neutral','Neutral','Up']
    assert list(categorize(s,0))==['Down','Down','Down','Neutral','Up','Up','Up']


def test_reject_misaligned_join():
    master,bridge=sample()
    bridge['film_key']='not-an-imdb-id'
    with pytest.raises(ValueError,match='Unsafe actor-film linkage'):
        build_panel(master,bridge)


def test_reject_score_out_of_range():
    master,bridge=sample()
    master.loc[0,'critic_score']=112
    with pytest.raises(ValueError,match='outside'):
        build_panel(master,bridge)


def test_end_to_end(tmp_path):
    master,bridge=sample()
    repo=tmp_path
    (repo/'data/processed').mkdir(parents=True)
    (repo/'reports/phase5l').mkdir(parents=True)
    master.to_csv(repo/'data/processed/master.csv',index=False)
    bridge.to_csv(repo/'reports/phase5l/bridge.csv.gz',index=False,compression='gzip')
    args=parse_args(['--repo-root',str(repo),'--master','data/processed/master.csv',
                     '--bridge','reports/phase5l/bridge.csv.gz','--example-actors','2'])
    result=run(args)
    out=repo/'reports/chapter3/actor_career_trajectories_v01'
    assert result['full_corpus_actor_profiles']==2
    assert result['robust_actors_n_ge_5_span_ge_10_calendar_years']==2
    assert len(list(out.glob('*.png')))>=7
    assert (out/'all_actors_first_last_and_ols_slopes.csv').exists()
    assert json.loads((out/'analysis_summary.json').read_text())['status'].startswith('COMPLETE')
