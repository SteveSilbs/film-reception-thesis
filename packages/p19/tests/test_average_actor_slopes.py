from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import average_actor_slopes_5plus as app


def make_panel():
    rows=[]
    for person,slope_c,slope_a in [('p1',2.,-1.),('p2',-4.,3.),('p3',10.,10.)]:
        for i in range(5 if person != 'p3' else 4):
            yr=2000+i
            rows.append({'person_id':person,'actor_name':person,'film_key':f'{person}_{i}',
                         'release_year':yr,'decimal_year':float(yr+.5),
                         'critic_score':50.+slope_c*i,'audience_score':45.+slope_a*i})
    return pd.DataFrame(rows)


def test_five_film_and_equal_actor_weighted_mean():
    panel=make_panel()
    slopes=app.actor_slopes_from_panel(panel)
    chosen, stats = app.cohort_and_stats(slopes)
    assert len(chosen)==2
    m={x['target']:x for x in stats}
    assert np.isclose(m['critic_score']['mean_slope_points_per_decade'], -10.)
    assert np.isclose(m['audience_score']['mean_slope_points_per_decade'], 10.)
    assert m['critic_score']['distinct_actor_film_credit_pairs']==10
    assert m['critic_score']['n_negative_slope']==1
    assert m['audience_score']['n_negative_slope']==1


def test_duplicate_credits_are_not_counted_twice():
    d=make_panel()
    dup=pd.concat([d,d.iloc[[0]]],ignore_index=True)
    slopes=app.actor_slopes_from_panel(dup)
    assert int(slopes.set_index('person_id').loc['p1','n_films'])==5
    chosen,_=app.cohort_and_stats(slopes)
    assert len(chosen)==2


def test_conflicting_duplicates_rejected():
    d=make_panel()
    bad=d.iloc[[0]].copy()
    bad['critic_score']+=1
    with pytest.raises(ValueError,match='conflict'):
        app.validate_panel(pd.concat([d,bad],ignore_index=True))


def test_no_slope_with_one_release_year():
    d=make_panel()
    d.loc[d.person_id=='p1','release_year']=2000
    d.loc[d.person_id=='p1','decimal_year']=2000.5
    slopes=app.actor_slopes_from_panel(d)
    with pytest.raises(ValueError, match='No actor has'):
        app.cohort_and_stats(slopes.query('person_id=="p1"'))


def test_summary_counts_minimum_two_calendar_years():
    d=app.actor_slopes_from_panel(make_panel())
    d.loc[d.person_id=='p1','n_distinct_release_years']=1
    chosen,_=app.cohort_and_stats(d)
    assert chosen.person_id.tolist()==['p2']


def test_end_to_end_summary_source(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    p=repo/'actors.csv'
    app.actor_slopes_from_panel(make_panel()).to_csv(p,index=False)
    out=repo/'reports'
    args=argparse.Namespace(repo_root=str(repo),source='summary',panel=None,master=None,bridge=None,
                            summary=str(p),min_films=5,output_dir=str(out))
    report=app.run(args)
    assert report['eligible_actor_profiles']==2
    for name in report['figure_files']:
        assert (out/name).stat().st_size>500
    assert len(pd.read_csv(out/'all_eligible_actor_individual_slopes.csv'))==2
    assert json.loads((out/'analysis_summary.json').read_text())['status'].startswith('PASS')


def test_end_to_end_panel_source(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    p=repo/'panel.csv.gz'
    make_panel().to_csv(p,index=False,compression='gzip')
    out=repo/'output'
    args=argparse.Namespace(repo_root=str(repo),source='panel',panel=str(p),master=None,bridge=None,
                            summary=None,min_films=5,output_dir=str(out))
    report=app.run(args)
    assert report['eligible_actor_profiles']==2
    assert report['source']['input_mode']=='panel'
    assert (out/'01_critic_mean_actor_ols_trend_5plus.png').exists()


def test_source_input_schema_rejection():
    d=make_panel().drop(columns=['person_id'])
    with pytest.raises(ValueError,match='missing columns'):
        app.validate_panel(d)


def test_invalid_threshold():
    with pytest.raises(ValueError,match='minimum of five'):
        app.cohort_and_stats(app.actor_slopes_from_panel(make_panel()),4)
