import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from argparse import Namespace
from actor_trend_reference_significance_v01 import (
    film_master_reference, wls_slope, annual_hac, weighted_actor_slopes_stable,
    prepare_panel_arrays, actor_basic_tests, run,
)
from average_actor_slopes_5plus import actor_slopes_from_panel, cohort_and_stats


def synth():
    rng=np.random.default_rng(12)
    films=[]
    for yr in range(1985,2025):
        for j in range(3):
            films.append({'film_id':f'm_{yr}_{j}', 'imdb_id':f'm_{yr}_{j}',
                'release_year':yr,
                'critic_score':float(np.clip(82-.40*(yr-1985) + j*4+rng.normal(0,5),0,100)),
                'audience_score':float(np.clip(75-.22*(yr-1985)+j*3+rng.normal(0,6),0,100))})
    master=pd.DataFrame(films)
    rows=[]
    # Each actor has >=5 films over >= 2 years; intentionally share some films.
    for a in range(12):
        choices=np.linspace(0,len(master)-1,18).astype(int)
        choices=(choices + (a%4))%len(master)
        for k in choices:
            f=master.iloc[k]
            rows.append({'person_id':f'actor_{a:02d}','actor_name':f'Actor {a}',
                'film_key':f.film_id,'release_year':int(f.release_year),
                'decimal_year':float(f.release_year)+0.5,
                'critic_score':f.critic_score,'audience_score':f.audience_score})
    return master,pd.DataFrame(rows)


def test_master_unique_reference_and_median():
    m,_=synth()
    _,y=film_master_reference(m)
    assert len(y)==40
    assert int(y.n_films.sum())==120
    assert not np.allclose(y.critic_mean,y.critic_median)
    assert y.critic_median.between(0,100).all()


def test_master_dupe_fails():
    m,_=synth()
    with pytest.raises(ValueError,match='duplicate'):
        film_master_reference(pd.concat([m,m.iloc[[0]]],ignore_index=True))


def test_weighted_linear_fitting_math():
    x=np.arange(1980,2020)
    y=80-.31*(x-1980)
    assert wls_slope(x,y,np.ones(len(x)))==pytest.approx(-3.1)
    assert annual_hac(x,y,np.ones(len(x)))['estimate_points_per_decade']==pytest.approx(-3.1)


def test_raw_actor_weighted_slopes_match_reference():
    m,p=synth();_,annual=film_master_reference(m)
    coh,_=cohort_and_stats(actor_slopes_from_panel(p),5)
    a=prepare_panel_arrays(p,set(coh.person_id),annual)
    for score in ('critic_score','audience_score'):
        got=weighted_actor_slopes_stable(a,np.ones(a['n_rows']),score)
        assert sorted(got)==pytest.approx(sorted(coh[f'{score}_slope_per_decade'].to_numpy()))
        centered=weighted_actor_slopes_stable(a,np.ones(a['n_rows']),score,'own_year_mean')
        assert np.isfinite(centered).all()


def test_actor_basic_t_sign_consistency():
    m,p=synth();coh,_=cohort_and_stats(actor_slopes_from_panel(p),5)
    t=actor_basic_tests(coh,'critic_score')
    assert t['n_actors']==12 and 0<=t['naive_independent_actor_t_one_sided_p']<=1
    assert 0<=t['naive_independent_actor_sign_one_sided_p']<=1


def test_end_to_end_with_panel(tmp_path):
    m,p=synth();repo=tmp_path/'repo';repo.mkdir()
    m.to_csv(repo/'master.csv',index=False);p.to_csv(repo/'panel.csv',index=False)
    args=Namespace(repo_root=str(repo),source='panel',master='master.csv',bridge=None,
        panel='panel.csv',summary=None,output_dir='out',min_films=5,
        bootstrap_reps=100,seed=17,hac_lags=2)
    result=run(args)
    assert result['status']=='PASS_COMPLETE'
    assert result['actor_cohort_n']==12
    assert len(result['dependence_aware_shared_film_and_year_bootstrap']['bootstrap'])==2
    for name in ('01_critic_overlay_actor_vs_annual_critic_mean_median.png',
        '02_audience_overlay_actor_vs_annual_critic_mean_median.png',
        '03_actual_annual_critic_mean_median.png',
        '04_actor_slope_distribution.png',
        'shared_film_and_year_multiplier_replicates.csv',
        'annual_critic_reference.csv','analysis_summary.json'):
        assert (repo/'out'/name).is_file(),name


def test_partial_summary_only(tmp_path):
    m,p=synth();repo=tmp_path/'repo';repo.mkdir()
    m.to_csv(repo/'master.csv',index=False)
    sums=actor_slopes_from_panel(p)
    sums.to_csv(repo/'summary.csv',index=False)
    args=Namespace(repo_root=str(repo),source='summary',master='master.csv',bridge=None,
        panel=None,summary='summary.csv',output_dir='out',min_films=5,
        bootstrap_reps=100,seed=17,hac_lags=2)
    res=run(args)
    assert res['status'].startswith('PARTIAL_ONLY')
    assert res['dependence_aware_shared_film_and_year_bootstrap'] is None

def test_annual_mean_trend_equivalent_to_film_ols():
    m,_=synth();_,yr=film_master_reference(m)
    a=wls_slope(yr.release_year.to_numpy(),yr.critic_mean.to_numpy(),yr.n_films.to_numpy())
    b=wls_slope(m.release_year.to_numpy(),m.critic_score.to_numpy())
    assert a==pytest.approx(b,abs=1e-10)


def test_multiplier_shared_film_weight_is_reused_across_cast():
    m,p=synth();_,yr=film_master_reference(m)
    c,_=cohort_and_stats(actor_slopes_from_panel(p),5)
    a=prepare_panel_arrays(p,set(c.person_id),yr)
    # At least one film shared by multiple actors: one film code per title.
    assert len(a['film_keys'])<len(p)
    factors=np.arange(1,a['n_films']+1,dtype=float)
    weights=factors[a['film_codes']]
    for f in range(a['n_films']):
        assert np.unique(weights[a['film_codes']==f]).size==1
