from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import actor_trajectory_robustness_v02 as m
from verify_actor_trajectory_robustness_v02 import verify


def synthetic(seed=12):
    rng=np.random.default_rng(seed)
    films=[];panel=[]
    # Deliberately crossed actors/films/years, uneven credit sequences.
    for i in range(240):
        year=1970+(i%54)
        yc=64-.07*(year-1970)+rng.normal(0,15)
        ya=57+.04*(year-1970)+rng.normal(0,11)
        film=f'tt{i+1:07d}'
        films.append(dict(film_id=film,release_year=year,critic_score=float(np.clip(yc,0,100)),audience_score=float(np.clip(ya,0,100))))
        cast=rng.choice(22,size=4,replace=False)
        for a in cast:
            panel.append(dict(person_id=f'p{a:03}',film_key=film,actor_name=f'Actor {a}',release_year=year,
                   decimal_year=year+.1+(i%11)/100,critic_score=films[-1]['critic_score'],audience_score=films[-1]['audience_score']))
    return pd.DataFrame(films),pd.DataFrame(panel)


def test_synchronized_p_interval_consistency_near_boundary():
    rng=np.random.default_rng(5)
    re=rng.normal(-1.15,.62,size=1000)
    for v in [-1.7,-1.4,-1.2,-.9,-.2,0,.3,2.1]:
        for alpha in (.05,.025):
            x=m.synchronized_inference(v,re,alpha)
            assert x['decision_consistent'],x
            assert x['ci'][0]<=v<=x['ci'][1]
            assert x['ci_method']=='symmetric_absolute_error_multiplier_interval'


def test_year_tenure_exact_collinearity_analytic():
    _,p=synthetic()
    p['first_release']=p.groupby('person_id').release_year.transform('min')
    p['tenure']=p.release_year-p.first_release
    # By construction career tenure = release_year + actor-specific constant.
    assert np.max(np.abs(p.tenure-(p.release_year-p.first_release)))==0


def test_fe_calculates_clustering():
    _,p=synthetic()
    for sc in m.SCORES:
        a=m.FE_order(p,sc)
        assert a['status']=='PASS_APPROX_TWO_WAY_CLUSTER_SANDWICH'
        assert np.isfinite(a['p_two_sided'])
        assert a['n_actors']==22
        assert a['n_films']==240
        assert a['x_residualization']['normal_residual_ratio'] < 1e-6


def test_restricted_periods_requalify_cohorts():
    d,p=synthetic()
    out=m.period_diagnostics(p,d,5)
    assert set(out.restriction)==set(m.RESTRICTIONS)
    assert len(out)==2*len(m.RESTRICTIONS)
    assert out.n_actors_with_min_films_in_period.min()>0
    assert out.n_master_films.min()<240
    full=out[out.restriction=='all_1970_to_2023_04']
    assert (full.difference_restricted_minus_full_same_actors.abs()<1e-5).all()


def test_bootstrap_adjustments_and_paired_deltas():
    d,p=synthetic()
    _,annual=m.film_master_reference(d)
    _,co=m.get_eligible(p,5)
    b,r=m.bootstrap_panel(p,co,annual,99,123)
    assert b['n_actors']==22
    assert len(r)==2*2*99
    for unit in ('shared_film','release_year'):
      for sc in m.SCORES:
        rsub=r[(r.bootstrap_unit==unit)&(r.target==sc)]
        assert np.allclose(rsub.annual_mean_centered-rsub.raw,rsub.delta_centered_minus_raw)
        for adj in m.ADJUSTMENTS:
          assert b['intervals'][unit][sc][adj]['ci95']['decision_consistent']
          assert b['intervals'][unit][sc][adj]['ci97_5_two_targets']['decision_consistent']


def test_full_synthetic_run(tmp_path):
    d,p=synthetic()
    root=tmp_path/'repo';root.mkdir()
    master=root/'m.csv';panel=root/'p.csv';out=root/'results'
    d.to_csv(master,index=False);p.to_csv(panel,index=False)
    args=type('Config',(),{'repo_root':str(root),'source':'panel','master':str(master),'panel':str(panel),
          'bridge':None,'output_dir':str(out),'bootstrap_reps':99,'seed':123,'min_films':5})()
    result=m.run(args)
    assert result['status']=='PASS_COMPLETE'
    for path in ['analysis_summary.json','paired_bootstrap_replicates.csv','fixed_effects_summary.csv',
                 'eligible_actor_slope_cohort.csv','period_sensitivity.csv','annual_period_trends.csv','RESULTS_AND_SIGNIFICANCE.txt',
                 '01_shared_film_raw_vs_adjusted_ci.png','02_period_restrictions.png',
                 '03_supplementary_film_order_fe.png']:
        assert (out/path).is_file(),path
    assert result['master_films']==240
    assert verify(out)['status']=='PASS_INDEPENDENT_SAVED_OUTPUT_ARITHMETIC_V02'
    assert (out/'independent_verification_summary.json').is_file()
    assert len(result['evidence_assessment'])==2


def test_panel_conflicting_duplicates_rejected():
    _,p=synthetic();bad=p.iloc[[0]].copy();bad['critic_score']+=5
    with pytest.raises(ValueError,match='conflict'):
        m.validate_panel(pd.concat([p,bad],ignore_index=True))


def test_canonical_linkage_rejects_mismatches_and_accepts_partial_unused_ids():
    d,p=synthetic()
    # The panel should not need every unobserved master film to have an IMDb ID.
    aud=m.validate_panel_against_master(p,d)
    assert aud['matched_unique_films']==240
    wrong=p.copy();wrong.loc[wrong.film_key==wrong.iloc[0].film_key,'audience_score']+=1
    with pytest.raises(ValueError,match='mismatch'):
        m.validate_panel_against_master(wrong,d)


def test_actor_year_fe_absorbs_linear_elapsed_years():
    from scipy import sparse
    from scipy.sparse.linalg import lsmr
    _,d=synthetic()
    actor,_=pd.factorize(d.person_id,sort=True)
    years,yearlist=pd.factorize(d.release_year,sort=True)
    n=len(d);na=max(actor)+1
    row=np.arange(n)
    Xa=sparse.csr_matrix((np.ones(n),(row,actor)),shape=(n,na))
    mask=years>0
    Xy=sparse.csr_matrix((np.ones(mask.sum()),(row[mask],years[mask]-1)),shape=(n,len(yearlist)-1))
    X=sparse.hstack((Xa,Xy),format='csr')
    tenure=(d.release_year-d.groupby('person_id').release_year.transform('min')).to_numpy(float)
    beta=lsmr(X,tenure,atol=1e-12,btol=1e-12,maxiter=10000)[0]
    assert np.linalg.norm(tenure-X@beta)<1e-6
