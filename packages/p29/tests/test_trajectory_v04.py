import sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import trajectory_statistical_audit_v04 as a
from career_v01_reference import build_panel, career_table
from trajectory_v02_reference import decorate_profiles, make_year_reference, apply_reference

class TestTrajectoryV04(unittest.TestCase):
    def test_mixture_monotonic_and_positive(self):
        draws=np.array([0.02,0.5,1.,4.])
        np.testing.assert_array_equal(a.positive_film_weights(draws,0),np.ones(4))
        np.testing.assert_allclose(a.positive_film_weights(draws,1),draws)
        np.testing.assert_allclose(a.positive_film_weights(draws,.25),.75+.25*draws)
        self.assertTrue((a.positive_film_weights(draws,.5)>0).all())

    def test_classification_boundary_inclusive(self):
        values=np.array([-2.,-1.,0.,1.,2.])
        self.assertEqual(a.classify_slopes(values,1)['down'],1)
        self.assertEqual(a.classify_slopes(values,1)['neutral'],3)
        self.assertEqual(a.classify_slopes(values,1)['up'],1)
        self.assertEqual(a.classify_slopes(values,0)['neutral'],1)

    def test_classification_pair(self):
        raw=np.array([-3.,2.,.25]);adj=np.array([-2.,-2.,.75])
        d=a.class_snapshot(raw,adj,1)
        self.assertEqual(d['n_negative_raw'],1)
        self.assertEqual(d['n_negative_centered'],2)
        self.assertEqual(d['n_neutral_centered'],1)
        self.assertAlmostEqual(d['delta_pct_negative'],100/3)

    def test_stratification_identity_and_common_support(self):
        ids=pd.Index([f'A{k}' for k in range(40)])
        p=pd.DataFrame({'person_id':ids,'first_release_year':[1978]*20+[1998]*20,
                        'n_films':[7]*40,'observed_span_calendar_years':[15]*40,
                        'n_distinct_release_years':[4]*40})
        m=a.build_metadata(ids,p)
        self.assertEqual(m.entry_group.value_counts().min(),20)
        baseline={}
        for score in a.MEASURES:
            baseline[score]={'raw_slopes':np.array([-2.]*10+[2.]*10+[-3.]*15+[3.]*5),
                             'centered_slopes':np.array([-1.]*10+[1.]*10+[-4.]*15+[4.]*5)}
        d, cells, matched =a.cohort_sensitivity(m,baseline,min_per_group=10)
        self.assertEqual(len(d),8)
        self.assertTrue(matched.status.eq('DESCRIPTIVE_COMMON_SUPPORT').all())
        row=matched[(matched.measure=='critic')&(matched.scale=='centered')].iloc[0]
        self.assertAlmostEqual(row.early_standardized_pct,50)
        self.assertAlmostEqual(row.later_standardized_pct,75)
        self.assertEqual(row.common_cells,1)

    def test_synthetic_end_to_end(self):
        films=[]; years=[1970,1980,1990,2000,2010]
        for j in range(40):
            year=years[j%5]
            films.append({'imdb_id':f'tt{j:07d}', 'film_id':f'film_{j}',
                          'release_year':year, 'release_date_theaters':f'{year}-06-{j%27+1:02d}',
                          'critic_score':float(22+j*7%75), 'audience_score':float(19+j*11%79),
                          'title':f'Film {j}'})
        master=pd.DataFrame(films)
        bridge=pd.DataFrame([{'person_id':f'nm{actor:04d}', 'person_name':f'Actor {actor}',
                              'role':'actor','film_key':f'tt{j:07d}'}
                             for actor in range(8) for j in range(40) if (j+actor)%3!=0])
        with tempfile.TemporaryDirectory() as td:
            r=Path(td); (r/'reports/phase5l').mkdir(parents=True)
            (r/'reports/chapter3/actor_trajectory_statistical_audit_v02').mkdir(parents=True)
            mpath=r/'synthetic_master.csv'
            mpath.parent.mkdir(parents=True,exist_ok=True)
            master.to_csv(mpath,index=False)
            bp=r/a.BRIDGE_REL; bridge.to_csv(bp,index=False,compression='gzip')
            panel,_=build_panel(master,bridge)
            ref=make_year_reference(master,2)
            profile=decorate_profiles(apply_reference(panel,ref),career_table(panel),2)
            profile.to_csv(r/a.PRIOR_REL,index=False)
            opts=SimpleNamespace(repo_root=str(r),master=str(mpath),bridge='' ,prior_actor_csv='',
                output=str(r/'audit_out'),reps=12,seed=43,min_common_cell=2,
                reestimate_all=False,skip_reestimation=False,allow_noncanonical_test=True)
            report=a.main(opts)
            self.assertEqual(report['n_actors'],8)
            self.assertTrue(report['fixed_cohort_in_all_replicates'])
            output=r/'audit_out'
            self.assertGreaterEqual(len(list(output.glob('*.png'))),4)
            replicates=pd.read_csv(output/'perturbation_replicates.csv')
            self.assertEqual(len(replicates),12*(4*2*2+2*2*2))
            self.assertTrue(replicates.n_actors.eq(8).all())
            self.assertTrue((pd.read_csv(output/'film_weight_diagnostics.csv').min_positive_film_weight>0).all())
            self.assertEqual(len(pd.read_csv(output/'neutral_band_baseline.csv')),4)

if __name__=='__main__': unittest.main()
