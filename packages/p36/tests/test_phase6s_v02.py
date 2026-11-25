import argparse
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_phase6s_correlations_v02 import (prepare, correlations, paired_bootstrap,
                                               label_genres, bin_summary)


def opts(**kw):
    values = {"textblob_column": None, "vader_column": None,
              "review_count_column": None, "year_column": None,"genre_column": None}
    values.update(kw)
    return argparse.Namespace(**values)


class Phase6STests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        n=350
        score=np.clip(rng.normal(55,21,n),0,100)
        tb=np.clip((score-50)/130+rng.normal(0,.13,n),-1,1)
        vd=np.clip((score-50)/190+rng.normal(0,.29,n),-1,1)
        cls.master=pd.DataFrame({"film_id":list(map(str,range(n))),
                                 "critic_score":score,"release_year":rng.integers(1970,2024,n),
                                 "primary_genre":["Drama"]*n})
        cls.sentiment=pd.DataFrame({"film_id":list(map(str,range(n))),
                                    "textblob_polarity":tb,"vader_compound":vd,
                                    "n_reviews":rng.integers(1,35,n)})

    def test_merge_parity(self):
        data,a=prepare(self.master,self.sentiment,opts())
        self.assertEqual(len(data),350)
        self.assertEqual(a["film_ids_intersection"],350)
        self.assertEqual(a["review_count_source_column"],"n_reviews")

    def test_strict_common_sample(self):
        s=self.sentiment.copy()
        s.loc[0,"textblob_polarity"]=np.nan
        s.loc[1,"vader_compound"]=np.nan
        data,a=prepare(self.master,s,opts())
        self.assertEqual(len(data),348)
        self.assertEqual(a["paired_textblob_films"],349)
        self.assertEqual(a["paired_vader_films"],349)

    def test_duplicate_id_fails(self):
        dup=pd.concat([self.sentiment,self.sentiment.iloc[[0]]],ignore_index=True)
        with self.assertRaisesRegex(ValueError,"repeated film_id"):
            prepare(self.master,dup,opts())

    def test_out_of_range_fails(self):
        s=self.sentiment.copy(); s.loc[4,"vader_compound"]=2.2
        with self.assertRaisesRegex(ValueError,"outside"):
            prepare(self.master,s,opts())

    def test_bootstrap_positive_advantage(self):
        data,a=prepare(self.master,self.sentiment,opts())
        corr=correlations(data)
        self.assertGreater(corr["delta_r"],0)
        result,draws=paired_bootstrap(data,500,5306)
        self.assertEqual(draws.shape,(500,3))
        self.assertLess(result["delta_r_ci_low"],corr["delta_r"])
        self.assertGreater(result["delta_r_ci_high"],corr["delta_r"])

    def test_identical_input_delta_zero(self):
        s=self.sentiment.copy(); s["vader_compound"]=s["textblob_polarity"]
        data,a=prepare(self.master,s,opts())
        result,draws=paired_bootstrap(data,200,42)
        self.assertTrue(np.allclose(draws[:,2],0,atol=1e-12))
        self.assertAlmostEqual(result["delta_r_ci_low"],0,places=12)

    def test_bootstrap_reproducible(self):
        data,a=prepare(self.master,self.sentiment,opts())
        _,a1=paired_bootstrap(data,150,123)
        _,a2=paired_bootstrap(data,150,123)
        np.testing.assert_array_equal(a1,a2)

    def test_genre_parse(self):
        self.assertEqual(label_genres('Drama|Comedy'),['Drama','Comedy'])
        self.assertEqual(label_genres('["Action", "Thriller"]'),['Action','Thriller'])
        self.assertEqual(label_genres(None),[])

    def test_bin_summary(self):
        data,_=prepare(self.master,self.sentiment,opts())
        self.assertEqual(int(bin_summary(data,'textblob')['n'].sum()),len(data))


if __name__=='__main__': unittest.main()
