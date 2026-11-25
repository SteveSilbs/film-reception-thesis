import unittest
import numpy as np
import pandas as pd
from build_critic_review_corpus_v01 import rt_slug, standard_title, prepare_stefano_movies,year_of
from pathlib import Path
from tempfile import TemporaryDirectory

class MatchingCoreTest(unittest.TestCase):
    def test_slug_and_titles(self):
        self.assertEqual(rt_slug("https://www.rottentomatoes.com/m/The-Movie/"),"the-movie")
        self.assertEqual(rt_slug("m/0814255"),"0814255")
        self.assertEqual(rt_slug("m/0814255/subpage"),"")
        self.assertEqual(standard_title("Amélie: The Movie"),"amelie the movie")
        self.assertEqual(year_of("2020-10-31"),2020)

    def test_no_title_only_auto_join(self):
        master = pd.DataFrame([{"film_id":"example_a", "title":"A Movie", "release_year":2001},
                               {"film_id":"example_b", "title":"A Different Film", "release_year":2002}])
        old = pd.DataFrame([{"rotten_tomatoes_link":"m/example_a", "movie_title":"A Movie", "original_release_date":"2001-05-02"},
                            {"rotten_tomatoes_link":"m/old_id", "movie_title":"A Different Film", "original_release_date":"2002-04-03"},
                            {"rotten_tomatoes_link":"m/example_b", "movie_title":"Wrong Film", "original_release_date":"2002-04-03"}])
        with TemporaryDirectory() as d:
            p=Path(d)/"old.csv"; old.to_csv(p,index=False)
            crosswalk,audit=prepare_stefano_movies(p,master)
        self.assertEqual(crosswalk,{"example_a":"example_a"})
        self.assertEqual(audit.match_status.tolist(),[
            "AUTO_EXACT_RT_SLUG_AND_TITLE", "MANUAL_REVIEW_EXACT_TITLE_YEAR", "HOLD_SLUG_TITLE_CONFLICT"])

    def test_missing_years_do_not_crash_or_auto_join_by_title(self):
        # Both None and pandas NaN arise in real Stefano original_release_date.
        master = pd.DataFrame([
            {"film_id":"same_id", "title":"Exact Match", "release_year":2001},
            {"film_id":"missing_canonical_year", "title":"No Canonical Year", "release_year":np.nan},
            {"film_id":"title_match", "title":"Potential Candidate", "release_year":2004},
        ])
        old = pd.DataFrame([
            {"rotten_tomatoes_link":"m/same_id", "movie_title":"Exact Match", "original_release_date":""},
            {"rotten_tomatoes_link":"m/missing_canonical_year", "movie_title":"No Canonical Year", "original_release_date":"2002-01-04"},
            {"rotten_tomatoes_link":"m/other_slug", "movie_title":"Potential Candidate", "original_release_date":""},
            {"rotten_tomatoes_link":"m/other_slug2", "movie_title":"Potential Candidate", "original_release_date":"2004-09-21"},
            {"rotten_tomatoes_link":"m/unrelated", "movie_title":"Unknown", "original_release_date":np.nan},
        ])
        with TemporaryDirectory() as d:
            p=Path(d)/"old.csv"; old.to_csv(p,index=False)
            crosswalk,audit=prepare_stefano_movies(p,master)
        self.assertEqual(crosswalk,{"same_id":"same_id", "missing_canonical_year":"missing_canonical_year"})
        self.assertEqual(audit.match_status.tolist(),[
            "AUTO_EXACT_RT_SLUG_AND_TITLE", "AUTO_EXACT_RT_SLUG_AND_TITLE",
            "UNMATCHED", "MANUAL_REVIEW_EXACT_TITLE_YEAR", "UNMATCHED"
        ])
        self.assertTrue(pd.isna(audit.loc[0,"year_diff_old_minus_canonical"]))
        self.assertTrue(pd.isna(audit.loc[1,"year_diff_old_minus_canonical"]))
        self.assertTrue(pd.isna(audit.loc[0,"stefano_year"]))
        self.assertEqual(audit.loc[3,"stefano_year"],2004)

if __name__=="__main__":unittest.main()
