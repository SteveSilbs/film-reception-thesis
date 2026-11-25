"""Runnable without the thesis raw corpus; confirms the code wiring/comparator."""
import csv
import json
import sys
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_experiments as runner
import compare_results as compare

class TestSourceAndComparison(unittest.TestCase):
    def test_registry_source_files_exist_and_have_exact_one_none_in_entry(self):
        for name in runner.PACKAGES:
            self.assertTrue(runner.validate_source_entry(ROOT,name).is_dir())

    def test_only_expected_word_vectorizer_changes(self):
        with tempfile.TemporaryDirectory() as t:
            for exp in runner.PACKAGES:
                main0,d0=runner.prepare_variant(ROOT,Path(t),exp,'none')
                main1,d1=runner.prepare_variant(ROOT,Path(t),exp,'english')
                self.assertEqual([],d0)
                self.assertTrue(d1)
                self.assertIn('stop_words="english"',main1.read_text('utf-8-sig'))
                self.assertIn('stop_words=None',main0.read_text('utf-8-sig'))

    def test_stopword_change_acts_on_word_tokens(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts=['the interesting movie was not great','the movie has a happy ending','not really a happy film']
        zero=TfidfVectorizer(stop_words=None).fit(texts)
        english=TfidfVectorizer(stop_words='english').fit(texts)
        self.assertIn('not',zero.vocabulary_)
        self.assertNotIn('not',english.vocabulary_)
        self.assertIn('movie',english.vocabulary_)

    def test_rejects_unexpected_missing_vectorizer(self):
        with tempfile.TemporaryDirectory() as t:
            dst=Path(t)/'sources'/runner.PACKAGES['word_svd']['source']
            dst.mkdir(parents=True)
            (dst/runner.PACKAGES['word_svd']['entry']).write_text('print(1)',encoding='utf-8')
            with self.assertRaises(ValueError):runner.validate_source_entry(Path(t),'word_svd')

    def test_experiment_batch_structure(self):
        self.assertEqual(3,len(runner.select_experiments('1','')))
        self.assertEqual(3,len(runner.select_experiments('2','')))
        self.assertEqual(2,len(runner.select_experiments('3','')))
        self.assertEqual(8,len(runner.select_experiments('all','')))
        with self.assertRaises(ValueError):runner.select_experiments('1','full_data_stack')

    def test_exact_metric_join_with_sample_protection(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for arm,MAE,n in [('none',13.,100),('english',12.,100)]:
                path=root/arm
                path.mkdir()
                with (path/'matched_validation_metrics.csv').open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=['model','group','n','mae','rmse','r2'])
                    w.writeheader();w.writerow({'model':'review_excerpt_tfidf_ridge','group':'all_validation','n':n,'mae':MAE,'rmse':MAE+2,'r2':.2})
            rows,unmatched,_=compare.compare_pair('matched_plot_review',root/'none',root/'english')
            self.assertEqual(0,len(unmatched));self.assertEqual(3,len(rows))
            entry=next(x for x in rows if x['metric']=='mae')
            self.assertEqual('english',entry['better'])
            self.assertAlmostEqual(7.69231,entry['improvement_percent'],places=4)
            # If film population changes, comparison must NOT happen.
            p=root/'english'/'matched_validation_metrics.csv'
            s=p.read_text(encoding='utf-8').replace(',100,',',101,')
            p.write_text(s,encoding='utf-8')
            rows2,unmatched2,_=compare.compare_pair('matched_plot_review',root/'none',root/'english')
            self.assertFalse(rows2)
            self.assertGreater(len(unmatched2),0)

    def test_divisive_nested_metric_extractor(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'analysis_summary.json'
            p.write_text(json.dumps({'eligible_films':120,
                 'cv_performance':{'signed_gap':{'tfidf_ridge_oof':{'mae':12.,'rmse':15.,'r2':.2}}}}))
            rows,error=compare.read_metrics(Path(t),'divisive')
            self.assertEqual('',error)
            self.assertEqual('signed_gap',rows[0][0]['target'])
            self.assertEqual(12.,rows[0][1]['mae'])

    def test_aggregation_report(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for arm,mae in [('none',10.0),('english',9.0)]:
                p=root/'results'/'review_ablation'/arm
                p.mkdir(parents=True)
                (p/'_PAIR_RUN_COMPLETE.json').write_text('{}')
                with (p/'validation_metrics.csv').open('w',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=['condition','n','mae','r2'])
                    w.writeheader();w.writerow({'condition':'baseline_full','n':20,'mae':mae,'r2':.1})
            r=compare.compare_experiments(root,['review_ablation'])
            self.assertEqual('COMPARABLE',r[0]['status'])
            self.assertTrue((root/'COMPARE_ALL_EXPERIMENTS.html').exists())
            self.assertTrue((root/'results'/'review_ablation'/'MAE_COMPARISON.png').exists())

if __name__=='__main__':unittest.main()

class TestPairedBootstrap(unittest.TestCase):
    def test_film_id_alignment_and_ci_direction(self):
        from paired_film_checks import paired_film_improvements
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for arm in ('none','english'):
                path=root/arm;path.mkdir()
                with (path/'review_tfidf_validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=['film_id','critic_score','predicted_ridge_score'])
                    w.writeheader()
                    for i in range(25):
                        w.writerow({'film_id':f'film-{i:03}', 'critic_score':60+i/2,
                            'predicted_ridge_score':60+i/2+ (4 if arm=='none' else 2)})
            rows,warns=paired_film_improvements('review_ridge',root/'none',root/'english',B=100)
            self.assertFalse(warns)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['n_matched_film_predictions'],25)
            self.assertAlmostEqual(rows[0]['mean_paired_MAE_gain_positive_english'],2.0)
            self.assertAlmostEqual(rows[0]['paired_bootstrap_CI95_low'],2.0)
            # Change only the film ID to reject invalid pairing.
            p=root/'english'/'review_tfidf_validation_predictions.csv'
            p.write_text(p.read_text().replace('film-001','film-WRONG'))
            rows,warns=paired_film_improvements('review_ridge',root/'none',root/'english',B=100)
            self.assertEqual([],rows)
            self.assertTrue(warns)
