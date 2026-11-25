"""Run locally with python tests/TEST_PACKAGE.py. Does not need sklearn for data parsing tests."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner

class KitTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix='dmc_sw_'))
        (self.folder/'scripts').mkdir()
        (self.folder/'reports'/'chapter2').mkdir(parents=True)
    def tearDown(self):
        shutil.rmtree(self.folder)
    def test_find_and_core_selection(self):
        (self.folder/'scripts'/'build_chapter2_2_tfidf_v03.py').write_text('from sklearn.feature_extraction.text import TfidfVectorizer\n')
        (self.folder/'scripts'/'build_chapter2_2_models_v06.py').write_text('import pandas as pd\n')
        (self.folder/'scripts'/'build_chapter2_2_corpus_v02.py').write_text('print("hi")\n')
        inv=runner.find_scripts(self.folder)
        self.assertEqual(len(runner.choose_scripts(inv,'Core')),2)
    def test_csv_metrics(self):
        p=self.folder/'reports/chapter2'/'metrics.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['target','model','mae','r2']);w.writeheader();w.writerow({'target':'critic_score','model':'ridge','mae':22.5,'r2':0.05})
        self.assertEqual(len(runner.read_metrics(self.folder)),2)
    def test_long_csv_and_json_metrics(self):
        p=self.folder/'reports/chapter2'/'metrics.csv'
        p.write_text('metric,value,target\nmae,22.5,critic_score\n',encoding='utf8')
        q=self.folder/'reports/chapter2'/'metrics.json'
        q.write_text(json.dumps({'scores':[{'metric':'rmse','value':25.12,'target':'critic_score'}]}),encoding='utf8')
        self.assertEqual(len(runner.read_metrics(self.folder)),2)
    def test_reproduction_drift(self):
        a={('reports/metrics.csv','row=0|target=critic_score','mae'):22.5}
        b={('reports/metrics.csv','row=0|target=critic_score','mae'):23.5}
        p=runner.comparisons(a,b,'HISTORICAL_VS_RERUN_NONE')
        self.assertEqual(p[0]['verdict'],'DRIFT')
    def test_code_coverage_entries(self):
        logfile=self.folder/'logs/english/vectorizer_events.jsonl'
        logfile.parent.mkdir(parents=True)
        logfile.write_text(json.dumps({'mode':'english','script':'models.py','analyzer':'char_wb','type':'TfidfVectorizer','treatment':'ENGLISH_PRECHAR_FILTER'})+'\n')
        r=runner.aggregate_audit(self.folder)
        self.assertEqual(r[0]['script'],'models.py')

if __name__ == '__main__':
    unittest.main()
