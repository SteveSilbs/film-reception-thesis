import csv
from pathlib import Path
import tempfile
import unittest
from run_chapter39_closeout_v01 import validate, run

class CloseoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.period=[]; self.bootstrap=[]
        for h,target,feature,base in [("D01","critic_score","genre_documentary",-33.681818),("G01","absolute_gap","release_year_per_decade",3.230346)]:
            for per,n,val in [("full_corpus",13180,base),("exclude_1970s",12533,base*.99),("exclude_2019_to_2023",11299,base*.8),("years_1980_to_2018",10652,base*.6)]:
                self.period.append(dict(hypothesis_id=h,period=per,target=target,feature=feature,n_films=n,design_rank=28,design_terms=28,status="FIT",q10_coef=0,q90_coef=val,q90_minus_q10=val,full_sample_delta=base,change_vs_full=val-base,same_direction_as_full=True))
            self.bootstrap.append(dict(hypothesis_id=h,target=target,feature=feature,observed_delta=base,bootstrap_se=1,ci95_percentile_low=base-2,ci95_percentile_high=base+2,ci97p5_bonferroni_low=base-3,ci97p5_bonferroni_high=base+3,p_centered_bootstrap=1/300,bootstrap_successes=299,post_selection_exploratory="True",p_holm_two_selected=2/300,holm_below_0p05="True",status="EXPLORATORY_POST_SELECTION",original_B=99,total_B=299))
    def csvfiles(self):
        paths=[]
        for name,rows in [("period.csv",self.period),("bootstrap.csv",self.bootstrap)]:
            p=self.root/name
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            paths.append(p)
        return paths
    def test_valid_grid(self): self.assertEqual(len(validate(self.period,self.bootstrap)),2)
    def test_invalid_missing_row(self):
        with self.assertRaisesRegex(ValueError,"8 period"):validate(self.period[1:],self.bootstrap)
    def test_invalid_duplicate(self):
        a=self.period[:];a[1]=dict(a[0]);
        with self.assertRaisesRegex(ValueError,"Duplicate"):validate(a,self.bootstrap)
    def test_invalid_rank(self):
        a=[dict(r) for r in self.period];a[0]['design_rank']=27
        with self.assertRaisesRegex(ValueError,"rank"):validate(a,self.bootstrap)
    def test_invalid_point_estimate(self):
        a=[dict(r) for r in self.bootstrap];a[0]['observed_delta']=0
        with self.assertRaisesRegex(ValueError,"disagree"):validate(self.period,a)
    def test_invalid_postselection(self):
        a=[dict(r) for r in self.bootstrap];a[1]['post_selection_exploratory']='False'
        with self.assertRaisesRegex(ValueError,"Post-selection"):validate(self.period,a)
    def test_change_and_direction(self):
        a=[dict(r) for r in self.period];a[3]['q90_coef']=-a[3]['q90_coef'];a[3]['q90_minus_q10']=-a[3]['q90_minus_q10'];a[3]['change_vs_full']=a[3]['q90_minus_q10']-a[3]['full_sample_delta']
        with self.assertRaisesRegex(ValueError,"Direction reversal"):validate(a,self.bootstrap)
    def test_end_to_end_and_overwrite_guard(self):
        pp,bb=self.csvfiles();out=self.root/'report'
        run(pp,bb,None,out)
        for name in ['chapter39_evidence_closeout.md','chapter39_summary.txt','chapter39_two_hypotheses.json','chapter39_figure_D01_period_sensitivity.png','chapter39_figure_G01_period_sensitivity.png','chapter39_source_manifest.json']:
            self.assertTrue((out/name).is_file(),name)
        with self.assertRaisesRegex(ValueError,"not empty"):run(pp,bb,None,out)
if __name__=='__main__':unittest.main()
