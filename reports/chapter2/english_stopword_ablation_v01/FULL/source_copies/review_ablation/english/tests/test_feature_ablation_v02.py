from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from review_feature_ablation_v02 import (
    MANUAL_EVALUATIVE,term_mask,cap_documents,paired_intervals,
    parse,execute,ALL_CONDITIONS
)
from matched_tfidf import get_args,compare
from verify_feature_ablation_v02 import verify


def fixture(tmp_path):
    repo=tmp_path/'repo'
    (repo/'data'/'processed').mkdir(parents=True)
    (repo/'data'/'raw').mkdir(parents=True)
    films=[];splits=[];plots=[];reviews=[]
    for i in range(80):
        fid=f'film_{i:03d}'
        part='train' if i<48 else ('validation' if i<64 else 'test')
        score=float([10,30,55,77,93][i%5])
        films.append({'film_id':fid,'critic_score':score,'audience_score':min(score+3,100),
                      'split':'test' if i%2 else 'train'}) # deliberately incorrect duplicate split
        splits.append({'film_id':fid,'split':part})
        # use all films, test text must never be assembled
        plots.append({'film_id':fid,'description_text':f'A {list(("forest","ocean","desert","mountain","village"))[i%5]} traveler journeys into a magical {list(("forest","ocean","desert","mountain","village"))[i%5]} town.'})
        for j in range((i%7)+5):
            reviews.append({'id':fid,'reviewId':f'R{i}_{j}',
                            'reviewText':('Wonderful brilliant great amazing storytelling. '
                             if score>=55 else 'Bad awful dull weak and disappointing movie. ')+
                             f'Final evaluation chapter {j} for this film.'})
    reviews.append(reviews[0].copy()) # identical duplicate
    paths={}
    for name,records in [('master',films),('splits',splits),('plots',plots),('reviews',reviews)]:
        parent=repo/'data'/('raw' if name=='reviews' else 'processed')
        path=parent/f'{name}.csv'
        pd.DataFrame(records).to_csv(path,index=False)
        paths[name]=path
    return repo,paths


def test_word_group_masks_remove_bigrams_including_evaluative():
    terms=np.array(['good','great film','documentary','movie','a bad','numeral 44','classic story'])
    mask=term_mask(terms,'without_manual_eval',MANUAL_EVALUATIVE,set())
    assert list(terms[~mask])==['good','great film','a bad','classic story']
    numbers=term_mask(terms,'without_numeric',MANUAL_EVALUATIVE,set())
    assert list(terms[~numbers])==['numeral 44']
    genre=term_mask(terms,'without_genre',MANUAL_EVALUATIVE,set())
    assert list(terms[~genre])==['documentary']


def test_cap_selection_nested_and_repeatable(tmp_path):
    repo,paths=fixture(tmp_path)
    import pandas as pd
    raw=pd.read_csv(paths['reviews']).drop_duplicates('reviewId')
    mapping={f'film_{i:03d}':f'film_{i:03d}' for i in range(80)}
    allids={'film_001','film_005'}
    counts=pd.DataFrame({'film_id':sorted(allids),
        'reviews_in_document':[int((raw.id==f).sum()) for f in sorted(allids)]})
    c1,a1=cap_documents(paths['reviews'],mapping,allids,counts,20261112)
    c2,a2=cap_documents(paths['reviews'],mapping,allids,counts,20261112)
    pd.testing.assert_frame_equal(c1,c2)
    assert a1['review_counts_identical_to_original_aggregator']
    assert all(c1.cap_5_n==5)


def test_bootstrap_delta_sign_interpretation():
    y=np.array([0.,10.,20.,30.,40.,50.])
    baseline=y+2
    worse=y+5
    tab=paired_intervals(y,baseline,{'without_eval':worse},B=50,seed=11)
    assert tab.delta_mae_vs_baseline.iloc[0]==3
    assert tab.percentile_2p5.iloc[0]==3
    assert tab.percentile_97p5.iloc[0]==3


def test_full_synthetic_experiment_prior_parity_and_verify(tmp_path):
    repo,path=fixture(tmp_path)
    prior=repo/'reports/chapter2/matched_review_vs_plot_tfidf_v01'
    prior.mkdir(parents=True,exist_ok=True)
    kwargs=['--repo-root',str(repo),'--master',str(path['master']),
        '--splits',str(path['splits']),'--plot-corpus',str(path['plots']),
        '--review-corpus',str(path['reviews'])]
    old=get_args(kwargs+['--output',str(prior),
        '--min-df','1','--max-features','300','--bootstrap-repetitions','35',
        '--randomization-repetitions','39'])
    compare(old)
    out=repo/'reports/chapter2/review_tfidf_feature_ablation_v02'
    args=parse(kwargs+['--output',str(out),'--min-df','1','--max-features','300',
        '--cv-folds','2','--bootstrap-repetitions','30'])
    with patch('review_feature_ablation_v02.get_vader_words',return_value={'great','bad','awful'}):
        execute(args)
    summary=json.loads((out/'analysis_summary.json').read_text())
    assert summary['status']=='PASS_COMPLETE'
    assert summary['baseline_parity_audit']['strict_baseline_reproduced']
    assert summary['matched_training_films']==48
    assert summary['matched_validation_films']==16
    assert summary['final_test_evaluated'] is False
    preds=pd.read_csv(out/'validation_predictions.csv')
    assert set(preds.columns).issuperset(ALL_CONDITIONS)
    assert len(preds)==16
    assert not set(preds.film_id).intersection({f'film_{i:03d}' for i in range(64,80)})
    ver=verify(repo,out)
    assert ver['status']=='PASS_INDEPENDENT_OUTPUT_AUDIT'
    assert len(list(out.glob('*.png')))==4
    # Even if last run read review IDs for test movies, no test text should be in scored films.
    assert summary['review_aggregation_audit']['test_review_text_excluded_before_assembly']>0
    tampered=preds.copy();tampered.loc[0,'cap_5']+=10
    tampered.to_csv(out/'validation_predictions.csv',index=False)
    with pytest.raises(ValueError,match='Metric-to-prediction reconciliation'):
        verify(repo,out)


def test_source_key_hard_failure(tmp_path):
    repo,path=fixture(tmp_path)
    frame=pd.read_csv(path['reviews']);frame['id']='completely_unmatched'
    frame.to_csv(path['reviews'],index=False)
    args=parse(['--repo-root',str(repo),'--master',str(path['master']),
        '--splits',str(path['splits']),'--plot-corpus',str(path['plots']),
        '--review-corpus',str(path['reviews']),'--output',str(tmp_path/'fail'),
        '--no-baseline-parity-check'])
    with patch('review_feature_ablation_v02.get_vader_words',return_value={'great'}):
        with pytest.raises(ValueError,match='LOW COVERAGE'):
            execute(args)
    summary=json.loads((tmp_path/'fail'/'analysis_summary.json').read_text())
    assert summary['status']=='FAILED_REQUIRES_CORRECTION'
    assert not (tmp_path/'fail'/'validation_predictions.csv').exists()

def test_quick_mode_has_separate_non_thesis_status(tmp_path):
    repo,path=fixture(tmp_path)
    output=tmp_path/'quick'
    args=parse(['--repo-root',str(repo),'--master',str(path['master']),
        '--splits',str(path['splits']),'--plot-corpus',str(path['plots']),
        '--review-corpus',str(path['reviews']), '--output',str(output),
        '--quick', '--cv-folds','2', '--bootstrap-repetitions','25'])
    with patch('review_feature_ablation_v02.get_vader_words',return_value={'good','bad','great'}):
        execute(args)
    summary=json.loads((output/'analysis_summary.json').read_text())
    assert summary['status']=='PASS_QUICK_NONTHESIS'
    assert summary['baseline_parity_audit']['baseline_parity_check_skipped']
    with pytest.raises(ValueError,match='cannot be accepted'):
        verify(repo,output)
    assert verify(repo,output,allow_quick=True)['status']=='PASS_INDEPENDENT_OUTPUT_AUDIT'
