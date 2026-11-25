from __future__ import annotations
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cross_corpus_analysis as c


def make_data(tmp_path:Path):
    repo=tmp_path/'repo';repo.mkdir()
    raw=(repo/'data/raw');raw.mkdir(parents=True)
    processed=(repo/'data/processed');processed.mkdir()
    years=np.arange(1980,2010)
    master=pd.DataFrame({'film_id':[f'f{i:02}' for i in range(30)],
                         'rt_movie_id':[f'rt_{i:02}' for i in range(30)],
                         'critic_score':[int((15+i*13)%101) for i in range(30)],
                         'audience_score':[int((20+i*9)%101) for i in range(30)],
                         'release_year':years})
    splits=pd.DataFrame({'film_id':master.film_id,
                         'split':['train']*20+['validation']*7+['test']*3})
    plot=pd.DataFrame({'film_id':master.film_id,
                       'description_text':[('An inspiring documentary about wonderful people and life' if i%2 else
                                            'A killer searches for a missing girl in a dark story')+f' film {i}'
                                           for i in range(30)],
                       'description_source':['tmdb']*27+['omdb']*3})
    reviews=[]
    for i in range(30):
        for j in range(5):
            text=(['superb acting with excellent performances and a moving script',
                   'terrible film with boring scenes and a poor script',
                   'beautiful cinematography but awkward editing and weak dialogue'][(i+j)%3])
            text += ' ' + ['western dust frontier', 'space planets future', 'comedy laugh joke', 'historical soldiers drama', 'family animals friendship'][i%5]
            reviews.append({'id':f'rt_{i:02}','reviewId':f'{i}-{j}','reviewText':text})
    reviews.append(reviews[2].copy())
    master.to_csv(processed/'master.csv',index=False)
    splits.to_csv(processed/'split.csv',index=False)
    plot.to_csv(processed/'plot.csv',index=False)
    pd.DataFrame(reviews).to_csv(raw/'reviews.csv',index=False)
    return repo,processed/'master.csv',processed/'split.csv',processed/'plot.csv',raw/'reviews.csv'


def test_normalize_split():
    assert c.normalized_split('held-out-test')=='test'
    assert c.normalized_split('train_oof')=='train'
    assert c.normalized_split('validation')=='validation'
    assert c.normalized_split('made-up') is None


def test_exact_archive_id_match(tmp_path):
    repo,m,s,p,r=make_data(tmp_path)
    master=pd.read_csv(m)
    mapped,audit=c.resolve_master_archive_map(master,r,'id',None,None,tmp_path)
    assert audit['master_or_explicit_map_key_col']=='rt_movie_id'
    assert len(mapped)==30
    assert mapped['rt_02']=='f02'
    assert (tmp_path/'review_identifier_match_audit.csv').exists()


def test_dedup_and_exclusion(tmp_path):
    repo,m,s,p,r=make_data(tmp_path)
    master=pd.read_csv(m)
    mapped,_=c.resolve_master_archive_map(master,r,'id',None,None,tmp_path)
    corpus,audit=c.aggregate_review_text(r,mapped,set(master.film_id[:27]),tmp_path,
                                        'id','reviewText','reviewId',0,0,chunksize=23)
    assert len(corpus)==27
    assert audit['duplicate_review_ids_ignored']==1
    assert audit['test_review_text_excluded_before_assembly']==15
    assert audit['unique_development_review_excerpts_included']==27*5
    assert set(corpus.film_id).isdisjoint(set(master.film_id[27:]))


def test_conflicting_review_id_fails(tmp_path):
    repo,m,s,p,r=make_data(tmp_path)
    raw=pd.read_csv(r)
    raw.loc[150,['id','reviewId','reviewText']]=['rt_01','0-2','DIFFERENT REVIEW']
    raw.to_csv(r,index=False)
    master=pd.read_csv(m)
    mapped,_=c.resolve_master_archive_map(master,r,'id',None,None,tmp_path)
    with pytest.raises(ValueError,match='Conflicting duplicate'):
        c.aggregate_review_text(r,mapped,set(master.film_id),tmp_path,
                                'id','reviewText','reviewId',0,0,chunksize=21)


def test_review_end_to_end(tmp_path,monkeypatch):
    repo,m,s,p,r=make_data(tmp_path)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['cross_corpus_analysis.py','--repo-root',str(repo),
                       '--master',str(m),'--splits',str(s),'--review-corpus',str(r),
                       '--mode','reviews','--max-features','80','--output',str(out)])
    c.main()
    import json
    report=json.loads((out/'analysis_summary.json').read_text())
    assert report['status']=='PASS_COMPLETE'
    rev=report['review_tfidf']
    assert rev['train_films_scored']==20
    assert rev['validation_films_scored']==7
    assert rev['final_test_films_scored']==0
    assert (out/'review_tfidf_training_features.npz').exists()
    assert (out/'review_tfidf_validation_actual_vs_predicted.png').exists()
    assert set(pd.read_csv(out/'review_tfidf_validation_predictions.csv').film_id)==set(pd.read_csv(s).film_id[20:27])


def test_plot_end_to_end_requires_real_vader_when_available(tmp_path,monkeypatch):
    """In this CI container VADER is unavailable; a stub tests IO only, not sentiment accuracy."""
    repo,m,s,p,r=make_data(tmp_path)
    # A lightweight stub checks plumbing; it is not VADER and is never shipped as a dependency.
    vader=types.ModuleType('vaderSentiment')
    sub=types.ModuleType('vaderSentiment.vaderSentiment')
    class Stub:
        def polarity_scores(self,text):return {'compound':0.1 if 'inspiring' in text else -0.1}
    sub.SentimentIntensityAnalyzer=Stub
    monkeypatch.setitem(sys.modules,'vaderSentiment',vader)
    monkeypatch.setitem(sys.modules,'vaderSentiment.vaderSentiment',sub)
    out=tmp_path/'plots'
    monkeypatch.setattr(sys,'argv',['cross_corpus_analysis.py','--repo-root',str(repo),
                       '--master',str(m),'--splits',str(s),'--plot-corpus',str(p),
                       '--mode','plot','--output',str(out)])
    c.main()
    report=__import__('json').loads((out/'analysis_summary.json').read_text())
    assert report['status']=='PASS_COMPLETE'
    assert report['plot_sentiment_selected']['nonempty_matched_films']==30
    assert report['plot_sentiment_selected']['source_distribution']=={'tmdb':27,'omdb':3}
    corr=pd.read_csv(out/'plot_sentiment_rt_correlations.csv')
    assert corr.paired_films.eq(27).all() # test labels excluded
    e=pd.read_csv(out/'plot_selected_film_sentiment.csv')
    assert e.loc[e.split=='test','critic_score'].isna().all()
    assert e.loc[e.split=='test','audience_score'].isna().all()
    assert (out/'plot_selected_plot_textblob_polarity_vs_RT_critic.png').exists()


def test_raw_cache_independent_sources_exact_id_only(tmp_path):
    import json
    repo,m,s,p,r=make_data(tmp_path)
    cache=repo/'data/raw/movie_json';cache.mkdir()
    (cache/'omdb_1.json').write_text(json.dumps({
       'imdbID':'tt00001', 'Plot':'An independent OMDb description with a moving story.'}))
    (cache/'tmdb_1.json').write_text(json.dumps({
       'id':101,'overview':'A completely different TMDb description of the same film.'}))
    (cache/'wrong.json').write_text(json.dumps({
       'imdbID':'tt99999', 'Plot':'Must not be joined by title, ever.'}))
    master=pd.read_csv(m)
    master['imdb_id']=[f'tt{i:05}' for i in range(30)]
    master['tmdb_movie_id_release']=[100+i for i in range(30)]
    tables,info=c.scan_separate_tmdb_omdb_caches(repo,master,tmp_path)
    assert info['omdb_films_unambiguous']==1
    assert info['tmdb_films_unambiguous']==1
    assert tables['omdb'].film_id.tolist()==['f01']
    assert tables['tmdb'].film_id.tolist()==['f01']
    assert 'wrong' not in str(tables)


def test_raw_cache_conflicting_description_is_excluded(tmp_path):
    import json
    repo,m,s,p,r=make_data(tmp_path)
    cache=repo/'data/raw/movie_json';cache.mkdir()
    for j in range(2):
        (cache/f'omdb_{j}.json').write_text(json.dumps({
            'imdbID':'tt00001', 'Plot':f'A different description {j}.'}))
    master=pd.read_csv(m)
    master['imdb_id']=[f'tt{i:05}' for i in range(30)]
    tables,info=c.scan_separate_tmdb_omdb_caches(repo,master,tmp_path)
    assert 'omdb' not in tables
    assert info['omdb_films_conflicting_excluded']==1


def test_review_pipeline_master_already_contains_split_column(tmp_path,monkeypatch):
    """Regression for real user's AttributeError: pandas merged split_x/split_y."""
    repo,m,s,p,r=make_data(tmp_path)
    master=pd.read_csv(m)
    # Unrelated master field must not override the official Phase 1C split.
    master['split']=['legacy_label']*len(master)
    master.to_csv(m,index=False)
    out=tmp_path/'with_master_split'
    monkeypatch.setattr(sys,'argv',['cross_corpus_analysis.py','--repo-root',str(repo),
                       '--master',str(m),'--splits',str(s),'--review-corpus',str(r),
                       '--mode','reviews','--max-features','80','--output',str(out)])
    c.main()
    import json
    report=json.loads((out/'analysis_summary.json').read_text())
    assert report['status']=='PASS_COMPLETE'
    assert report['review_tfidf']['train_films_scored']==20
    assert report['review_tfidf']['validation_films_scored']==7
    assert report['review_tfidf']['final_test_films_scored']==0
    assert set(pd.read_csv(out/'review_tfidf_validation_predictions.csv').film_id) == set(pd.read_csv(s).film_id[20:27])


def test_review_only_resume_preserves_prior_matching_plot_audit(tmp_path,monkeypatch):
    """A failed 'all' run should be resumable without re-scoring plot text."""
    import json
    repo,m,s,p,r=make_data(tmp_path)
    master=pd.read_csv(m)
    master['split']=['train']*len(master)
    master.to_csv(m,index=False)
    out=tmp_path/'resume'
    out.mkdir()
    previous={'status':'FAILED_REQUIRES_CORRECTION',
              'canonical_master_sha256':c.sha256_file(m),
              'split_sha256':c.sha256_file(s),
              'plot_sentiment_selected':{'nonempty_matched_films':30},
              'plot_sentiment_omdb':{'nonempty_matched_films':5},
              'raw_cache_scan':{'status':'SCAN_COMPLETE_NO_FUZZY_MATCHES'},
              'error':'AttributeError: split'}
    (out/'analysis_summary.json').write_text(json.dumps(previous))
    marker=out/'plot_selected_plot_textblob_polarity_vs_RT_critic.png'
    marker.write_bytes(b'unchanged-existing-plot')
    monkeypatch.setattr(sys,'argv',['cross_corpus_analysis.py','--repo-root',str(repo),
                       '--master',str(m),'--splits',str(s),'--review-corpus',str(r),
                       '--mode','reviews','--max-features','80','--output',str(out)])
    c.main()
    report=json.loads((out/'analysis_summary.json').read_text())
    assert report['status']=='PASS_COMPLETE'
    assert report['plot_results_reused_from_previous_run'] is True
    assert report['plot_sentiment_selected']['nonempty_matched_films']==30
    assert report['plot_sentiment_omdb']['nonempty_matched_films']==5
    assert report['review_tfidf']['validation_films_scored']==7
    assert 'error' not in report
    assert marker.read_bytes()==b'unchanged-existing-plot'
