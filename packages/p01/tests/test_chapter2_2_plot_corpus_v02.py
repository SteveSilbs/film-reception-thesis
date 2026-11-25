"""Synthetic checks; no actual film reviews or descriptions leave the local machine."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import hashlib
import json
import sys
import pytest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
SOURCE=SCRIPTS/'build_chapter2_2_plot_corpus_v02.py'
# Local v0.1.1 parser is installed separately by the prior package.
if not (SCRIPTS/'build_chapter2_2_text_cache_audit_v011.py').exists():
    pytest.skip('Requires installed previous v0.1.1 audit script', allow_module_level=True)
sys.path.insert(0,str(SCRIPTS))
import build_chapter2_2_plot_corpus_v02 as mod
import verify_chapter2_2_plot_corpus_v02 as verify


def cand(src, node, text, path):
    return {'source':src, 'json_node_path':node, 'usable':True, 'identity':'payload_id',
            'text_hash':hashlib.sha256(text.encode()).hexdigest(),'path':path,'text':text,'film_id':'f'}

def test_direct_tmdb_wins_over_omdb():
    a=cand('omdb_plot','$.response','An excellent character story', 'x/omdb.json')
    b=cand('tmdb_overview','$.movie_details_payload','An independent story','x/details.json')
    c,decision,n=mod.select_film_candidate([a,b])
    assert c['text']==b['text'] and decision=='selected' and n==1

def test_direct_details_wins_other_tmdb():
    a=cand('tmdb_overview','$.find_payload.movie_results[*]','A detective meets an artist','x/find.json')
    b=cand('tmdb_overview','$.movie_details_payload','An artist meets a detective','x/details.json')
    c,decision,n=mod.select_film_candidate([a,b]); assert c['text']==b['text']

def test_same_priority_conflict_is_hold():
    a=cand('tmdb_overview','$.movie_details_payload','One version here','a.json')
    b=cand('tmdb_overview','$.movie_details_payload','Another version here','b.json')
    c,decision,n=mod.select_film_candidate([a,b]);assert c is None and decision.startswith('hold_') and n==2

def test_equal_hash_at_same_rank_allowed():
    a=cand('tmdb_overview','$.movie_details_payload','Same text','a.json')
    b=cand('tmdb_overview','$.movie_details_payload','Same text','b.json')
    c,decision,n=mod.select_film_candidate([b,a]); assert c['path']=='a.json' and decision=='selected'

def test_no_usable_description():
    a=cand('omdb_plot','$.response','A text','a.json'); a['usable']=False
    c,d,n=mod.select_film_candidate([a]); assert c is None and d=='missing_usable_verified_text'

def test_unverified_filename_only_not_selected():
    a=cand('omdb_plot','$.response','A text','a.json');a['identity']='filename_only'
    c,d,n=mod.select_film_candidate([a]); assert c is None

def test_whitespace_normalization():
    assert mod.normalize('A  story\n\n with   details')=='A story with details'

def test_rank_stable_in_input_order():
    a=cand('tmdb_overview','$.movie_details_payload','Same text','z.json')
    b=cand('tmdb_overview','$.movie_details_payload','Same text','a.json')
    assert mod.select_film_candidate([a,b])[0]['path']==mod.select_film_candidate([b,a])[0]['path']

def test_coverage_cannot_inflate():
    import pandas as pd
    corpus=pd.DataFrame([{'film_id':'a','has_text':True},{'film_id':'b','has_text':True}])
    coverage=pd.DataFrame([{'film_id':'a','either_usable_verified':1},{'film_id':'b','either_usable_verified':0}])
    with pytest.raises(ValueError,match='not verified'):
        mod.strict_match_coverage(corpus,coverage,expected=2)

def test_coverage_can_hold():
    import pandas as pd
    corpus=pd.DataFrame([{'film_id':'a','has_text':True},{'film_id':'b','has_text':False}])
    coverage=pd.DataFrame([{'film_id':'a','either_usable_verified':1},{'film_id':'b','either_usable_verified':1}])
    assert mod.strict_match_coverage(corpus,coverage,expected=2)==1

def test_id_rejection_from_payload(tmp_path):
    import build_chapter2_2_text_cache_audit_v011 as aud
    p=tmp_path/'fake.json'
    node={'id':999,'title':'Different film','overview':'This is a long sentence containing more than ten distinct words of detail.'}
    assert mod.make_record(node,p,tmp_path,'$.movie_details_payload',{}, {'33':'f'},10,None) is None

def test_real_verified_id_from_payload(tmp_path):
    p=tmp_path/'fake.json'
    node={'id':33,'title':'This Film','overview':'This is a long sentence containing many words about an invented film production.'}
    a=mod.make_record(node,p,tmp_path,'$.movie_details_payload',{}, {'33':'f'},10,'2026-01-01')
    assert a['film_id']=='f' and a['retrieved_at_utc']=='2026-01-01' and a['text_hash']

def test_full_integration(tmp_path):
    pytest.importorskip('pyarrow')
    import pandas as pd
    root=tmp_path
    raw=root/'data/raw/tmdb'; raw.mkdir(parents=True)
    processed=root/'data/processed'; processed.mkdir(parents=True)
    split_path=processed/'phase1c_temporal_split_assignments_v01.parquet'
    master_path=processed/'dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
    pd.DataFrame([
        {'film_id':'f1','imdb_id':'tt0000001','tmdb_movie_id':None,'tmdb_movie_id_release':11,'critic_score':60.,'audience_score':75.},
        {'film_id':'f2','imdb_id':'tt0000002','tmdb_movie_id':None,'tmdb_movie_id_release':12,'critic_score':80.,'audience_score':50.},
        {'film_id':'f3','imdb_id':'tt0000003','tmdb_movie_id':None,'tmdb_movie_id_release':13,'critic_score':25.,'audience_score':55.}
    ]).to_parquet(master_path,index=False)
    pd.DataFrame([{'film_id':'f1','split':'train'},{'film_id':'f2','split':'test'},{'film_id':'f3','split':'validation'}]).to_parquet(split_path,index=False)
    for id,title in [(11,'My First Film'),(12,'My Second Film'),(13,'My Third Film')]:
        (raw/f'{id}.json').write_text(json.dumps({'retrieved_at_utc':'2026-01-01','movie_details_payload':{
            'id':id,'title':title,'overview':'An original made up example of a person who travels to a new place and learns something.'}}))
    v011=root/'reports/chapter2/tfidf_text_cache_audit_v011';v011.mkdir(parents=True)
    pd.DataFrame([{'film_id':'f1','either_usable_verified':1},{'film_id':'f2','either_usable_verified':1},{'film_id':'f3','either_usable_verified':1}]).to_csv(v011/'film_text_coverage.csv',index=False)
    (v011/'report.json').write_text(json.dumps({'version':'v0.1.1','counts':{'master_films':3,'either_usable_films':3},
        'input':{'canonical_master_sha256':mod.sha256_file(master_path),'split_sha256':mod.sha256_file(split_path)},
        'parameters':{'min_words':10,'max_json_bytes':8_388_608}}))
    r=mod.run(root,expected_films=3)
    assert r['counts']['selected_text_films']==3
    out=verify.verify(root,expected_films=3)
    assert out['status']=='PASS_V02_CORPUS_VERIFY'
    target=pd.read_parquet(root/mod.TARGETS_PATH)
    assert sorted(target.signed_gap_audience_minus_critic.tolist())==[-30.,15.,30.]
