from __future__ import annotations
import numpy as np, pandas as pd, pytest
from dmc_thesis.phase5h import *

def _frames():
    rows=[]; genres=['Drama','Comedy','Action','Documentary']
    for i,y in enumerate([1970,1971,1980,1981,1990,1991,2000,2001,2010,2011,2020,2023]):
        rt=[75,82,91,99,104,112,119,128,140,155,181,np.nan][i]
        rows.append((f'f{i}',y,(y//10)*10,genres[i%4],rt,'imdb' if i%2==0 else 'rt',50+i,55+i))
    m=pd.DataFrame([(fid,y,d,g,r,s) for fid,y,d,g,r,s,c,a in rows],columns=['film_id','release_year','release_decade','genre_primary_rt','runtime_minutes_primary','runtime_primary_source'])
    o=pd.DataFrame([(fid,c,a,a-c) for fid,y,d,g,r,s,c,a in rows],columns=['film_id','critic_score','audience_score','score_gap'])
    return m,o

def _f():
    m,o=_frames(); return build_phase5h_film_frame_v01(m,o,expected_rows=12)[0]

def test_frame_preserves_universe_and_missing_runtime():
    m,o=_frames(); f,a=build_phase5h_film_frame_v01(m,o,expected_rows=12); assert a.film_rows==12 and a.runtime_complete_rows==11 and a.runtime_missing_rows==1
    bad=o.copy(); bad.loc[0,'score_gap']=99
    with pytest.raises(ValueError,match='score_gap'): build_phase5h_film_frame_v01(m,bad,expected_rows=12)

def test_fixed_runtime_bands():
    vals=pd.Series([79,80,89,90,179,180]); got=runtime_band_series_v01(vals).astype(str).tolist(); assert got==['<80','80–89','80–89','90–99','150–179','180+']

def test_coverage_provenance_reconstructs_universe():
    x=runtime_coverage_provenance_v01(_f()); assert x.all_films.sum()==12 and x.runtime_complete.sum()==11

def test_annual_and_decade_trends_preserve_partial_markers():
    f=_f(); a=annual_runtime_trends_v01(f); d=decade_runtime_trends_v01(f); assert a.loc[a.release_year.eq(2023),'is_partial_snapshot_year'].item(); assert d.loc[d.release_decade.eq(2020),'is_partial_decade'].item()

def test_band_decade_grid_is_complete():
    f=_f(); bd=runtime_band_decade_reception_v01(f); assert len(bd)==f.release_decade.nunique()*len(RUNTIME_BANDS)

def test_correlations_have_all_outcomes_and_scopes():
    c=runtime_score_correlations_v01(_f()); assert set(c.outcome)=={'critic_score','audience_score','score_gap'} and 'overall' in set(c.scope) and 'decade' in set(c.scope)

def test_within_decade_quartiles_are_relative():
    m,o=_frames(); # make a decade with enough rows
    extra=[]
    for j in range(12,20): extra.append((f'f{j}',2012,2010,'Drama',80+j,'imdb',60,65))
    mm=pd.concat([m,pd.DataFrame([(fid,y,d,g,r,s) for fid,y,d,g,r,s,c,a in extra],columns=m.columns)],ignore_index=True)
    oo=pd.concat([o,pd.DataFrame([(fid,c,a,a-c) for fid,y,d,g,r,s,c,a in extra],columns=o.columns)],ignore_index=True)
    f,_=build_phase5h_film_frame_v01(mm,oo,expected_rows=20); q=within_decade_runtime_quartile_reception_v01(f); assert set(q.loc[q.release_decade.eq(2010),'runtime_quartile'])=={'Q1_shortest','Q2','Q3','Q4_longest'}

def test_genre_support_threshold_and_duplicate_rejection():
    f=_f(); g=genre_runtime_correlations_v01(f,min_support=2); assert (g.n>=2).all()
    m,o=_frames(); dm=pd.concat([m.iloc[:1],m.iloc[:1]],ignore_index=True); do=pd.concat([o.iloc[:1],o.iloc[:1]],ignore_index=True)
    with pytest.raises(ValueError,match='unique non-null'): build_phase5h_film_frame_v01(dm,do,expected_rows=2)
