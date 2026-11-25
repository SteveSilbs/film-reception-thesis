#!/usr/bin/env python3
"""DMC Chapter 2 cross-corpus analysis: review-excerpt TF-IDF and plot-description sentiment.

Inputs: canonical master, canonical Phase 1C split, Chapter 2.2 plot corpus,
        raw RT review-excerpt CSV (or an explicitly keyed alternative).
Outputs: reports/chapter2/cross_corpus_text_analysis_v01/.

Never trains or evaluates a model on the Phase 1C final test IDs. Plot correlations
also exclude final test by default, even though scoring lexicons are prespecified.
All text processing is retrospective, never certified prerelease prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MASTER_REL = 'data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
SPLITS_REL = 'data/processed/phase1c_temporal_split_assignments_v01.parquet'
PLOT_REL = 'data/processed/chapter2_2_plot_corpus_v02.parquet'
RAW_REVIEW_REL = 'data/raw/rotten_tomatoes_movie_reviews.csv'
PREVIOUS_REVIEW_SENTIMENT = 'data/processed/phase6s_v04_film_analysis_features.parquet'
OUT_REL = 'reports/chapter2/cross_corpus_text_analysis_v01'
MASTER_REVIEW_KEYS = [
    'film_id', 'rt_movie_id', 'rotten_tomatoes_movie_id', 'rotten_tomatoes_id',
    'rt_id', 'rt_movie_key', 'rt_movie_slug', 'rt_slug', 'rotten_tomatoes_slug',
    'rt_link', 'rotten_tomatoes_link', 'id'
]
SPLIT_CANDIDATES = ['split', 'split_assignment', 'temporal_split', 'data_split',
                    'phase1c_split', 'partition', 'subset', 'set', 'assignment']
PLOT_COLS = ['description_text', 'selected_text', 'selected_plot_text', 'plot_text',
             'plot_description', 'overview', 'plot', 'synopsis', 'description']
TB_COLS = ['textblob_polarity', 'textblob_polarity_mean', 'mean_textblob_polarity',
           'textblob_mean_polarity', 'film_textblob_polarity_mean', 'textblob_polarity_film_mean']
VD_COLS = ['vader_compound', 'vader_compound_mean', 'mean_vader_compound',
           'vader_mean_compound', 'film_vader_compound_mean', 'vader_compound_film_mean']


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_table(path: Path, columns=None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required input: {path}')
    suffixes = ''.join(path.suffixes).lower()
    if suffixes.endswith('.parquet'):
        return pd.read_parquet(path, columns=columns)
    if suffixes.endswith(('.csv', '.csv.gz')):
        return pd.read_csv(path, usecols=columns, low_memory=False)
    raise ValueError(f'Expected CSV/CSV.GZ or Parquet, not {path}')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            data = f.read(1024 * 1024)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                               default=to_jsonable) + '\n', encoding='utf-8')


def to_jsonable(x):
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return float(x)
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x).__name__)


def resolve_column(df: pd.DataFrame, preferred: str | None, candidates: list[str], label: str) -> str:
    if preferred is not None:
        if preferred not in df.columns:
            raise ValueError(f'{label} column {preferred!r} absent; available={list(df.columns)}')
        return preferred
    present = {str(c).lower(): str(c) for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in present:
            return present[candidate.lower()]
    raise ValueError(f'No recognized {label} column; available={list(df.columns)}')


def clean_ids(frame: pd.DataFrame, context: str) -> pd.DataFrame:
    if 'film_id' not in frame.columns:
        raise ValueError(f'{context} requires film_id; found={list(frame.columns)}')
    x = frame.copy()
    x['film_id'] = x['film_id'].astype('string').str.strip()
    if x['film_id'].isna().any() or (x['film_id'] == '').any():
        raise ValueError(f'{context}: null or empty film_id detected')
    if x['film_id'].duplicated().any():
        raise ValueError(f'{context}: duplicate film_id detected')
    return x


def normalized_split(x):
    if pd.isna(x):
        return None
    value = str(x).strip().lower().replace(' ', '_').replace('-', '_')
    if value in ('train','training','train_oof','train_cv','development_train','0'):
        return 'train'
    if value in ('val','valid','validation','dev','development_validation','1'):
        return 'validation'
    if value in ('test','final_test','heldout_test','held_out_test','holdout','2'):
        return 'test'
    return None


def canonical_inputs(master_path: Path, split_path: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    m = clean_ids(read_table(master_path), 'canonical master')
    if 'critic_score' not in m:
        raise ValueError('Missing critic_score in master')
    if 'audience_score' not in m:
        raise ValueError('Missing audience_score in master')
    for col in ('critic_score','audience_score'):
        m[col] = pd.to_numeric(m[col], errors='coerce')
        s=m[col].dropna()
        if not s.between(0,100).all():
            raise ValueError(f'{col} has values outside 0–100')
    s = read_table(split_path)
    s = clean_ids(s, 'official Phase 1C splits')
    col = resolve_column(s, None, SPLIT_CANDIDATES, 'split')
    s = s[['film_id',col]].rename(columns={col:'split'})
    s['split'] = s['split'].map(normalized_split)
    if s['split'].isna().any():
        raise ValueError('Official Phase 1C split contains missing/unknown assignments')
    if set(m.film_id) != set(s.film_id):
        raise ValueError(f'Official split film_id parity FAIL: master={len(m)}, '
                         f'splits={len(s)}, intersection={len(set(m.film_id)&set(s.film_id))}')
    return m,s


def correlation_table(frame: pd.DataFrame, xcols: list[str], outcome_cols: list[str],
                      family: str) -> list[dict]:
    result=[]
    for x in xcols:
        for y in outcome_cols:
            a=frame[[x,y]].dropna()
            r = float(a[x].corr(a[y])) if len(a)>2 else float('nan')
            rs = float(a[x].corr(a[y],method='spearman')) if len(a)>2 else float('nan')
            result.append({'group':family,'predictor':x,'outcome':y,'paired_films':len(a),
                           'pearson_r':r if np.isfinite(r) else None,
                           'spearman_rho':rs if np.isfinite(rs) else None})
    return result


def scatter_sentiment(data, x, y, path:Path, title:str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = data[[x,y]].dropna()
    fig,ax=plt.subplots(figsize=(8,5.5))
    ax.scatter(d[x],d[y],s=10,alpha=.16,rasterized=True,edgecolors='none')
    if len(d)>2 and d[x].std()>0 and d[y].std()>0:
        slope, intercept = np.polyfit(d[x],d[y],1)
        v=np.linspace(float(d[x].min()),float(d[x].max()),100)
        ax.plot(v,intercept+slope*v,linestyle='--',linewidth=1.5,
                label='Descriptive linear fit (not a validated forecast)')
        ax.legend(loc='lower right',fontsize=8)
    r=d[x].corr(d[y])
    ax.text(.015,.97,f'Paired films: {len(d):,}  |  Pearson r: {r:.3f}',
            transform=ax.transAxes,va='top',fontsize=10,
            bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
    ax.set(xlim=(-1.05,1.05),ylim=(-3,103),title=title,
           xlabel=x.replace('_',' ')+' (-1 to +1)', ylabel='RT '+y.replace('_',' ')+' (0–100)')
    ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path,dpi=200); plt.close(fig)


def plot_one_description_corpus(path: Path, master: pd.DataFrame, splits: pd.DataFrame,
                                out: Path, label: str, text_column: str | None,
                                full_descriptive: bool, max_rows: int,
                                reusable_analyzer=None, preloaded: pd.DataFrame | None=None) -> tuple[pd.DataFrame,dict]:
    from textblob import TextBlob
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    print(f'PLOT sentiment source [{label}]: {path}',flush=True)
    df = preloaded.copy() if preloaded is not None else read_table(path)
    df = clean_ids(df, label+' plot corpus')
    col = resolve_column(df,text_column,PLOT_COLS,'text')
    subset = df[['film_id',col] + (['description_source'] if 'description_source' in df.columns else [])].copy()
    subset = subset.rename(columns={col:'document'})
    subset['document'] = subset['document'].fillna('').astype(str).str.strip()
    subset=subset[subset['document'].str.len()>0].copy()
    subset=subset.merge(master[['film_id','critic_score','audience_score']],on='film_id',how='inner',validate='one_to_one')
    subset=subset.merge(splits,on='film_id',how='left',validate='one_to_one')
    if subset['split'].isna().any(): raise ValueError('Plot corpus includes films without split')
    if max_rows: # deterministic training/validation-first quick sample
        subset=subset.sort_values(['split','film_id']).groupby('split',group_keys=False).head(max_rows).copy()
    analyzer=reusable_analyzer or SentimentIntensityAnalyzer()
    tb=[];vd=[];subject=[]
    for i,description in enumerate(subset['document']):
        sentiment=TextBlob(description).sentiment
        tb.append(float(sentiment.polarity))
        subject.append(float(sentiment.subjectivity))
        vd.append(float(analyzer.polarity_scores(description)['compound']))
        if (i+1)%3000==0: print(f'  plot descriptions scored: {i+1:,}',flush=True)
    subset['plot_textblob_polarity']=tb
    subset['plot_textblob_subjectivity']=subject
    subset['plot_vader_compound']=vd
    subset['description_characters']=subset['document'].str.len()
    subset['description_words']=subset['document'].str.split().str.len()
    subset=subset.drop(columns=['document'])  # Never export full copyrighted description text
    stem = 'plot_selected' if label=='selected' else f'plot_{label}'
    focus=subset if full_descriptive else subset[subset.split.isin(['train','validation'])]
    # Protect final-test outcome labels even in the film-level export by default.
    export=subset.copy()
    if not full_descriptive:
        export.loc[export.split=='test', ['critic_score','audience_score']]=np.nan
    export.to_csv(out/f'{stem}_film_sentiment.csv',index=False)
    correlations=correlation_table(focus,['plot_textblob_polarity','plot_vader_compound'],
                                   ['critic_score','audience_score'],label)
    for method in ['plot_textblob_polarity','plot_vader_compound']:
        scatter_sentiment(focus,method,'critic_score',out/f'{stem}_{method}_vs_RT_critic.png',
                          f'{label}: {method} vs RT critic score')
        scatter_sentiment(focus,method,'audience_score',out/f'{stem}_{method}_vs_RT_audience.png',
                          f'{label}: {method} vs RT audience score')
    source_counts=(subset['description_source'].value_counts(dropna=False).to_dict()
                   if 'description_source' in subset.columns else {})
    info={'label':label,'source':str(path),'source_sha256':sha256_file(path) if path.is_file() else None,
          'input_rows':int(len(df)),'nonempty_matched_films':int(len(subset)),
          'by_split':{str(k):int(v) for k,v in subset['split'].value_counts().items()},
          'source_distribution':{str(k):int(v) for k,v in source_counts.items()},
          'correlation_scope':'ALL_RETROSPECTIVE_DESCRIPTIVE_TEST_EXPOSED' if full_descriptive
                              else 'TRAIN_AND_VALIDATION_ONLY_FINAL_TEST_NOT_CORRELATED',
          'correlations':correlations}
    return subset,info


def cross_source_review_comparison(plot_frame: pd.DataFrame, repo:Path, out:Path,
                                   full_descriptive:bool) -> dict | None:
    path=repo/PREVIOUS_REVIEW_SENTIMENT
    if not path.exists():
        return None
    r=read_table(path)
    r=clean_ids(r,'Phase 6S film sentiment')
    try:
        tb=resolve_column(r,None,TB_COLS,'Phase 6S TextBlob')
        vd=resolve_column(r,None,VD_COLS,'Phase 6S VADER')
    except ValueError as e:
        return {'status':'SKIPPED_NO_VERIFIED_COLUMNS','detail':str(e)}
    cols=r[['film_id',tb,vd]].rename(columns={tb:'review_textblob_mean',vd:'review_vader_mean'})
    match=plot_frame.merge(cols,on='film_id',how='inner',validate='one_to_one')
    scope=match if full_descriptive else match[match.split.isin(['train','validation'])]
    corr=correlation_table(scope,['plot_textblob_polarity','plot_vader_compound',
                                  'review_textblob_mean','review_vader_mean'],
                           ['critic_score'], 'matched_selected_vs_review')
    pd.DataFrame(corr).to_csv(out/'plot_vs_review_sentiment_correlations_same_films.csv',index=False)
    return {'status':'SAME_FILMS_COMPLETE','matched_films':len(match),
            'comparison_scope':'all_retrospective' if full_descriptive else 'train_plus_validation',
            'review_sentiment_source':str(path),'review_tb_column':tb,'review_vader_column':vd,
            'correlations':corr}




def scan_separate_tmdb_omdb_caches(repo:Path, master:pd.DataFrame, out:Path) -> tuple[dict[str,pd.DataFrame],dict]:
    """Conservatively discover separately keyed cached OMDb and TMDb movie text.

    Exact IMDb/TMDb IDs ONLY; no guessed titles, conflicting same-source texts excluded.
    Intended as an OPTIONAL supplement to the curated Chapter 2.2 selected corpus.
    """
    import json as _json
    rawroot=repo/'data'/'raw'
    outinfo={'cache_root':str(rawroot),'json_files_inspected':0,
             'source_payloads_recognized':{'omdb':0,'tmdb':0},
             'matched_source_records':{'omdb':0,'tmdb':0}}
    if not rawroot.exists():
        outinfo['status']='NO_RAW_CACHE_DIRECTORY'
        return {},outinfo
    imdb_col=next((x for x in ['imdb_id','imdbID','imdb_title_id'] if x in master.columns),None)
    tmdb_col=next((x for x in ['tmdb_movie_id_release','tmdb_id','tmdb_movie_id'] if x in master.columns),None)
    idmap={}
    for source,col in [('omdb',imdb_col),('tmdb',tmdb_col)]:
        if col is None:
            idmap[source]={}
            continue
        z=master[['film_id',col]].copy()
        z[col]=z[col].astype('string').str.strip()
        z=z[z[col].notna() & (z[col]!='')]
        if source=='tmdb':
            z[col]=z[col].str.replace(r'\.0$','',regex=True)
        dup=z.groupby(col)['film_id'].nunique()
        amb=set(dup[dup>1].index.astype(str))
        idmap[source]={str(k):str(v) for k,v in zip(z[col],z.film_id) if str(k) not in amb}
    hits=defaultdict(lambda:defaultdict(dict)) # source -> film -> text_sha -> (text, path)
    files=sorted(rawroot.rglob('*.json'))
    # Only inspect likely movie-level cache objects; wrappers are traversed conservatively.
    for n,path in enumerate(files):
        outinfo['json_files_inspected']+=1
        try:
            obj=_json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError,UnicodeError,OSError):
            continue
        nodes=[obj]
        seen_nodes=0
        while nodes and seen_nodes<50:
            node=nodes.pop()
            seen_nodes+=1
            if isinstance(node,list):
                nodes.extend(x for x in node[:30] if isinstance(x,(dict,list)))
                continue
            if not isinstance(node,dict):continue
            source=None; moviekey=None; txt=None
            if isinstance(node.get('Plot'),str) and node.get('imdbID'):
                source='omdb';moviekey=str(node['imdbID']).strip();txt=node['Plot'].strip()
            elif isinstance(node.get('overview'),str) and node.get('id') is not None:
                source='tmdb';moviekey=str(node['id']).strip();txt=node['overview'].strip()
            if source:
                outinfo['source_payloads_recognized'][source]+=1
                if txt and txt.lower() not in ('n/a','not available','none','null') and moviekey in idmap[source]:
                    fid=idmap[source][moviekey]
                    digest=hashlib.sha256(txt.encode('utf-8')).hexdigest()
                    hits[source][fid][digest]=(txt,str(path.relative_to(rawroot)))
                    outinfo['matched_source_records'][source]+=1
            # Follow only typical API cache wrappers; avoid mistaking a nested cast/TV record for film.
            for k in ('data','response','payload','result','movie','body','json','cached_response','content'):
                nested=node.get(k)
                if isinstance(nested,(dict,list)): nodes.append(nested)
        if (n+1)%5000==0:
            print(f'  Cached JSON examined: {n+1:,}/{len(files):,}',flush=True)
    results={};manifest=[];conflicts=[]
    for source in ('omdb','tmdb'):
        entries=[]
        for fid,record in sorted(hits[source].items()):
            if len(record)!=1:
                conflicts.append({'source':source,'film_id':fid,'distinct_descriptions':len(record)})
                continue
            digest,(txt,relpath)=next(iter(record.items()))
            entries.append({'film_id':fid,'description_text':txt,'description_source':source})
            manifest.append({'source':source,'film_id':fid,'description_sha256':digest,'cache_file':relpath})
        if entries:results[source]=pd.DataFrame(entries)
        outinfo[f'{source}_films_unambiguous']=len(entries)
        outinfo[f'{source}_films_conflicting_excluded']=sum(1 for x in conflicts if x['source']==source)
    pd.DataFrame(manifest,columns=['source','film_id','description_sha256','cache_file']).to_csv(
        out/'raw_cache_source_manifest.csv',index=False)
    pd.DataFrame(conflicts,columns=['source','film_id','distinct_descriptions']).to_csv(
        out/'raw_cache_description_conflicts.csv',index=False)
    outinfo['status']='SCAN_COMPLETE_NO_FUZZY_MATCHES'
    outinfo['note']='Conflicting texts within the same API source are held out, not silently selected.'
    return results,outinfo

def read_review_keys(review_path: Path, key_col:str) -> set[str]:
    keys=set()
    for chunk in pd.read_csv(review_path,usecols=[key_col],chunksize=150_000,dtype={key_col:'string'},
                             low_memory=False):
        keys.update(x for x in chunk[key_col].dropna().str.strip() if x)
    return keys


def resolve_master_archive_map(master:pd.DataFrame, review_path:Path,
                               review_key_col:str, explicit_master_col:str | None,
                               explicit_map_path:Path | None, out:Path) -> tuple[dict[str,str],dict]:
    """Match raw RT 'id' to canonical film_id only through explicit identifiers (never fuzzy titles)."""
    if explicit_map_path:
        map_df=read_table(explicit_map_path)
        if 'film_id' not in map_df:
            raise ValueError('Explicit review map must contain film_id')
        col=resolve_column(map_df,explicit_master_col,
                           ['id','review_movie_id','rt_movie_id','raw_movie_id','archive_id'],
                           'review archive movie key')
        src=map_df[['film_id',col]].copy()
        method=f'EXPLICIT_KEY_MAP:{explicit_map_path}'
        idcol=col
    else:
        src=master
        method='CANONICAL_MASTER_IDENTIFIER'
        idcol=None
    rawkeys=read_review_keys(review_path,review_key_col)
    choices=[explicit_master_col] if explicit_master_col else (
        [col for col in MASTER_REVIEW_KEYS if col in src.columns]
    )
    scores=[]
    for name in choices:
        if name not in src.columns:
            continue
        cand=src[['film_id',name]].copy() if name!='film_id' else src[['film_id']].copy()
        cand[name]=cand[name].astype('string').str.strip()
        cand=cand[cand[name].notna() & (cand[name]!='')]
        cand=cand[cand[name].isin(rawkeys)]
        conflicts=cand.groupby(name,dropna=False)['film_id'].nunique()
        bad=int((conflicts>1).sum())
        scores.append({'column':name,'matched_unique_films':int(cand.film_id.nunique()),
                       'ambiguous_movie_keys':bad})
    pd.DataFrame(scores).to_csv(out/'review_identifier_match_audit.csv',index=False)
    eligible=[d for d in scores if d['ambiguous_movie_keys']==0]
    if not eligible:
        raise ValueError('No unambiguous archival key mapped; see review_identifier_match_audit.csv. '
                         'Pass --master-review-key COLUMN or --review-map CSV.')
    eligible=sorted(eligible,key=lambda d:(-d['matched_unique_films'],
                                         MASTER_REVIEW_KEYS.index(d['column']) if d['column'] in MASTER_REVIEW_KEYS else 99))
    best=eligible[0]
    if best['matched_unique_films'] < max(1,int(len(master)*.80)):
        raise ValueError('REVIEW ARCHIVE MAPPING FAILED LOW COVERAGE: best key '
                         f'{best["column"]!r} reaches {best["matched_unique_films"]} of {len(master)} films. '
                         'No name/title matching is performed. Examine review_identifier_match_audit.csv '
                         'and provide --review-map or --master-review-key.')
    if len(eligible)>1 and eligible[1]['matched_unique_films']==best['matched_unique_films']:
        # Compare keys on canonical rows, including the special 'film_id' candidate.
        k1=src[best['column']].astype('string').str.strip()
        k2=src[eligible[1]['column']].astype('string').str.strip()
        if ((k1.notna() & k2.notna()) & (k1 != k2).fillna(False)).any():
            raise ValueError('Ambiguous equal-coverage identifier columns with differing values. '
                             'Select --master-review-key explicitly.')
    selected=(src[['film_id',best['column']]].copy() if best['column']!='film_id'
              else src[['film_id']].copy())
    selected[best['column']]=selected[best['column']].astype('string').str.strip()
    selected=selected[selected[best['column']].notna() & selected[best['column']].isin(rawkeys)]
    if selected[best['column']].duplicated().any():
        raise ValueError('Mapped archive movie key is not unique; refusing many-to-many join')
    mapping=dict(zip(selected[best['column']].astype(str),selected['film_id'].astype(str)))
    info={'method':method,'raw_review_movie_key_col':review_key_col,
          'master_or_explicit_map_key_col':best['column'],
          'master_films_with_archive_id':best['matched_unique_films'],
          'distinct_archive_movie_ids':len(rawkeys),'candidate_columns':scores}
    return mapping,info


def aggregate_review_text(review_path:Path, valid_keys:dict[str,str],
                          allowed_films:set[str], out:Path,
                          review_key_col:str, review_text_col:str,
                          review_id_col:str | None, max_reviews:int, max_chars:int,
                          chunksize:int=100_000) -> tuple[pd.DataFrame,dict]:
    """Stream CSV in chunks, remove exact duplicate review IDs, build one document per development film."""
    header=list(pd.read_csv(review_path,nrows=0).columns)
    for col in [review_key_col,review_text_col]:
        if col not in header:raise ValueError(f'Raw review CSV missing required {col!r}; columns={header}')
    if review_id_col and review_id_col not in header:
        raise ValueError(f'Review-ID column {review_id_col!r} is absent, cannot verify deduplication')
    usecols=[review_key_col,review_text_col]+([review_id_col] if review_id_col else [])
    usecols=list(dict.fromkeys(usecols))
    docs=defaultdict(list)
    included_count=defaultdict(int)
    total_valid_count=defaultdict(int)
    chars=defaultdict(int)
    raw_rows=0;duplicates=0;missing_text=0;unmapped=0;test_not_assembled=0;over_cap=0
    dbtmp=tempfile.NamedTemporaryFile(prefix='dmc_dedupe_',suffix='.sqlite',delete=False)
    dbpath=Path(dbtmp.name);dbtmp.close()
    try:
        db=sqlite3.connect(str(dbpath))
        if review_id_col:
            db.execute('CREATE TABLE seen (review_id TEXT PRIMARY KEY, movie_key TEXT NOT NULL, digest TEXT NOT NULL)')
        dcc={k:'string' for k in (review_key_col,review_id_col) if k}
        for ci,chunk in enumerate(pd.read_csv(review_path,usecols=usecols,chunksize=chunksize,
                                              dtype=dcc,low_memory=False)):
            # Avoid repeated namedtuple construction for one million rows.
            ridx=chunk.columns.get_loc(review_id_col) if review_id_col else None
            kidx=chunk.columns.get_loc(review_key_col)
            tidx=chunk.columns.get_loc(review_text_col)
            for row in chunk.itertuples(index=False,name=None):
                raw_rows+=1
                film_key=str(row[kidx]).strip() if not pd.isna(row[kidx]) else ''
                if film_key not in valid_keys:
                    unmapped+=1
                    continue
                fid=valid_keys[film_key]
                txt='' if pd.isna(row[tidx]) else str(row[tidx]).strip()
                if not txt:
                    missing_text+=1
                    continue
                if review_id_col:
                    rv=str(row[ridx]).strip() if not pd.isna(row[ridx]) else ''
                    if not rv:
                        raise ValueError('Source contains blank reviewId; cannot guarantee distinct review units')
                    digest=hashlib.sha256(txt.encode('utf-8')).hexdigest()
                    stmt=db.execute('INSERT OR IGNORE INTO seen VALUES (?,?,?)',(rv,film_key,digest))
                    if stmt.rowcount==0:
                        existing=db.execute('SELECT movie_key,digest FROM seen WHERE review_id=?',(rv,)).fetchone()
                        if existing!=(film_key,digest):
                            raise ValueError('Conflicting duplicate reviewId detected; cannot silently deduplicate')
                        duplicates+=1
                        continue
                if fid not in allowed_films:
                    test_not_assembled+=1
                    continue
                total_valid_count[fid]+=1
                if (max_reviews and included_count[fid]>=max_reviews) or (
                      max_chars and chars[fid]+len(txt)>max_chars):
                    over_cap+=1
                    continue
                docs[fid].append(txt)
                included_count[fid]+=1
                chars[fid]+=len(txt)+1
            db.commit()
            print(f'  Review archive rows processed: {raw_rows:,}; '
                  f'development reviews kept: {sum(included_count.values()):,}',flush=True)
        db.close()
    finally:
        try: db.close()
        except Exception: pass
        dbpath.unlink(missing_ok=True)
    corpus=pd.DataFrame({'film_id':sorted(docs)})
    corpus['document']=[" ".join(docs[fid]) for fid in corpus.film_id]
    corpus['reviews_in_document']=[included_count[fid] for fid in corpus.film_id]
    corpus['eligible_unique_reviews_before_cap']=[total_valid_count[fid] for fid in corpus.film_id]
    corpus['characters_in_document']=[len(corpus.at[i,'document']) for i in range(len(corpus))]
    audit={'raw_review_rows_read':raw_rows,'duplicate_review_ids_ignored':duplicates,
           'unmapped_raw_review_rows':unmapped,'nonempty_review_rows_missing_text':missing_text,
           'test_review_text_excluded_before_assembly':test_not_assembled,
           'unique_development_review_excerpts_included':int(sum(included_count.values())),
           'unique_development_excerpts_excluded_by_cap':over_cap,
           'development_films_with_review_text':len(corpus),
           'max_reviews_per_film':max_reviews if max_reviews else 'ALL',
           'max_chars_per_film':max_chars if max_chars else 'ALL'}
    return corpus,audit


def review_predictions_scatter(y:np.ndarray,pred:np.ndarray,path:Path,title:str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6))
    ax.scatter(y,pred,s=12,alpha=.18,rasterized=True,edgecolors='none')
    ax.plot([0,100],[0,100],'--',linewidth=1,label='Perfect prediction')
    ax.set(xlim=(-2,102),xlabel='Observed RT critic score (validation)',
           ylabel='Predicted RT critic score',title=title)
    ax.grid(alpha=.18);ax.legend();fig.tight_layout();fig.savefig(path,dpi=200);plt.close(fig)


def review_top_terms_plot(vocab:pd.DataFrame,out:Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lo=vocab.nsmallest(15,'ridge_coefficient')
    hi=vocab.nlargest(15,'ridge_coefficient')
    shown=pd.concat([lo,hi]).sort_values('ridge_coefficient')
    fig,ax=plt.subplots(figsize=(9,10))
    ax.barh(shown.term,shown.ridge_coefficient)
    ax.axvline(0,color='black',linewidth=1)
    ax.set(xlabel='Ridge weight per unit TF-IDF feature (not a causal effect)',
           title='Review excerpt TF-IDF: associated terms (exploratory)')
    ax.grid(axis='x',alpha=.18);fig.tight_layout()
    fig.savefig(out/'review_tfidf_coefficient_terms.png',dpi=200);plt.close(fig)


def regression_metrics(y,pred,label:str,group:str) -> dict:
    from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
    return {'model':label,'group':group,'n':len(y),
            'mae':float(mean_absolute_error(y,pred)),
            'rmse':float(np.sqrt(mean_squared_error(y,pred))),
            'r2':float(r2_score(y,pred)) if len(y)>1 else None,
            'pearson_r':float(np.corrcoef(y,pred)[0,1]) if len(y)>2 and np.std(pred)>0 else None}


def run_review_tfidf(args,master:pd.DataFrame,splits:pd.DataFrame,repo:Path,out:Path) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from scipy import sparse
    import joblib
    path=Path(args.review_corpus) if args.review_corpus else repo/RAW_REVIEW_REL
    if not path.is_file(): raise FileNotFoundError(f'Review text source missing: {path}')
    if ''.join(path.suffixes).lower() not in ('.csv','.csv.gz'):
        raise ValueError('Review-excerpt streaming expects raw CSV/CSV.GZ')
    # Phase 1C assignments are authoritative. The canonical master can also
    # contain a 'split' column; keeping both creates split_x/split_y and breaks
    # m['split'] access. Never rely on an incidental master split field.
    m=master.drop(columns=['split'], errors='ignore').merge(
        splits[['film_id', 'split']], on='film_id', how='left', validate='one_to_one')
    if m['split'].isna().any(): raise ValueError('Official Phase 1C split missing on merged master')
    header=list(pd.read_csv(path,nrows=0).columns)
    key=resolve_column(pd.DataFrame(columns=header),args.review_movie_column,
                       ['id','film_id','rt_movie_id','movie_id','rotten_tomatoes_id'],
                       'raw movie key')
    text=resolve_column(pd.DataFrame(columns=header),args.review_text_column,
                        ['reviewText','review_text','text','review'], 'review text')
    reviewid=resolve_column(pd.DataFrame(columns=header),args.review_id_column,
                            ['reviewId','review_id'], 'review ID')
    mapping,id_info=resolve_master_archive_map(master,path,key,args.master_review_key,
                            Path(args.review_map) if args.review_map else None,out)
    dev=m[m.split.isin(['train','validation'])]
    corpus,c_report=aggregate_review_text(path,mapping,set(dev.film_id),out,key,text,reviewid,
                                           args.max_reviews_per_film,args.max_review_chars)
    # Score only development films; final test text is never vectorized or scored.
    d=dev[['film_id','critic_score','split']].merge(corpus,on='film_id',how='inner',validate='one_to_one')
    d=d[d.critic_score.notna()].copy()
    train=d[d.split=='train'].sort_values('film_id').copy()
    val=d[d.split=='validation'].sort_values('film_id').copy()
    if args.quick:
        train=train.head(args.quick_train).copy();val=val.head(args.quick_validation).copy()
    if len(train)<10 or len(val)<5:
        raise ValueError(f'Insufficient matched train and validation review documents: {len(train)}, {len(val)}; '
                         'check ID mapping and data availability.')
    print(f'TF-IDF review corpus: train={len(train):,}, validation={len(val):,}; '
          f'final test vectorized/scored=0',flush=True)
    vec=TfidfVectorizer(lowercase=True,strip_accents='unicode',ngram_range=(1,2),
                        min_df=(1 if args.quick else args.min_df),
                        max_df=args.max_df,max_features=(4000 if args.quick else args.max_features),
                        sublinear_tf=True,stop_words="english")
    Xtr=vec.fit_transform(train.document.tolist());Xval=vec.transform(val.document.tolist())
    ytr=train.critic_score.to_numpy(float);yv=val.critic_score.to_numpy(float)
    reg=Ridge(alpha=args.ridge_alpha,solver='lsqr')
    reg.fit(Xtr,ytr)
    pv=reg.predict(Xval)
    pred_mean=np.repeat(float(ytr.mean()),len(yv))
    metrics=[regression_metrics(yv,pred_mean,'training_mean_only','all_validation'),
             regression_metrics(yv,pv,'review_excerpt_word_tfidf_ridge','all_validation')]
    for threshold in (5,20,50):
        mask=val.reviews_in_document.to_numpy()>=threshold
        if mask.sum()>=5:
            metrics.append(regression_metrics(yv[mask],pv[mask],
                'review_excerpt_word_tfidf_ridge',f'validation_reviews_ge_{threshold}'))
    pd.DataFrame(metrics).to_csv(out/'review_tfidf_validation_metrics.csv',index=False)
    pred=val[['film_id','critic_score','reviews_in_document','eligible_unique_reviews_before_cap']].copy()
    pred['predicted_ridge_score']=pv
    pred['predicted_train_mean']=pred_mean
    pred['absolute_error_ridge']=np.abs(yv-pv)
    pred.to_csv(out/'review_tfidf_validation_predictions.csv',index=False)
    vocab=pd.DataFrame({'term':vec.get_feature_names_out(),
                        'dictionary_index':np.arange(len(vec.get_feature_names_out())),
                        'idf':vec.idf_, 'ridge_coefficient':reg.coef_})
    vocab.to_csv(out/'review_tfidf_word_dictionary.csv',index=False)
    featurecount=pd.concat([train[['film_id','reviews_in_document','eligible_unique_reviews_before_cap','split']],
                            val[['film_id','reviews_in_document','eligible_unique_reviews_before_cap','split']]])
    featurecount.to_csv(out/'review_text_support_by_film.csv',index=False)
    sparse.save_npz(out/'review_tfidf_training_features.npz',Xtr)
    sparse.save_npz(out/'review_tfidf_validation_features.npz',Xval)
    pd.Series(train.film_id.values,name='film_id').to_csv(out/'review_tfidf_train_row_order.csv',index=False)
    pd.Series(val.film_id.values,name='film_id').to_csv(out/'review_tfidf_validation_row_order.csv',index=False)
    joblib.dump({'vectorizer':vec,'regressor':reg},out/'review_tfidf_ridge_model.joblib',compress=3)
    review_predictions_scatter(yv,pv,out/'review_tfidf_validation_actual_vs_predicted.png',
                               'Review-excerpt TF-IDF Ridge: validation RT critic scores')
    review_top_terms_plot(vocab,out)
    for k in ('document',):
        if k in corpus:del corpus[k] # remove text to reduce accidental display/storage
    return {'input_review_archive':str(path),'archive_sha256':sha256_file(path),
            'mapping':id_info,'review_extraction':c_report,
            'train_films_scored':len(train),'validation_films_scored':len(val),
            'final_test_films_scored':0,'final_test_text_vectorized':False,
            'vocabulary_terms':Xtr.shape[1],'training_tfidf_shape':list(Xtr.shape),
            'training_tfidf_nonzero':Xtr.nnz,'validation_tfidf_shape':list(Xval.shape),
            'ridge_alpha':args.ridge_alpha,'ngram_range':[1,2],
            'metrics':metrics,
            'interpretation':'RETROSPECTIVE_OUTCOME_OVERLAP_REVIEWS_MAY_BE_THE_REVIEWS_USED_IN_RT_SCORE'}


def args_parser():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--repo-root',type=Path,required=True)
    ap.add_argument('--master',type=Path)
    ap.add_argument('--splits',type=Path)
    ap.add_argument('--plot-corpus',type=Path)
    ap.add_argument('--review-corpus',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--mode',choices=['all','plot','reviews'],default='all')
    ap.add_argument('--plot-text-column',default='description_text')
    ap.add_argument('--scan-raw-cache',action='store_true',
                    help='Read local cached JSON; identify separate TMDb and OMDb film synopses by exact API IDs')
    ap.add_argument('--tmdb-corpus',type=Path,help='Optional additional FILM-KEYED TMDb-only corpus')
    ap.add_argument('--omdb-corpus',type=Path,help='Optional additional FILM-KEYED OMDb-only corpus')
    ap.add_argument('--full-corpus-descriptive',action='store_true',
                    help='EXPOSES held-out test score correlations for descriptive reporting; default OFF')
    ap.add_argument('--review-movie-column',default='id')
    ap.add_argument('--review-id-column',default='reviewId')
    ap.add_argument('--review-text-column',default='reviewText')
    ap.add_argument('--master-review-key',default=None,
                    help='Explicit source key in master (e.g. rt_movie_id) matching raw review id')
    ap.add_argument('--review-map',type=Path,default=None,
                    help='Optional CSV mapping archive id to canonical film_id')
    ap.add_argument('--max-reviews-per-film',type=int,default=0,help='0=all')
    ap.add_argument('--max-review-chars',type=int,default=0,help='0=all')
    ap.add_argument('--max-features',type=int,default=20000)
    ap.add_argument('--min-df',type=int,default=3)
    ap.add_argument('--max-df',type=float,default=.95)
    ap.add_argument('--ridge-alpha',type=float,default=10.0)
    ap.add_argument('--quick',action='store_true',help='Output is a smoke test, not thesis results')
    ap.add_argument('--quick-train',type=int,default=300)
    ap.add_argument('--quick-validation',type=int,default=100)
    return ap


def main() -> None:
    args=args_parser().parse_args()
    repo=args.repo_root.expanduser().resolve()
    out=(args.output or repo/'reports'/'chapter2'/('cross_corpus_text_analysis_v01_QUICK' if args.quick else 'cross_corpus_text_analysis_v01')).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    masterpath=args.master or repo/MASTER_REL
    splitpath=args.splits or repo/SPLITS_REL
    master,splits=canonical_inputs(masterpath,splitpath)
    print('DMC CROSS CORPUS v0.1.1 (official split merge hotfix)',flush=True)
    print(f'Canonical films: {len(master):,} | output: {out}',flush=True)
    result={'version':'0.1.1','status':'NOT_COMPLETE','created_utc':utc_now(),
            'canonical_master':str(masterpath),'canonical_master_sha256':sha256_file(masterpath),
            'official_split':str(splitpath),'split_sha256':sha256_file(splitpath),
            'n_master_films':len(master),
            'official_split_population':{str(k):int(v) for k,v in splits.split.value_counts().items()},
            'quick_smoke_test_only':args.quick,
            'plot_scope':'all_descriptive' if args.full_corpus_descriptive else 'development_only',
            'final_test_not_used_to_train_or_validate_review_model':True}
    # A previous --mode all run can finish plotting and then fail in review
    # modeling. --mode reviews resumes only that step while retaining the
    # already-completed, input-hash-matched plot audit in this same output dir.
    previous_summary=out/'analysis_summary.json'
    if args.mode=='reviews' and previous_summary.exists():
        try:
            previous=json.loads(previous_summary.read_text(encoding='utf-8'))
        except (ValueError,UnicodeError,OSError):
            previous={}
        if (previous.get('canonical_master_sha256')==result['canonical_master_sha256']
            and previous.get('split_sha256')==result['split_sha256']):
            for key,val in previous.items():
                if key.startswith('plot_') or key=='raw_cache_scan':
                    result[key]=val
            if any(key.startswith('plot_sentiment_') for key in result):
                result['plot_results_reused_from_previous_run']=True
    save_json(result,out/'analysis_summary.json')
    try:
        if args.mode in ('all','plot'):
            path=args.plot_corpus or repo/PLOT_REL
            plot,info=plot_one_description_corpus(path,master,splits,out,'selected',
                     args.plot_text_column,args.full_corpus_descriptive,
                     30 if args.quick else 0)
            result['plot_sentiment_selected']=info
            result['plot_vs_existing_review_sentiment']=cross_source_review_comparison(
                     plot,repo,out,args.full_corpus_descriptive)
            scanned={}
            if args.scan_raw_cache:
                scanned,cache_summary=scan_separate_tmdb_omdb_caches(repo,master,out)
                result['raw_cache_scan']=cache_summary
            for label,other in [('tmdb',args.tmdb_corpus),('omdb',args.omdb_corpus)]:
                cache_df=scanned.get(label) if other is None else None
                if other or cache_df is not None:
                    source_path=other if other else repo/'data'/'raw'
                    _,extra=plot_one_description_corpus(source_path,master,splits,out,label,
                            None,args.full_corpus_descriptive,30 if args.quick else 0,
                            preloaded=cache_df)
                    result[f'plot_sentiment_{label}']=extra
            all_corr=[]
            for key in ('plot_sentiment_selected','plot_sentiment_tmdb','plot_sentiment_omdb'):
                if key in result:all_corr.extend(result[key]['correlations'])
            pd.DataFrame(all_corr).to_csv(out/'plot_sentiment_rt_correlations.csv',index=False)
            del plot
            save_json(result,out/'analysis_summary.json')
        if args.mode in ('all','reviews'):
            result['review_tfidf']=run_review_tfidf(args,master,splits,repo,out)
            save_json(result,out/'analysis_summary.json')
        result['status']='PASS_COMPLETED_SMOKE_TEST_NOT_THESIS' if args.quick else 'PASS_COMPLETE'
    except Exception as e:
        result['status']='FAILED_REQUIRES_CORRECTION'
        result['error']=f'{type(e).__name__}: {e}'
        save_json(result,out/'analysis_summary.json')
        raise
    save_json(result,out/'analysis_summary.json')
    lines=['DMC Chapter 2 Cross-Corpus Text Experiment v0.1.1',
           f'Status: {result["status"]}',f'Canonical films: {len(master):,}',
           'Selected plot-description TextBlob and VADER sentiment:']
    p=result.get('plot_sentiment_selected',{})
    for c in p.get('correlations',[]):
        lines.append(f'  {c["predictor"]} vs {c["outcome"]}: n={c["paired_films"]:,}, Pearson r={c["pearson_r"]}')
    r=result.get('review_tfidf',{})
    lines.append('Retrospective review-excerpt TF-IDF Ridge validation:')
    for m in r.get('metrics',[]):
        lines.append(f'  {m["model"]} {m["group"]}: n={m["n"]:,}, MAE={m["mae"]:.3f}, '
                     f'RMSE={m["rmse"]:.3f}, R2={m["r2"]:.3f}')
    lines.extend(['IMPORTANT: review excerpts overlap the RT critic-scoring process, so review TF-IDF is NOT an independent prerelease predictor.',
                  'IMPORTANT: Chapter 2.2 selected plot description corpus is TMDb-dominant; OMDb standalone counts need separate corpus input.',
                  'The frozen Phase 1C test split was not used for model fitting or validation.',
                  'Previous source files were read only, never rewritten.'])
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    main()
