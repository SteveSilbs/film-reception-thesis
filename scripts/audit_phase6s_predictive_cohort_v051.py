#!/usr/bin/env python3
"""Phase 6S v0.5.1: read-only film-ID cohort audit and optional NEW subset exports.

No analysis is refitted; if predictive cohort is smaller, S3-S5 and held-out CV
must be rerun in a separately versioned analysis. Never edit frozen artifacts.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

CANONICAL = 'data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
V02_FILMS = 'data/processed/phase6s_v02_film_sentiment.parquet'
V02_REVIEWS = 'data/processed/phase6s_v02_review_sentiment.parquet'
V04_FRAME = 'data/processed/phase6s_v04_film_analysis_features.parquet'
EXPECTED_CANONICAL = 13180
EXPECTED_SCORED = 949675


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve(root: Path, name: str) -> Path:
    p = Path(name).expanduser()
    if not p.is_absolute():
        p = root / p
    if not p.is_file():
        raise FileNotFoundError(f'Missing source: {p}')
    return p.resolve()


def read_table(path: Path, columns=None):
    import pandas as pd
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path, columns=columns)
    if path.name.lower().endswith(('.csv', '.csv.gz')):
        if columns is None:
            return pd.read_csv(path, dtype={'film_id': 'string'}, low_memory=False)
        return pd.read_csv(path, usecols=columns, dtype={c: 'string' for c in columns}, low_memory=False)
    raise ValueError(f'Unsupported input type (use .parquet, .csv or .csv.gz): {path}')


def cleaned_ids(values, source: str, require_unique=True):
    import pandas as pd
    s = pd.Series(values, dtype='string')
    if s.isna().any():
        raise ValueError(f'{source}: null film identifiers')
    s = s.str.strip()
    if s.eq('').any():
        raise ValueError(f'{source}: blank film identifiers')
    duplicate_n = int(s.duplicated().sum())
    if require_unique and duplicate_n:
        raise ValueError(f'{source}: {duplicate_n} duplicated film identifiers; provide the frozen UNIQUE cohort, not cross-validation predictions')
    return s.tolist(), duplicate_n


def source_ids(path, column, *, require_unique=True):
    df = read_table(path, [column]); ids, dups = cleaned_ids(df[column], str(path), require_unique=require_unique)
    return ids, dups


def digest_ids(ids) -> str:
    b = ''.join(x+'\n' for x in sorted(set(ids))).encode('utf-8')
    return hashlib.sha256(b).hexdigest()


def compare_sets(master, films, frame, reviews, pred):
    m,f,a,r,p = (set(x) for x in (master,films,frame,reviews,pred))
    return {
      'canonical_equals_v02_films': m == f,
      'canonical_equals_v04_frame': m == a,
      'reviews_within_canonical': r.issubset(m),
      'predictive_within_canonical': p.issubset(m),
      'canonical_equals_predictive': m == p,
      'n_canonical_not_predictive': len(m-p),
      'n_predictive_not_canonical': len(p-m),
      'n_reviews_not_predictive_unique_films': len(r-p),
      'n_predictive_films_with_text': len(r&p),
      'n_predictive_films_without_text': len(p-r),
      'n_reviews_distinct_film_ids': len(r),
      'canonical_only_ids': sorted(m-p),
      'predictive_only_ids': sorted(p-m),
    }


def check_review_count_reconciliation(v02_path: Path, v04_path: Path, review_ids):
    import pandas as pd
    expected=Counter(review_ids)
    counts={}
    for label,path in [('v02_films',v02_path),('v04_frame',v04_path)]:
        df=read_table(path,['film_id','review_count'])
        ids,_=cleaned_ids(df['film_id'],str(path))
        numeric=pd.to_numeric(df['review_count'],errors='raise')
        if numeric.isna().any() or (numeric<0).any() or not (numeric == numeric.astype('int64')).all():
            raise ValueError(f'{label}: invalid review_count values')
        count_map=dict(zip(ids, numeric.astype('int64').tolist()))
        mismatches=sum(int(n != expected.get(fid,0)) for fid,n in count_map.items())
        counts[label]={'sum':int(numeric.sum()),'mismatched_film_review_counts':mismatches}
    return counts


def _write_parquet(df, path):
    if path.exists():
        raise FileExistsError(f'Refusing to replace existing aligned output: {path}')
    df.to_parquet(path, index=False)


def run(args):
    root = Path(args.root).expanduser().resolve()
    sources = {
        'canonical_master':resolve(root,args.canonical_master),
        'v02_films':resolve(root,args.v02_films),
        'v02_reviews':resolve(root,args.v02_reviews),
        'v04_frame':resolve(root,args.v04_frame),
    }
    predicted_sources = [resolve(root,p) for p in args.predictive]
    assert predicted_sources
    if len(set(predicted_sources)) != len(predicted_sources):
        raise ValueError('A predictive source was supplied more than once')
    master,_ = source_ids(sources['canonical_master'],'film_id')
    films,_ = source_ids(sources['v02_films'],'film_id')
    frame,_ = source_ids(sources['v04_frame'],'film_id')
    reviews,_ = source_ids(sources['v02_reviews'],'film_id',require_unique=False)
    if not args.allow_other_canonical_size and len(master)!=EXPECTED_CANONICAL:
        raise ValueError(f'Expected {EXPECTED_CANONICAL} canonical films, got {len(master)}')
    if not args.allow_other_canonical_size and len(reviews)!=EXPECTED_SCORED:
        raise ValueError(f'Expected {EXPECTED_SCORED} scored reviews, got {len(reviews)}')
    predictive=[]
    parts=[]
    for p in predicted_sources:
        ids,_=source_ids(p,args.predictive_id_column)
        parts.append({'path':str(p),'rows':len(ids),'id_set_sha256':digest_ids(ids),'source_sha256':sha256(p)})
        predictive.extend(ids)
    predictive_unique, duplicates = cleaned_ids(predictive,'union of predictive files',require_unique=False)
    if duplicates and not args.allow_split_overlap:
        raise ValueError(f'{duplicates} film IDs repeated across predictive split files. Verify split manifest; use --allow-split-overlap only for intentionally overlapping prediction files.')
    result = compare_sets(master,films,frame,reviews,predictive_unique)
    review_reconciliation=check_review_count_reconciliation(sources['v02_films'],sources['v04_frame'],reviews)
    problems=[]
    if not result['canonical_equals_v02_films']: problems.append('v02 film IDs not equal canonical master')
    if not result['canonical_equals_v04_frame']: problems.append('v04 feature-frame IDs not equal canonical master')
    if not result['reviews_within_canonical']: problems.append('v02 reviews contain noncanonical film IDs')
    if not result['predictive_within_canonical']: problems.append('predictive cohort has film IDs absent from canonical master; check identifier type/source')
    if any(v['mismatched_film_review_counts'] for v in review_reconciliation.values()): problems.append('Review-level and film-level review counts do not reconcile')
    # Do not export aligned outputs unless all subset films are available and upstream is internally consistent
    status = ('HOLD_ID_INTEGRITY_MISMATCH' if problems else
              'PASS_EXACT_PREDICTIVE_ID_PARITY' if result['canonical_equals_predictive'] else
              'COHORT_SUBSET_REQUIRES_SEPARATE_REESTIMATION')
    reference_is_master = any(p == sources['canonical_master'] for p in predicted_sources)
    if reference_is_master:
        status='MASTER_SELF_COMPARISON_NOT_PREDICTIVE_PROOF' if not problems else status
    file_hashes={name:sha256(path) for name,path in sources.items()}
    report={
      'phase':'6S', 'version':'v0.5.1', 'status':status,
      'reference_warning':'Canonical master as reference only proves self-consistency, NOT actual frozen predictive-model membership.' if reference_is_master else None,
      'predictive_sources':parts,
      'predictive_id_column':args.predictive_id_column,
      'predictive_split_overlap_rows':duplicates,
      'counts':{
          'canonical_master_films':len(master), 'v02_film_rows':len(films),'v04_film_rows':len(frame),
          'v02_review_rows':len(reviews),'v02_reviews_unique_films':len(set(reviews)),
          'predictive_unique_films':len(set(predictive_unique)),
          'predictive_source_rows_sum':len(predictive),
      },
      'identifiers_sha256':{'canonical_master':digest_ids(master),'v02_films':digest_ids(films),'v04_frame':digest_ids(frame),'predictive':digest_ids(predictive_unique)},
      'comparison':{k:v for k,v in result.items() if not k.endswith('_ids')},
      'review_count_reconciliation':review_reconciliation,
      'source_sha256':file_hashes,
      'errors':problems,
      'notes':['Repeated S3/S4/S5 n_films counts are model observations, not additional films.',
               'Missing critic-review text is allowed: keep those films with review_count=0 rather than delete them.',
               'If predictive cohort differs, original v0.4/v0.5 estimates MUST NOT be described as predictive-cohort-specific.',
               'Filtered data exports are not reestimated statistical results. Refit S3-S5 and CV in a new version.',
               'Do not pool test-only prediction files with the entire modeling cohort unintentionally.'],
    }
    report_key = digest_ids(predictive_unique)[:12]
    report_dir = root/'reports'/'phase6s'/'v051_predictive_alignment'
    report_dir.mkdir(parents=True,exist_ok=True)
    report_path = report_dir/f'audit_{report_key}.json'
    mismatch_path = report_dir/f'mismatch_film_ids_{report_key}.csv'
    if not mismatch_path.exists():
        with mismatch_path.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['film_id','membership'])
            for x in result['canonical_only_ids']: w.writerow([x,'canonical_only'])
            for x in result['predictive_only_ids']: w.writerow([x,'predictive_only'])
    report['mismatch_ids_csv']=str(mismatch_path.relative_to(root))
    if args.export_matched:
        if problems: raise ValueError('Export refused: identity-integrity mismatch: '+'; '.join(problems))
        if reference_is_master: raise ValueError('Export refused: reference is the canonical master rather than verified predictive cohort.')
        dest=root/'data'/'processed'/f'phase6s_predictive_cohort_aligned_{report_key}'
        if dest.exists(): raise FileExistsError(f'Existing export folder. No overwrite permitted: {dest}')
        dest.mkdir(parents=True,exist_ok=False)
        pred_set=set(predictive_unique)
        outputs={}
        for k in ('v02_films','v02_reviews','v04_frame'):
            df=read_table(sources[k])
            # normalize both sides to string after parquet read; do not mutate inputs
            ids=df['film_id'].astype('string').str.strip()
            selected=df.loc[ids.isin(pred_set)].copy()
            expected=len(pred_set) if k!='v02_reviews' else sum(1 for x in reviews if x in pred_set)
            if len(selected)!=expected:
                raise ValueError(f'Exported row count discrepancy for {k}: {len(selected)} vs {expected}')
            dest_file=dest/f'{k}_matched_predictive.parquet'
            _write_parquet(selected,dest_file)
            outputs[k]={'path':str(dest_file.relative_to(root)),'rows':len(selected),'sha256':sha256(dest_file)}
        report['new_outputs']=outputs
        report['status']='EXPORTED_PREDICTIVE_SUBSET_NEEDS_STATISTICAL_REFIT' if not result['canonical_equals_predictive'] else 'EXPORTED_EXACT_PARITY_COPIES_NO_REFIT_NEEDED'
    # Write uniquely named JSON report. Overwriting an identical audit is permitted; no earlier Phase 6S output touched.
    report_path.write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'counts':report['counts'],'comparison':report['comparison'],'report':str(report_path),'mismatches':str(mismatch_path)},indent=2))
    return 2 if problems else 0


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root',default='.',help='DMC repository root')
    p.add_argument('--predictive',action='append',required=True,help='Authoritative frozen predictive-model cohort/split CSV or Parquet; repeat for disjoint train/val/test splits')
    p.add_argument('--predictive-id-column',default='film_id',help='Exact film key in predictive cohort source; default film_id')
    p.add_argument('--canonical-master',default=CANONICAL)
    p.add_argument('--v02-films',default=V02_FILMS)
    p.add_argument('--v02-reviews',default=V02_REVIEWS)
    p.add_argument('--v04-frame',default=V04_FRAME)
    p.add_argument('--export-matched',action='store_true',help='Write NEW filtered review/film/v04 feature Parquets; no inferential refit')
    p.add_argument('--allow-split-overlap',action='store_true',help='Allow overlapping IDs across supplied prediction files (requires manual explanation)')
    p.add_argument('--allow-other-canonical-size',action='store_true',help='For synthetic fixture testing only; not for real study')
    args=p.parse_args()
    try: sys.exit(run(args))
    except Exception as e:
        print(f'ERROR: {type(e).__name__}: {e}',file=sys.stderr)
        sys.exit(2)

if __name__=='__main__': main()
