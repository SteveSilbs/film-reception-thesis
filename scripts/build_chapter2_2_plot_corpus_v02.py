#!/usr/bin/env python3
"""Freeze a retrospective plot-text corpus from verified cached OMDb/TMDb descriptions.

No TF-IDF, modeling, API calls, raw cache modifications, or historical pre-release claims.
Requires the Chapter2.2 v0.1.1 text-cache audit module alongside this script.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd

# Use the exact reviewed v0.1.1 parser rather than inventing a second ID mapping.
try:
    import build_chapter2_2_text_cache_audit_v011 as audit
except ImportError as e:
    raise SystemExit('Missing scripts/build_chapter2_2_text_cache_audit_v011.py; extract and run audit v0.1.1 first.') from e

MASTER = audit.DEFAULT_MASTER
SPLITS = audit.DEFAULT_SPLITS
AUDIT_REPORT = 'reports/chapter2/tfidf_text_cache_audit_v011/report.json'
AUDIT_COVERAGE = 'reports/chapter2/tfidf_text_cache_audit_v011/film_text_coverage.csv'
OUT_DIR = 'reports/chapter2/tfidf_plot_corpus_v02'
CORPUS_PATH = 'data/processed/chapter2_2_plot_corpus_v02.parquet'
TARGETS_PATH = 'data/processed/chapter2_2_four_targets_v02.parquet'
# Frozen earlier v0.1.1 reader: reject silent source-parser changes.
V011_READER_SHA256 = '88f17dce304c2e538a9222232f67331a7fe7d46271b7b75c3f632ed856f55568'


def rank_source(candidate: dict) -> tuple[int, str, str, str]:
    """Frozen target-blind source preference: direct TMDb details > other TMDb > OMDb.

    Same-rank, differing text is HOLD, not arbitrary selection by length.
    """
    path = candidate['path'].replace('\\', '/')
    node = candidate.get('json_node_path', '')
    if candidate['source'] == 'tmdb_overview':
        priority = 0 if node == '$.movie_details_payload' else 1
    else:
        priority = 2
    return (priority, path, node, candidate.get('text_hash') or '')


def select_film_candidate(items: list[dict]) -> tuple[dict | None, str, int]:
    eligible = [c for c in items if c['usable'] and c['identity'] == 'payload_id']
    if not eligible:
        return None, 'missing_usable_verified_text', 0
    ranked = sorted(eligible, key=rank_source)
    best = rank_source(ranked[0])[0]
    best_rank = [c for c in ranked if rank_source(c)[0] == best]
    distinct = {c['text_hash'] for c in best_rank}
    if len(distinct) > 1:
        return None, 'hold_same_priority_conflicting_text', len(distinct)
    return ranked[0], 'selected', len(distinct)


def normalize(text: str) -> str:
    """Only whitespace normalization; no learned vocabulary or TF-IDF preprocessing."""
    return ' '.join(text.split())


def make_record(node: dict, path: Path, root: Path, nodepath: str,
                imdb_to_film: dict, tmdb_to_film: dict, min_words: int, retrieved: str | None):
    source, rejection = audit.source_candidate(node, path, imdb_to_film, tmdb_to_film, min_words)
    if not source:
        return None
    if not (source['usable'] and source['identity'] == 'payload_id'):
        return None
    keys = audit.lowered_keys(node)
    raw = keys.get('plot') if source['source'] == 'omdb_plot' else keys.get('overview')
    if not isinstance(raw, str):
        return None
    clean = normalize(raw)
    if hashlib.sha256(clean.encode('utf-8')).hexdigest() != source['text_hash']:
        raise AssertionError('Candidate text changed between normalization and hash')
    source['text'] = clean
    source['json_node_path'] = nodepath
    source['path'] = str(path.relative_to(root)).replace('\\', '/')
    source['retrieved_at_utc'] = retrieved  # Cache retrieval timestamp, NOT film pre-release provenance
    return source


def leaf_identifiers_consistent(source: dict, row: pd.Series) -> bool:
    """Keep explicit movie-id and IMDb-id mapping via v0.1.1; inspect crosswalk integrity."""
    return source['film_id'] == row['film_id']


def scan_cache(root: Path, imdb_to_film: dict, tmdb_to_film: dict, min_words: int, max_json_bytes: int):
    paths = []
    for rel in ('data/raw', 'data/processed', 'data/interim'):
        folder = root / rel
        if folder.is_dir():
            paths.extend(p for p in folder.rglob('*') if p.is_file() and p.name.lower().endswith(audit.EXTENSIONS))
    paths.sort()
    candidates = defaultdict(list)
    stats = Counter()
    for index, path in enumerate(paths, 1):
        stats['files_scanned'] += 1
        try:
            for payload in audit.read_json_documents(path, max_json_bytes):
                stats['json_objects_scanned'] += 1
                wrapper = audit.lowered_keys(payload)
                retrieved = None
                for field in audit.DATE_KEYS:
                    date = audit.string_id(wrapper.get(field))
                    if date is not None:
                        retrieved = date
                        break
                for node, nodepath in audit.traverse_json(payload):
                    r = make_record(node, path, root, nodepath, imdb_to_film, tmdb_to_film, min_words, retrieved)
                    if r:
                        candidates[r['film_id']].append(r)
                        stats['eligible_nodes'] += 1
        except Exception as e:
            stats['unreadable_or_oversized_files'] += 1
            if stats['unreadable_or_oversized_files'] <= 10:
                print(f'WARNING: skipped {path.relative_to(root)}: {type(e).__name__}: {e}', file=sys.stderr)
        if index % 5000 == 0:
            print(f'Scanned {index:,}/{len(paths):,} cached JSON-like files...', flush=True)
    return candidates, stats


def build_frames(master: pd.DataFrame, split_map: dict, candidates: dict):
    corpus, targets, decisions = [], [], []
    for r in master.itertuples(index=False):
        fid = audit.string_id(r.film_id)
        chosen, decision, n_at_best = select_film_candidate(candidates.get(fid, []))
        descriptions = candidates.get(fid, [])
        conflict_sources = {src: len({c['text_hash'] for c in descriptions if c['source'] == src})
                            for src in ('tmdb_overview', 'omdb_plot')}
        source_conflict = max(conflict_sources.values(), default=0) > 1
        scores = float(r.audience_score) - float(r.critic_score)
        split = split_map[fid]
        corpus.append({
            'film_id': fid, 'imdb_id': audit.string_id(r.imdb_id),
            'tmdb_movie_id_release': audit.numeric_id(r.tmdb_movie_id_release),
            'split': split, 'description_text': chosen['text'] if chosen else None,
            'description_source': chosen['source'] if chosen else None,
            'source_json_path': chosen['path'] if chosen else None,
            'source_json_node': chosen['json_node_path'] if chosen else None,
            'description_sha256': chosen['text_hash'] if chosen else None,
            'description_words': chosen['words'] if chosen else 0,
            'cache_retrieved_at_utc': chosen['retrieved_at_utc'] if chosen else None,
            'has_text': bool(chosen), 'decision': decision,
            'source_conflict_flag': bool(source_conflict),
            'leakage_keyword_hint': bool(chosen['leakage_hint']) if chosen else False,
            'historically_prerelease_verified': False,
        })
        targets.append({
            'film_id': fid, 'split': split,
            'critic_score': float(r.critic_score),
            'audience_score': float(r.audience_score),
            'signed_gap_audience_minus_critic': scores,
            'absolute_gap': abs(scores),
        })
        decisions.append({'film_id': fid, 'split': split, 'decision': decision,
                          'selected_source': chosen['source'] if chosen else '',
                          'selected_json_node': chosen['json_node_path'] if chosen else '',
                          'source_conflict_flag': source_conflict,
                          'same_rank_conflict_count': n_at_best,
                          'tmdb_unique_usable_texts': conflict_sources['tmdb_overview'],
                          'omdb_unique_usable_texts': conflict_sources['omdb_plot']})
    return pd.DataFrame(corpus), pd.DataFrame(targets), pd.DataFrame(decisions)


def strict_match_coverage(corpus: pd.DataFrame, coverage: pd.DataFrame, expected: int = 13180):
    if len(corpus) != expected or len(coverage) != expected:
        raise ValueError('13,180 row invariant failed')
    if corpus.film_id.duplicated().any() or coverage.film_id.duplicated().any():
        raise ValueError('Duplicate film_id in corpus or v0.1.1 coverage')
    if set(corpus.film_id) != set(coverage.film_id):
        raise ValueError('Film ID membership differs from v0.1.1 coverage')
    both = corpus[['film_id','has_text']].merge(
        coverage[['film_id', 'either_usable_verified']], on='film_id', validate='one_to_one')
    extraneous = both.loc[both.has_text & ~both.either_usable_verified.astype(bool)]
    if not extraneous.empty:
        raise ValueError('Selected text not verified in v0.1.1 coverage')
    # Selection may legitimately HOLD a same-priority conflict; it must not inflate coverage.
    return int((~both.has_text & both.either_usable_verified.astype(bool)).sum())


def sha256_file(path: Path) -> str:
    return audit.sha256_path(path)


def run(root: Path, out_dir: str = OUT_DIR, corpus_path: str = CORPUS_PATH,
        targets_path: str = TARGETS_PATH, overwrite: bool = False, expected_films: int = 13180):
    reader_file = Path(audit.__file__).resolve()
    if sha256_file(reader_file) != V011_READER_SHA256:
        raise ValueError('v0.1.1 source parser changed; restore the original audited script before proceeding')
    master_path, split_path = root / MASTER, root / SPLITS
    audit_report_path, coverage_path = root / AUDIT_REPORT, root / AUDIT_COVERAGE
    upstream = json.loads(audit_report_path.read_text(encoding='utf-8'))
    if upstream.get('version') != 'v0.1.1' or upstream.get('counts',{}).get('master_films') != expected_films:
        raise ValueError('Unexpected or incomplete v0.1.1 cache audit')
    if upstream['input']['canonical_master_sha256'] != sha256_file(master_path):
        raise ValueError('Canonical master changed since v0.1.1 audit')
    if upstream['input']['split_sha256'] != sha256_file(split_path):
        raise ValueError('Frozen split file changed since v0.1.1 audit')
    out, corpus_file, target_file = root / out_dir, root / corpus_path, root / targets_path
    products = [corpus_file, target_file, out/'report.json', out/'source_decisions.csv', out/'missing_films.csv', out/'split_corpus_coverage.csv']
    if any(p.exists() for p in products) and not overwrite:
        raise FileExistsError('v0.2 output already exists; use --overwrite-only-v02 to replace only v0.2 outputs')
    master, imdb_to_film, tmdb_to_film, amb_imdb, amb_tmdb = audit.load_master(master_path)
    if amb_imdb or amb_tmdb or len(master) != expected_films:
        raise ValueError('Ambiguous external IDs or unexpected canonical population')
    split_map, split_info = audit.split_values(split_path, set(master.film_id))
    if not split_info.get('available') or set(split_map.values()) != {'train','validation','test'}:
        raise ValueError('Frozen train/validation/test split unavailable')
    coverage = pd.read_csv(coverage_path, dtype={'film_id': str})
    candidates, stats = scan_cache(root, imdb_to_film, tmdb_to_film,
                                   min_words=upstream['parameters']['min_words'],
                                   max_json_bytes=upstream['parameters']['max_json_bytes'])
    corpus, targets, decisions = build_frames(master, split_map, candidates)
    held_usable = strict_match_coverage(corpus, coverage, expected_films)
    if set(corpus.film_id) != set(master.film_id) or set(targets.film_id) != set(master.film_id):
        raise ValueError('Corpus and target film IDs not identical to canonical master')
    for target in ('critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap'):
        if targets[target].isna().any():
            raise ValueError('Missing four-target values')
    if not (targets.signed_gap_audience_minus_critic == targets.audience_score-targets.critic_score).all():
        raise ValueError('Signed gap reconciliation failed')
    if not (targets.absolute_gap == targets.signed_gap_audience_minus_critic.abs()).all():
        raise ValueError('Absolute gap reconciliation failed')
    out.mkdir(parents=True, exist_ok=True)
    corpus_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(corpus_file, index=False)
    targets.to_parquet(target_file, index=False)
    decisions.to_csv(out/'source_decisions.csv', index=False)
    missing = corpus.loc[~corpus.has_text, ['film_id','imdb_id','split','decision']]
    missing.to_csv(out/'missing_films.csv', index=False)
    split_summary = corpus.groupby('split').agg(
        canonical_films=('film_id','count'), films_with_text=('has_text','sum'),
        conflict_flags=('source_conflict_flag','sum')).reset_index()
    split_summary['missing_text'] = split_summary['canonical_films']-split_summary['films_with_text']
    split_summary.to_csv(out/'split_corpus_coverage.csv', index=False)
    report = {
      'phase':'chapter2_2_tfidf_plot_corpus', 'version':'v0.2',
      'status':'PASS_V02_RETROSPECTIVE_CORPUS_NOT_PRERELEASE_CERTIFIED' if corpus.has_text.any() and not corpus.leakage_keyword_hint.any() else 'HOLD_REVIEW_SELECTED_DESCRIPTION_TEXT',
      'interpretation':'Retrospective text-as-observed-in-cache; NOT certified historical pre-release text',
      'counts':{'canonical_films':len(corpus),'selected_text_films':int(corpus.has_text.sum()),
                'missing_or_held_films':len(missing),
                'v011_usable_films':upstream['counts']['either_usable_films'],
                'usable_held_due_same_rank_conflict':held_usable,
                'omdb_selected':int((corpus.description_source=='omdb_plot').sum()),
                'tmdb_selected':int((corpus.description_source=='tmdb_overview').sum()),
                'source_conflict_flags':int(corpus.source_conflict_flag.sum()),
                'selected_keyword_leakage_hints':int(corpus.leakage_keyword_hint.sum()),
                'selected_with_cache_retrieval_timestamp':int(corpus.cache_retrieved_at_utc.notna().sum())},
      'split_coverage':split_summary.to_dict(orient='records'),
      'scan_counts':dict(stats), 'source_priority':'TMDb direct movie-details payload > other verified TMDb overview > verified OMDb plot; same priority conflict HOLD',
      'upstream_sha256':{'canonical_master':sha256_file(master_path), 'frozen_splits':sha256_file(split_path),
                         'v011_audit_report':sha256_file(audit_report_path), 'v011_coverage_csv':sha256_file(coverage_path)},
      'outputs':{'corpus_parquet':corpus_path,'targets_parquet':targets_path,
                 'source_decisions':str((out/'source_decisions.csv').relative_to(root)).replace('\\','/'),
                 'missing_films':str((out/'missing_films.csv').relative_to(root)).replace('\\','/'),
                 'split_summary':str((out/'split_corpus_coverage.csv').relative_to(root)).replace('\\','/')},
      'limitations':['No human or historical verification that any cached description existed before release.',
                      'Cache retrieval date, if present, is not proof of pre-release text availability.',
                      'Keyword filters are advisory, not a complete leakage check.',
                      'No TF-IDF or regression fitted; outputs do not change frozen predictive models.',
                      'Text Parquet contains third-party description content: keep local and observe source licensing.'],
    }
    report['output_sha256']={p.name:sha256_file(p) for p in products if p.exists() and p.name != 'report.json'}
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'], 'counts':report['counts'], 'split_coverage':report['split_coverage'],
                      'report':str(out/'report.json')}, indent=2))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--overwrite-only-v02',action='store_true')
    p.add_argument('--expected-films',type=int,default=13180)
    args=p.parse_args(argv)
    try:
        report=run(Path(args.root).resolve(), overwrite=args.overwrite_only_v02, expected_films=args.expected_films)
    except Exception as e:
        print(f'CORPUS_BUILD_FAILED: {type(e).__name__}: {e}',file=sys.stderr)
        return 2
    return 0 if report['status'].startswith('PASS_') else 1

if __name__=='__main__':
    raise SystemExit(main())
