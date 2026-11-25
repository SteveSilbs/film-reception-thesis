#!/usr/bin/env python3
"""Film-level word TF-IDF -> TruncatedSVD/true PCA -> Ridge RT score validation.

No test-set predictions or test-set scores are produced. All feature fitting uses train only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from scipy import sparse

TEXT_CANDIDATES = [
    'description_text', 'selected_text', 'selected_plot_text', 'plot_text', 'plot_description',
    'plot_overview', 'selected_plot', 'overview', 'plot', 'synopsis',
    'description', 'text', 'film_text', 'model_text', 'combined_text',
]
REVIEW_CANDIDATES = [
    'review_text', 'review_content', 'review', 'full_review', 'content', 'text',
]
SPLIT_CANDIDATES = [
    'split', 'split_assignment', 'temporal_split', 'data_split',
    'phase1c_split', 'partition', 'subset', 'set', 'assignment',
]


def read_table(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith('.parquet'):
        return pd.read_parquet(path)
    if name.endswith('.csv') or name.endswith('.csv.gz'):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f'Unsupported file type: {path} (need parquet, csv, or csv.gz)')


def find_input(repo: Path, which: str) -> Path:
    patterns = (
        ['*plot*corpus*v02*.parquet', '*plot*corpus*v02*.csv', '*plot*corpus*.parquet', '*plot*corpus*.csv']
        if which == 'plot' else
        ['*phase6s*review*.parquet', '*phase6s*review*.csv.gz', '*phase6s*review*.csv']
        if which == 'reviews' else
        ['*temporal*split*assignments*.parquet', '*temporal*split*assignments*.csv',
         '*phase1c*split*.parquet', '*phase1c*split*.csv']
    )
    for pattern in patterns:
        found = []
        for base in (repo / 'data', repo / 'reports'):
            if base.exists():
                found.extend(p for p in base.rglob(pattern) if p.is_file())
        if found:
            found.sort(key=lambda p: (len(p.parts), str(p).lower()))
            if len(found) > 1:
                print(f'WARNING: Multiple {which} input candidates; chose {found[0]}')
                print('         Pass --corpus or --splits explicitly to override.')
            return found[0]
    flag = '--splits' if which == 'splits' else '--corpus'
    raise FileNotFoundError(
        f'Could not auto-discover {which} input under {repo / "data"} or {repo / "reports"}. '
        f'Provide an explicit file path using {flag}.'
    )


def choose_col(df: pd.DataFrame, preferred: str | None, choices: list[str], kind: str) -> str:
    if preferred:
        if preferred not in df.columns:
            raise ValueError(f'{kind} column {preferred!r} not found. Available: {list(df.columns)}')
        return preferred
    norm = {str(k).strip().lower(): str(k) for k in df.columns}
    for name in choices:
        if name in norm:
            return norm[name]
    raise ValueError(f'No recognizable {kind} column. Available: {list(df.columns)}. '
                     f'Pass --{kind}-column explicitly.')


def clean_id(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if 'film_id' not in df.columns:
        raise ValueError(f'{source} lacks film_id. Columns: {list(df.columns)}')
    df = df.copy()
    df['film_id'] = df['film_id'].astype('string').str.strip()
    df = df[df['film_id'].notna() & (df['film_id'] != '')].copy()
    return df


def make_corpus(raw: pd.DataFrame, source: str, text_column: str | None,
                max_reviews_per_film: int, max_chars_per_film: int) -> tuple[pd.DataFrame, str]:
    raw = clean_id(raw, 'corpus')
    column = choose_col(raw, text_column,
                        REVIEW_CANDIDATES if source == 'reviews' else TEXT_CANDIDATES, 'text')
    raw['document'] = raw[column].fillna('').astype(str).str.strip()
    raw = raw[raw['document'].str.len() > 0].copy()
    if source == 'reviews':
        # Preserve source order deterministically. The cap limits concatenated document size.
        raw = raw.groupby('film_id', sort=False, group_keys=False).head(max_reviews_per_film)
        docs = (raw.groupby('film_id', sort=False)['document']
                .agg(' '.join).reset_index())
        docs['document'] = docs['document'].str.slice(0, max_chars_per_film)
    else:
        conflicts = raw.groupby('film_id')['document'].nunique()
        if (conflicts > 1).any():
            sample = conflicts[conflicts > 1].head(5).index.tolist()
            raise ValueError(f'Plot corpus has multiple DIFFERENT documents for film_id: {sample}; '
                             'resolve source choice before modeling.')
        docs = raw[['film_id', 'document']].drop_duplicates('film_id')
        docs['document'] = docs['document'].str.slice(0, max_chars_per_film)
    return docs, column


def standardize_split(value: object) -> str | None:
    if pd.isna(value):
        return None
    txt = str(value).lower().strip().replace(' ', '_').replace('-', '_')
    if txt in {'train', 'training', 'train_oof', 'train_cv', 'development_train', '0'}:
        return 'train'
    if txt in {'validation', 'valid', 'val', 'development_validation', 'dev', '1'}:
        return 'validation'
    if txt in {'test', 'final_test', 'heldout_test', 'holdout', 'held_out_test', '2'}:
        return 'test'
    return None


def load_split(raw: pd.DataFrame, field: str | None) -> pd.DataFrame:
    raw = clean_id(raw, 'split assignments')
    split_col = choose_col(raw, field, SPLIT_CANDIDATES, 'split')
    result = raw[['film_id', split_col]].copy()
    result['split'] = result[split_col].map(standardize_split)
    bad = result.loc[result['split'].isna(), split_col].dropna().astype(str).unique().tolist()
    if bad:
        raise ValueError(f'Unrecognized split values: {bad[:12]}. Valid: train/validation/test. '
                         'Specify the correct split column with --split-column.')
    if result.groupby('film_id')['split'].nunique().gt(1).any():
        raise ValueError('Split assignments give conflicting splits for some film IDs.')
    result = result[['film_id', 'split']].drop_duplicates('film_id')
    return result


def derived_temporal_split(frame: pd.DataFrame, year_col: str) -> pd.DataFrame:
    # Explicit opt-in only. Not the canonical Phase 1C split.
    if year_col not in frame.columns:
        raise ValueError(f'Year column {year_col!r} not available for derived split.')
    work = frame[['film_id', year_col]].copy()
    work['_year'] = pd.to_numeric(work[year_col], errors='coerce')
    if work['_year'].isna().any():
        raise ValueError('Cannot derive chronological split: some release years are missing.')
    work = work.sort_values(['_year', 'film_id']).reset_index(drop=True)
    n = len(work)
    work['split'] = 'test'
    work.loc[:int(n * .70)-1, 'split'] = 'train'
    work.loc[int(n * .70):int(n * .85)-1, 'split'] = 'validation'
    return work[['film_id', 'split']]


def score(y: np.ndarray, pred: np.ndarray, label: str) -> dict:
    return {
        'model': label, 'n': int(len(y)),
        'mae': float(mean_absolute_error(y, pred)),
        'rmse': float(np.sqrt(mean_squared_error(y, pred))),
        'r2': float(r2_score(y, pred)),
        'pearson_r': float(np.corrcoef(y, pred)[0, 1]) if len(y) > 2 and np.std(pred) > 0 else None,
    }


def write_plots(out: Path, y: np.ndarray, predictions: dict[str, np.ndarray],
                exp_var: np.ndarray, terms: pd.DataFrame, method: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for label, pred in predictions.items():
        ax.scatter(y, pred, alpha=.18, s=12, label=label)
    ax.plot([0, 100], [0, 100], '--', linewidth=1, label='Perfect prediction')
    ax.set(xlabel='Observed RT critic score', ylabel='Predicted critic score',
           title='Validation only: word TF-IDF score predictions', xlim=(-2, 102), ylim=(-10, 110))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'validation_observed_vs_predicted.png', dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(np.arange(1, len(exp_var) + 1), np.cumsum(exp_var), linewidth=1.5)
    ax.set(xlabel=f'{method} components retained', ylabel='Cumulative explained variance ratio',
           title=f'{method} dimensionality reduction — train set only')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'component_cumulative_explained_variance.png', dpi=220)
    plt.close(fig)

    show = pd.concat([
        terms.loc[terms['rank_type'] == 'positive'].head(10),
        terms.loc[terms['rank_type'] == 'negative'].head(10)
    ], ignore_index=True).sort_values('model_word_weight')
    fig, ax = plt.subplots(figsize=(9, 6.3))
    ax.barh(show['term'].astype(str), show['model_word_weight'])
    ax.set(xlabel='Approximate model weight in TF-IDF term space',
           title='Strongest positive/negative term associations (exploratory)')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'top_predictive_terms.png', dpi=220)
    plt.close(fig)


def execute(args: argparse.Namespace) -> dict:
    repo = Path(args.repo_root).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f'Invalid repository root: {repo}')
    out = Path(args.output).expanduser().resolve() if args.output else (
        repo / 'reports' / 'chapter2' / 'word_tfidf_dim_reduction_v01' / f'{args.source}_{args.reducer}')
    out.mkdir(parents=True, exist_ok=True)

    master_path = Path(args.master) if args.master else (
        repo / 'data' / 'processed' /
        'dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
    corpus_path = Path(args.corpus) if args.corpus else find_input(repo, args.source)
    print(f'Master       : {master_path}', flush=True)
    print(f'Corpus ({args.source}): {corpus_path}', flush=True)
    print(f'Output       : {out}', flush=True)
    master = clean_id(read_table(master_path), 'master')
    if 'critic_score' not in master:
        raise ValueError('Master needs critic_score column.')
    if master['film_id'].duplicated().any():
        raise ValueError('Master film_id is not unique.')
    master['critic_score'] = pd.to_numeric(master['critic_score'], errors='coerce')
    if master['critic_score'].notna().any() and not master.loc[master['critic_score'].notna(), 'critic_score'].between(0, 100).all():
        raise ValueError('critic_score outside [0,100] found.')
    corpus, text_col = make_corpus(read_table(corpus_path), args.source,
                                   args.text_column, args.max_reviews_per_film,
                                   args.max_chars_per_film)

    if args.derived_temporal_split:
        year_col = choose_col(master, args.year_column, ['release_year', 'year', 'film_year'], 'year')
        splits = derived_temporal_split(master, year_col)
        split_source = 'DERIVED_NONCANONICAL_70_15_15'
    else:
        split_path = Path(args.splits) if args.splits else find_input(repo, 'splits')
        print(f'Official split: {split_path}', flush=True)
        splits = load_split(read_table(split_path), args.split_column)
        split_source = str(split_path)

    data = (master[['film_id', 'critic_score']]
            .merge(corpus, on='film_id', how='inner', validate='one_to_one')
            .merge(splits, on='film_id', how='left', validate='one_to_one'))
    if data['split'].isna().any():
        raise ValueError(f'{data["split"].isna().sum()} corpus films have no canonical split. '
                         'Correct the split input; do not assign them implicitly.')
    data = data[data['critic_score'].notna()].copy()
    tr = data.loc[data['split'] == 'train']
    val = data.loc[data['split'] == 'validation']
    tst = data.loc[data['split'] == 'test']
    if len(tr) < 20 or len(val) < 5:
        raise ValueError(f'Insufficient train/validation films: train={len(tr)}, val={len(val)}')
    print(f'Paired documents: train={len(tr):,}, validation={len(val):,}, '
          f'heldout-test={len(tst):,} (NOT evaluated)', flush=True)

    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents='unicode', stop_words="english",
        ngram_range=(1, 2), min_df=args.min_df, max_df=args.max_df,
        max_features=args.max_features, sublinear_tf=True, dtype=np.float32,
        token_pattern=r'(?u)\b\w\w+\b',
    )
    Xtr = vectorizer.fit_transform(tr['document'].tolist())
    Xval = vectorizer.transform(val['document'].tolist())
    ytr = tr['critic_score'].to_numpy(dtype=np.float64)
    yval = val['critic_score'].to_numpy(dtype=np.float64)
    vocab = vectorizer.get_feature_names_out()
    # Save the actual high-dimensional sparse feature vectors and their film-index mapping.
    sparse.save_npz(out / 'train_word_tfidf_sparse.npz', Xtr, compressed=True)
    sparse.save_npz(out / 'validation_word_tfidf_sparse.npz', Xval, compressed=True)
    tr[['film_id']].to_csv(out / 'train_vector_row_ids.csv', index=False)
    val[['film_id']].to_csv(out / 'validation_vector_row_ids.csv', index=False)
    pd.DataFrame({'vocabulary_index': np.arange(len(vocab)),
                  'term': vocab, 'idf_train_only': vectorizer.idf_,
                  'train_document_frequency': np.asarray(Xtr.getnnz(axis=0)).ravel()
                 }).to_csv(out / 'word_dictionary.csv', index=False)
    print(f'Sparse word dictionary: {len(vocab):,} unigrams/bigrams; '
          f'train TF-IDF matrix {Xtr.shape}; {Xtr.nnz:,} nonzero entries', flush=True)
    if Xtr.shape[1] < 3:
        raise ValueError('Insufficient vocabulary. Lower --min-df or supply more documents.')
    k = min(args.n_components, Xtr.shape[0]-1, Xtr.shape[1]-1)
    if k < 2:
        raise ValueError('Not enough documents/terms for reduction.')
    reducer_name = 'TruncatedSVD/LSA' if args.reducer == 'svd' else 'PCA (centered)'
    if args.reducer == 'pca':
        required_gb = (Xtr.shape[0] + Xval.shape[0]) * Xtr.shape[1] * 4 / (1024 ** 3)
        if required_gb > args.max_dense_gb:
            raise MemoryError(f'True PCA requires densifying TF-IDF (~{required_gb:.2f} GiB just '
                              f'for train+validation matrices). Limit set to {args.max_dense_gb} GiB. '
                              'Use --reducer svd (recommended), or lower --max-features '
                              'substantially and adjust --max-dense-gb.')
        reducer = PCA(n_components=k, random_state=args.seed, svd_solver='randomized')
        Ztr = reducer.fit_transform(Xtr.toarray())
        Zval = reducer.transform(Xval.toarray())
    else:
        reducer = TruncatedSVD(n_components=k, random_state=args.seed, n_iter=5)
        Ztr = reducer.fit_transform(Xtr)
        Zval = reducer.transform(Xval)
    print(f'Reduction: {reducer_name}; {Xtr.shape[1]:,} terms -> {k} components; '
          f'cumulative variance={sum(reducer.explained_variance_ratio_):.3f}', flush=True)

    scaler = StandardScaler()
    Ztr_scaled = scaler.fit_transform(Ztr)
    Zval_scaled = scaler.transform(Zval)
    reduced_model = Ridge(alpha=args.alpha, solver='lsqr')
    reduced_model.fit(Ztr_scaled, ytr)
    reduced_pred = np.clip(reduced_model.predict(Zval_scaled), 0, 100)
    baseline = Ridge(alpha=args.alpha, solver='lsqr')
    baseline.fit(Xtr, ytr)
    baseline_pred = np.clip(baseline.predict(Xval), 0, 100)
    mean_pred = np.full(len(yval), np.mean(ytr))

    metrics = pd.DataFrame([
        score(yval, mean_pred, 'train_mean_only'),
        score(yval, baseline_pred, 'word_tfidf_ridge_no_reduction'),
        score(yval, reduced_pred, f'word_tfidf_{args.reducer}_ridge'),
    ])
    metrics.to_csv(out / 'validation_metrics.csv', index=False)
    for row in metrics.to_dict('records'):
        print(f'VALIDATION {row["model"]}: MAE={row["mae"]:.3f}, '
              f'RMSE={row["rmse"]:.3f}, R2={row["r2"]:.3f}', flush=True)

    preds = val[['film_id', 'critic_score']].rename(columns={'critic_score': 'observed_critic_score'}).copy()
    preds['predicted_mean_only'] = mean_pred
    preds['predicted_word_tfidf'] = baseline_pred
    preds[f'predicted_{args.reducer}'] = reduced_pred
    preds.to_csv(out / 'validation_predictions.csv', index=False)

    # Transform Ridge coefficients back through the scaler and reduction basis.
    component_weights = reduced_model.coef_ / scaler.scale_
    approx_term_weights = reducer.components_.T @ component_weights
    dfreq = np.asarray(Xtr.getnnz(axis=0)).ravel()
    records = []
    for direction, order in (
        ('positive', np.argsort(-approx_term_weights)[:args.top_terms]),
        ('negative', np.argsort(approx_term_weights)[:args.top_terms]),
    ):
        for rank, idx in enumerate(order, 1):
            records.append({'rank_type': direction, 'rank': rank, 'term': vocab[idx],
                            'model_word_weight': float(approx_term_weights[idx]),
                            'train_document_frequency': int(dfreq[idx])})
    terms = pd.DataFrame(records)
    terms.to_csv(out / 'reduced_model_top_terms.csv', index=False)

    comp_rows = []
    for c in range(min(k, args.components_to_report)):
        comp = reducer.components_[c]
        for pole, inds in [
            ('positive', np.argsort(-comp)[:10]),
            ('negative', np.argsort(comp)[:10]),
        ]:
            for rank, idx in enumerate(inds, 1):
                comp_rows.append({'component': c + 1, 'direction': pole, 'rank': rank,
                                  'term': vocab[idx], 'loading': float(comp[idx]),
                                  'explained_variance_ratio': float(reducer.explained_variance_ratio_[c]),
                                  'ridge_weight_after_unscaling': float(component_weights[c])})
    pd.DataFrame(comp_rows).to_csv(out / 'component_top_words.csv', index=False)
    pd.DataFrame({'component': np.arange(1, k + 1),
                  'explained_variance_ratio': reducer.explained_variance_ratio_,
                  'cumulative_explained_variance_ratio': np.cumsum(reducer.explained_variance_ratio_),
                  'ridge_weight_after_unscaling': component_weights,
                 }).to_csv(out / 'component_summary.csv', index=False)

    write_plots(out, yval, {'Sparse TF-IDF Ridge': baseline_pred,
                            f'{reducer_name} + Ridge': reduced_pred},
                reducer.explained_variance_ratio_, terms, reducer_name)

    provenance = (
        'Retrospective plot summaries: plot description availability at theatrical release '
        'has NOT been established; do not describe this experiment as prerelease prediction.'
        if args.source == 'plot' else
        'Post-release REVIEW TEXT: reviews may overlap with those underlying RT critic_score; '
        'this is a reconstruction/association task, not independent prerelease prediction.'
    )
    manifest = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'source': args.source, 'corpus_source_file': str(corpus_path),
        'corpus_text_column': text_col, 'master_source_file': str(master_path),
        'split_source': split_source, 'split_train_film_count': len(tr),
        'split_validation_film_count': len(val), 'split_test_films_not_evaluated': len(tst),
        'vocabulary_size': len(vocab), 'train_matrix_shape': list(Xtr.shape),
        'train_matrix_nonzero': int(Xtr.nnz), 'reducer': reducer_name,
        'requested_components': args.n_components, 'components_used': k,
        'train_cumulative_explained_variance': float(sum(reducer.explained_variance_ratio_)),
        'feature_extraction_train_only': True, 'test_ids_or_metrics_exported': False,
        'provenance_warning': provenance, 'metrics': metrics.to_dict('records'),
        'notes': [
            'Unsupervised SVD/PCA components maximize representation variation, NOT correlation with critic score.',
            'Word weights are approximate linear model associations; not causal or isolated keyword effects.',
            'Compare validation MAE to the direct sparse Ridge baseline before claiming reduction improves prediction.',
        ]
    }
    (out / 'analysis_summary.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with (out / 'analysis_summary.txt').open('w', encoding='utf-8') as f:
        f.write(f'Film-level word TF-IDF -> {reducer_name} -> Ridge regression\n')
        f.write(f'Train {len(tr):,}; validation {len(val):,}; untouched test {len(tst):,}\n')
        f.write(f'Vocabulary {len(vocab):,}; latent components {k}\n')
        f.write(f'Provenance: {provenance}\n')
        f.write(metrics.to_string(index=False, float_format=lambda x: f'{x:.4f}') + '\n')
    if not args.no_model_dump:
        joblib.dump({'tfidf_vectorizer': vectorizer, 'reducer': reducer,
                     'scaler': scaler, 'reduced_ridge': reduced_model,
                     'sparse_ridge_baseline': baseline, 'manifest': manifest},
                    out / 'trained_validation_models.joblib', compress=3)
    print(f'DONE: {out}\nTEST LEFT UNTOUCHED. {provenance}', flush=True)
    return manifest


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', required=True)
    parser.add_argument('--master', help='Master parquet/csv (default: known v051 path)')
    parser.add_argument('--corpus', help='Document corpus parquet/csv; otherwise auto-discover')
    parser.add_argument('--source', choices=['plot', 'reviews'], default='plot',
                        help='plot = TMDb/OMDb descriptions; reviews = review text aggregated by film')
    parser.add_argument('--text-column', help='Explicit corpus text column')
    parser.add_argument('--splits', help='Canonical Phase 1C film split file')
    parser.add_argument('--split-column', help='Explicit canonical split column')
    parser.add_argument('--derived-temporal-split', action='store_true',
                        help='Opt-in NONCANONICAL chronological 70/15/15 split if canonical unavailable')
    parser.add_argument('--year-column', help='Release-year column for optional derived split')
    parser.add_argument('--output', help='Output folder; defaults under reports/chapter2')
    parser.add_argument('--reducer', choices=['svd', 'pca'], default='svd',
                        help='svd (recommended sparse LSA); pca = centered dense, memory guarded')
    parser.add_argument('--n-components', type=int, default=100)
    parser.add_argument('--max-features', type=int, default=20000)
    parser.add_argument('--min-df', type=int, default=3)
    parser.add_argument('--max-df', type=float, default=.95)
    parser.add_argument('--alpha', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-dense-gb', type=float, default=.5)
    parser.add_argument('--max-reviews-per-film', type=int, default=20)
    parser.add_argument('--max-chars-per-film', type=int, default=20000)
    parser.add_argument('--top-terms', type=int, default=75)
    parser.add_argument('--components-to-report', type=int, default=20)
    parser.add_argument('--no-model-dump', action='store_true')
    result = parser.parse_args(argv)
    if min(result.n_components, result.max_features, result.min_df, result.top_terms,
           result.max_reviews_per_film, result.max_chars_per_film) < 1:
        parser.error('positive component, vocabulary, and corpus-size arguments required')
    if not (0 < result.max_df <= 1):
        parser.error('--max-df must be a fraction in (0, 1]')
    return result


if __name__ == '__main__':
    execute(parse_args())
