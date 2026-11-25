#!/usr/bin/env python3
"""DMC v0.2: training-CV comparison of sparse word TF-IDF, SVD, and f_regression selection.

No final-test transforms, predictions or test outcome evaluation. Retrospective plots only.
Requires numpy, pandas, scipy, scikit-learn, matplotlib and pyarrow for parquet inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import f_regression, r_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

DEFAULT_MASTER = 'dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
DEFAULT_CORPUS = 'chapter2_2_plot_corpus_v02.parquet'
DEFAULT_SPLITS = 'phase1c_temporal_split_assignments_v01.parquet'
SPLIT_FIELDS = ['split', 'split_assignment', 'temporal_split', 'data_split', 'phase1c_split',
                'partition', 'subset', 'set', 'assignment']
TEXT_FIELDS = ['description_text', 'selected_text', 'plot_text', 'overview', 'plot', 'synopsis']


def read_table(path: Path) -> pd.DataFrame:
    if path.name.lower().endswith('.parquet'):
        return pd.read_parquet(path)
    if path.name.lower().endswith(('.csv', '.csv.gz')):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f'Unsupported input: {path}; expected parquet, CSV, or CSV.GZ')


def select_field(df: pd.DataFrame, explicit: str | None, choices: list[str], label: str) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f'{label} column {explicit!r} missing; columns={list(df.columns)}')
        return explicit
    lookup = {str(x).lower().strip(): str(x) for x in df.columns}
    for candidate in choices:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(f'No recognized {label} column; columns={list(df.columns)}')


def clean_id(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if 'film_id' not in frame.columns:
        raise ValueError(f'{label} has no film_id column')
    frame = frame.copy()
    frame['film_id'] = frame['film_id'].astype('string').str.strip()
    frame = frame.loc[frame['film_id'].notna() & frame['film_id'].ne('')].copy()
    return frame


def standardize_split(s: object) -> str | None:
    if pd.isna(s):
        return None
    s = str(s).lower().strip().replace(' ', '_').replace('-', '_')
    if s in {'train', 'training', 'train_oof', 'train_cv', 'development_train', '0'}:
        return 'train'
    if s in {'validation', 'valid', 'val', 'development_validation', 'dev', '1'}:
        return 'validation'
    if s in {'test', 'final_test', 'heldout_test', 'holdout', 'held_out_test', '2'}:
        return 'test'
    return None


def load_frames(master_path: Path, corpus_path: Path, splits_path: Path,
                text_column: str | None, split_column: str | None) -> tuple[pd.DataFrame, dict]:
    master = clean_id(read_table(master_path), 'master')
    corpus = clean_id(read_table(corpus_path), 'corpus')
    splits = clean_id(read_table(splits_path), 'official splits')
    if master['film_id'].duplicated().any():
        raise ValueError('Duplicated film_id in master')
    if 'critic_score' not in master.columns:
        raise ValueError('Master lacks critic_score')
    text_col = select_field(corpus, text_column, TEXT_FIELDS, 'text')
    split_col = select_field(splits, split_column, SPLIT_FIELDS, 'split')
    master['critic_score'] = pd.to_numeric(master['critic_score'], errors='coerce')
    bad_scores = master['critic_score'].notna() & ~master['critic_score'].between(0, 100)
    if bad_scores.any():
        raise ValueError('Master contains RT critic scores outside [0,100]')
    corpus['document'] = corpus[text_col].fillna('').astype(str).str.strip()
    corpus = corpus[corpus['document'].str.len().gt(0)].copy()
    duplicates = corpus.groupby('film_id')['document'].nunique()
    if duplicates.gt(1).any():
        raise ValueError(f'Conflicting texts for film_id: {duplicates[duplicates.gt(1)].head().index.tolist()}')
    corpus = corpus[['film_id', 'document']].drop_duplicates('film_id')
    splits['split'] = splits[split_col].map(standardize_split)
    if splits['split'].isna().any():
        example = splits.loc[splits['split'].isna(), split_col].head(4).tolist()
        raise ValueError(f'Official split has unknown/missing categories: {example}')
    if splits.groupby('film_id')['split'].nunique().gt(1).any():
        raise ValueError('Conflicting canonical splits per film')
    splits = splits[['film_id', 'split']].drop_duplicates('film_id')
    data = (master[['film_id', 'critic_score']]
            .merge(corpus, on='film_id', how='inner', validate='one_to_one')
            .merge(splits, on='film_id', how='left', validate='one_to_one'))
    if data['split'].isna().any():
        raise ValueError('Some paired corpus films lack an official split label')
    data = data[data['critic_score'].notna()].copy()
    if data['film_id'].duplicated().any():
        raise ValueError('Paired data contains duplicate film IDs')
    return data, {'text_column': text_col, 'split_column': split_col}


def vectorizer_factory(args) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True, strip_accents='unicode', stop_words="english",
        ngram_range=(1, 2), min_df=args.min_df, max_df=args.max_df,
        max_features=args.max_features, sublinear_tf=True, dtype=np.float32,
        token_pattern=r'(?u)\b\w\w+\b')


def model_factory(alpha: float) -> Ridge:
    return Ridge(alpha=alpha, solver='lsqr')


def scores(y: np.ndarray, yhat: np.ndarray, model: str) -> dict:
    return {'model': model, 'n': int(len(y)),
            'mae': float(mean_absolute_error(y, yhat)),
            'rmse': float(np.sqrt(mean_squared_error(y, yhat))),
            'r2': float(r2_score(y, yhat))}


def clip_prediction(pred):
    return np.clip(np.asarray(pred, dtype=float).reshape(-1), 0, 100)


def ordered_feature_rank(X: sparse.spmatrix, y: np.ndarray):
    # Each F statistic is fit on the current TRAIN FOLD ONLY, never the validation fold.
    f, p = f_regression(X, y)
    f = np.asarray(f, dtype=float)
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(f)
    f[~valid] = -np.inf
    # Stable descending ranking, breaking equal F scores by vocabulary index.
    ranking = np.lexsort((np.arange(len(f)), -f))
    return ranking, f, p


def parse_integers(s: str) -> list[int]:
    try:
        values = sorted({int(part.strip()) for part in str(s).split(',') if part.strip()})
    except ValueError as exc:
        raise ValueError(f'Expected comma-separated positive integers: {s}') from exc
    if not values or any(value < 2 for value in values):
        raise ValueError(f'Expected comma-separated integers >=2: {s}')
    return values


def spec_name(kind: str, size: int | None = None) -> str:
    if kind == 'direct':
        return 'tfidf_ridge_direct'
    return f'tfidf_{kind}{size}_ridge'


def evaluate_fold(train_docs, dev_docs, ytrain, ydev, args, fold_number: int):
    tfidf = vectorizer_factory(args)
    xtrain = tfidf.fit_transform(train_docs)
    xdev = tfidf.transform(dev_docs)
    if xtrain.shape[1] < 3:
        raise ValueError('Not enough words after vectorization')
    result = []
    model = model_factory(args.alpha).fit(xtrain, ytrain)
    pred = clip_prediction(model.predict(xdev))
    result.append({'fold': fold_number, 'family': 'direct', 'size': args.max_features,
                   'vocabulary_size': xtrain.shape[1], **scores(ydev, pred, spec_name('direct'))})

    if args.selection:
        ranking, _, _ = ordered_feature_rank(xtrain, ytrain)
        for k in args.selection:
            if k >= xtrain.shape[1]:
                print(f'  Fold {fold_number}: skip kbest{k}: >= vocabulary {xtrain.shape[1]}', flush=True)
                continue
            keep = np.sort(ranking[:k])
            model = model_factory(args.alpha).fit(xtrain[:, keep], ytrain)
            pred = clip_prediction(model.predict(xdev[:, keep]))
            result.append({'fold': fold_number, 'family': 'kbest', 'size': k,
                           'vocabulary_size': xtrain.shape[1], **scores(ydev, pred, spec_name('kbest', k))})

    if args.components:
        max_k = min(max(args.components), xtrain.shape[0] - 2, xtrain.shape[1] - 2)
        if max_k < min(args.components):
            print(f'  Fold {fold_number}: skip SVD because insufficient fold size/features', flush=True)
        else:
            # ONE fold-trained decomposition per fold, then nested prefix components.
            svd = TruncatedSVD(n_components=max_k, n_iter=args.svd_n_iter, random_state=args.seed)
            ztrain = svd.fit_transform(xtrain)
            zdev = svd.transform(xdev)
            for k in args.components:
                if k > max_k:
                    continue
                scaler = StandardScaler()
                xztrain = scaler.fit_transform(ztrain[:, :k])
                xzdev = scaler.transform(zdev[:, :k])
                model = model_factory(args.alpha).fit(xztrain, ytrain)
                pred = clip_prediction(model.predict(xzdev))
                result.append({'fold': fold_number, 'family': 'svd', 'size': k,
                               'vocabulary_size': xtrain.shape[1], **scores(ydev, pred, spec_name('svd', k)),
                               'cumulative_explained_variance': float(svd.explained_variance_ratio_[:k].sum())})
    return result


def summarize_cv(fold_metrics: pd.DataFrame, folds: int) -> pd.DataFrame:
    required = {'model', 'family', 'size', 'mae', 'rmse', 'r2', 'fold'}
    if not required.issubset(fold_metrics.columns):
        raise ValueError('CV fold metrics missing expected fields')
    grouped = (fold_metrics.groupby(['model', 'family', 'size'], as_index=False)
               .agg(cv_mean_mae=('mae', 'mean'), cv_sd_mae=('mae', 'std'),
                    cv_mean_rmse=('rmse', 'mean'), cv_mean_r2=('r2', 'mean'),
                    complete_folds=('fold', 'nunique')))
    grouped['cv_sd_mae'] = grouped['cv_sd_mae'].fillna(0)
    grouped = grouped[grouped['complete_folds'].eq(folds)].copy()
    grouped = grouped.sort_values(['cv_mean_mae', 'size', 'model']).reset_index(drop=True)
    return grouped


def choose_models(cv: pd.DataFrame, min_improvement_pct: float):
    if cv.empty or spec_name('direct') not in cv.model.values:
        raise ValueError('No complete direct baseline CV candidate')
    baseline = cv.loc[cv.model.eq(spec_name('direct'))].iloc[0]
    baseline_mae = float(baseline.cv_mean_mae)
    candidates = {}
    for family in ('svd', 'kbest'):
        c = cv.loc[cv.family.eq(family)].sort_values(['cv_mean_mae', 'size', 'model'])
        if len(c):
            candidates[family] = c.iloc[0].to_dict()
    viable = [row.to_dict() for _, row in cv.iterrows()]
    raw_best = min(viable, key=lambda r: (r['cv_mean_mae'], r['size'], r['model']))
    improvement = 100 * (baseline_mae - float(raw_best['cv_mean_mae'])) / baseline_mae
    retained = raw_best if (raw_best['model'] != spec_name('direct')
                            and improvement >= min_improvement_pct) else baseline.to_dict()
    return {'baseline': baseline.to_dict(), 'best_by_family': candidates,
            'raw_best': raw_best, 'retained': retained,
            'relative_cv_mae_improvement_of_raw_best_pct': float(improvement),
            'decision_threshold_pct': min_improvement_pct}


def fit_final_models(train_docs, val_docs, ytrain, yval, args, decisions):
    tfidf = vectorizer_factory(args)
    xtrain = tfidf.fit_transform(train_docs)
    xval = tfidf.transform(val_docs)
    names = tfidf.get_feature_names_out()
    results = {}
    baseline = model_factory(args.alpha).fit(xtrain, ytrain)
    results[spec_name('direct')] = clip_prediction(baseline.predict(xval))
    models = {'direct': baseline}
    details = {'vocabulary': len(names), 'train_nnz': int(xtrain.nnz), 'final_selected_terms': 0}
    selected_table = None
    component_table = None
    if 'kbest' in decisions['best_by_family']:
        k = int(decisions['best_by_family']['kbest']['size'])
        if k >= xtrain.shape[1]:
            raise ValueError(f'Final training vocabulary smaller than selected k={k}')
        ranking, f_values, p_values = ordered_feature_rank(xtrain, ytrain)
        keep = np.sort(ranking[:k])
        clf = model_factory(args.alpha).fit(xtrain[:, keep], ytrain)
        predictions = clip_prediction(clf.predict(xval[:, keep]))
        results[spec_name('kbest', k)] = predictions
        r_values = r_regression(xtrain, ytrain)
        weights = np.asarray(clf.coef_, dtype=float).reshape(-1)
        selected_table = pd.DataFrame({'vocabulary_index': keep,
                                       'term': names[keep], 'f_statistic_train': f_values[keep],
                                       'p_value_train_unadjusted': p_values[keep],
                                       'r_with_y_train': r_values[keep],
                                       'ridge_coefficient_selected_space': weights})
        selected_table = selected_table.sort_values('f_statistic_train', ascending=False)
        models['kbest'] = clf
        details['final_selected_terms'] = int(k)
    if 'svd' in decisions['best_by_family']:
        k = int(decisions['best_by_family']['svd']['size'])
        # Match the CV protocol: fit the maximum requested rank, then take the first k.
        max_rank = min(max(args.components), xtrain.shape[0] - 2, xtrain.shape[1] - 2)
        svd = TruncatedSVD(n_components=max_rank, n_iter=args.svd_n_iter, random_state=args.seed)
        ztrain_full = svd.fit_transform(xtrain)
        zval_full = svd.transform(xval)
        scaler = StandardScaler()
        ztrain = scaler.fit_transform(ztrain_full[:, :k])
        zval = scaler.transform(zval_full[:, :k])
        clf = model_factory(args.alpha).fit(ztrain, ytrain)
        results[spec_name('svd', k)] = clip_prediction(clf.predict(zval))
        component_table = pd.DataFrame({'component': np.arange(1, max_rank + 1),
                                        'explained_variance_ratio_train': svd.explained_variance_ratio_,
                                        'cumulative_explained_variance_train': np.cumsum(svd.explained_variance_ratio_)})
        models['svd'] = (svd, scaler, clf)
        details['final_svd_variance_retained'] = float(svd.explained_variance_ratio_[:k].sum())
        details['final_svd_full_rank_fitted'] = int(max_rank)
    results['train_mean_only'] = np.full(len(yval), float(ytrain.mean()))
    return results, details, selected_table, component_table


def paired_bootstrap(y, pred_ref, pred_challenger, seed: int, reps: int):
    ref_err = np.abs(y - pred_ref)
    alt_err = np.abs(y - pred_challenger)
    diff = ref_err - alt_err  # positive = challenger improves mean absolute error
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, 200):
        stop = min(start + 200, reps)
        indices = rng.integers(0, len(y), size=(stop - start, len(y)))
        draws[start:stop] = diff[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {'n': len(y), 'paired_mae_improvement': float(diff.mean()),
            'ci95_lower': float(low), 'ci95_upper': float(high),
            'bootstrap_reps': reps, 'positive_ci': bool(low > 0),
            'nonpositive_ci': bool(high <= 0)}, draws


def figure_cv(out: Path, candidates: pd.DataFrame):
    data = candidates.sort_values('cv_mean_mae', ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(4, .52 * len(data) + 1.6)))
    ax.barh(data['model'], data['cv_mean_mae'])
    ax.set_xlabel('Training-only cross-validation mean MAE (lower is better)')
    ax.set_title('Word TF-IDF architectures: training CV')
    for i, val in enumerate(data['cv_mean_mae']):
        ax.text(val + .04, i, f'{val:.2f}', va='center', fontsize=9)
    ax.set_xlim(0, max(data['cv_mean_mae']) * 1.13)
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'cv_mae_comparison.png', dpi=200)
    plt.close(fig)


def figure_validation(out: Path, metrics: pd.DataFrame):
    data = metrics.sort_values('mae', ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(4, .52 * len(data) + 1.6)))
    ax.barh(data['model'], data['mae'])
    ax.set_xlabel('Validation MAE in RT critic-score points (lower is better)')
    ax.set_title('One-shot validation: CV-selected models and references')
    for i, val in enumerate(data['mae']):
        ax.text(val + .04, i, f'{val:.2f}', va='center', fontsize=9)
    ax.set_xlim(0, max(data['mae']) * 1.13)
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'validation_mae_comparison.png', dpi=200)
    plt.close(fig)


def figure_bootstrap(out: Path, draws: np.ndarray, label: str, result: dict):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(draws, bins=38, edgecolor='none')
    ax.axvline(0, linestyle='--', color='black', linewidth=1)
    ax.axvline(result['paired_mae_improvement'], linestyle='-', linewidth=1.5)
    ax.set_xlabel('Baseline MAE minus selected-model MAE (RT-score points)')
    ax.set_ylabel('Bootstrap frequency')
    ax.set_title(f'Paired film-level bootstrap: {label}\n'
                 f'95% percentile CI [{result["ci95_lower"]:.3f}, {result["ci95_upper"]:.3f}]')
    fig.tight_layout()
    fig.savefig(out / 'best_challenger_vs_baseline_bootstrap.png', dpi=200)
    plt.close(fig)


def figure_terms(out: Path, table: pd.DataFrame):
    if table is None or table.empty:
        return
    table = table.dropna(subset=['ridge_coefficient_selected_space'])
    positive = table.nlargest(10, 'ridge_coefficient_selected_space')
    negative = table.nsmallest(10, 'ridge_coefficient_selected_space')
    view = pd.concat([positive, negative]).drop_duplicates('term').sort_values('ridge_coefficient_selected_space')
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(view['term'].astype(str), view['ridge_coefficient_selected_space'])
    ax.set_xlabel('Selected-feature Ridge coefficient (exploratory; not causal)')
    ax.set_title('CV-selected supervised word features (training fit)')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'supervised_selected_top_terms.png', dpi=200)
    plt.close(fig)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run(args) -> dict:
    repo = Path(args.repo_root).expanduser().resolve()
    master_path = Path(args.master).expanduser().resolve() if args.master else repo / 'data' / 'processed' / DEFAULT_MASTER
    corpus_path = Path(args.corpus).expanduser().resolve() if args.corpus else repo / 'data' / 'processed' / DEFAULT_CORPUS
    splits_path = Path(args.splits).expanduser().resolve() if args.splits else repo / 'data' / 'processed' / DEFAULT_SPLITS
    default_folder = 'word_tfidf_feature_selection_v02_QUICK_NOT_REPORTABLE' if args.quick else 'word_tfidf_feature_selection_v02'
    out = Path(args.output).expanduser().resolve() if args.output else repo / 'reports' / 'chapter2' / default_folder
    for path in (master_path, corpus_path, splits_path):
        if not path.is_file():
            raise FileNotFoundError(f'Required input missing: {path}')
    if args.bootstrap_reps < 100 or args.cv_folds < 2:
        raise ValueError('Use >=100 bootstrap repetitions and >=2 CV folds')
    out.mkdir(parents=True, exist_ok=True)
    print(f'Master       : {master_path}\nCorpus       : {corpus_path}\nSplits       : {splits_path}\nOutput       : {out}', flush=True)
    data, fields = load_frames(master_path, corpus_path, splits_path, args.text_column, args.split_column)
    train = data.loc[data.split.eq('train')].copy().sort_values('film_id').reset_index(drop=True)
    val = data.loc[data.split.eq('validation')].copy().sort_values('film_id').reset_index(drop=True)
    test_n = int(data.split.eq('test').sum())
    if len(train) < args.cv_folds * 10 or len(val) < 5:
        raise ValueError(f'Insufficient paired records: train={len(train)} validation={len(val)}')
    docs = train['document'].tolist()
    val_docs = val['document'].tolist()
    target = train.critic_score.to_numpy(float)
    yval = val.critic_score.to_numpy(float)
    print(f'Paired films: train={len(train):,}, validation={len(val):,}, '
          f'heldout_test={test_n:,} (NOT EVALUATED)', flush=True)
    print(f'Candidates: sparse baseline + SVD {args.components} + f_regression k-best {args.selection}', flush=True)
    if args.quick:
        print('QUICK MODE: reduced configuration; do not compare directly to a full-grid CV search', flush=True)
    cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    results = []
    for fold, (fit_idx, eval_idx) in enumerate(cv.split(docs), 1):
        print(f'FOLD {fold}/{args.cv_folds}: fit={len(fit_idx)} evaluate={len(eval_idx)}', flush=True)
        fit_docs = [docs[i] for i in fit_idx]
        eval_docs = [docs[i] for i in eval_idx]
        fold_rows = evaluate_fold(fit_docs, eval_docs, target[fit_idx], target[eval_idx], args, fold)
        results.extend(fold_rows)
        for row in fold_rows:
            print(f'  {row["model"]:<27s} MAE={row["mae"]:.3f} RMSE={row["rmse"]:.3f}', flush=True)
    fold_df = pd.DataFrame(results)
    fold_df.to_csv(out / 'cv_fold_metrics.csv', index=False)
    cv_df = summarize_cv(fold_df, args.cv_folds)
    if cv_df.empty:
        raise ValueError('No complete CV candidates; lower feature/component requests')
    cv_df.to_csv(out / 'cv_candidate_summary.csv', index=False)
    decisions = choose_models(cv_df, args.min_improvement_pct)
    print(f'Best CV raw: {decisions["raw_best"]["model"]} '
          f'MAE={decisions["raw_best"]["cv_mean_mae"]:.3f}', flush=True)
    print(f'Retained by {args.min_improvement_pct:g}% rule: {decisions["retained"]["model"]}', flush=True)
    pred, details, selected, components = fit_final_models(docs, val_docs, target, yval, args, decisions)
    preds = val[['film_id', 'critic_score']].rename(columns={'critic_score': 'observed_critic_score'}).copy()
    for name, vector in pred.items():
        preds['pred_' + name] = vector
    preds.to_csv(out / 'validation_predictions.csv', index=False)
    val_metrics = pd.DataFrame([scores(yval, array, name) for name, array in pred.items()])
    val_metrics = val_metrics.sort_values('mae').reset_index(drop=True)
    val_metrics.to_csv(out / 'validation_metrics.csv', index=False)
    for row in val_metrics.to_dict('records'):
        print(f'VALIDATION {row["model"]}: MAE={row["mae"]:.3f} '
              f'RMSE={row["rmse"]:.3f} R2={row["r2"]:.3f}', flush=True)
    if selected is not None:
        selected.to_csv(out / 'selected_supervised_terms.csv', index=False)
    if components is not None:
        components.to_csv(out / 'svd_component_variance.csv', index=False)
    bootstrap_results = []
    bootstrap_by_model = {}
    for name in pred:
        if name in {'train_mean_only', spec_name('direct')}:
            continue
        boot, draws = paired_bootstrap(yval, pred[spec_name('direct')], pred[name], args.seed, args.bootstrap_reps)
        boot['challenger'] = name
        boot['baseline'] = spec_name('direct')
        bootstrap_results.append(boot)
        bootstrap_by_model[name] = (boot, draws)
        print(f'PAIRED MAE improvement (direct minus {name}): '
              f'{boot["paired_mae_improvement"]:+.3f}, '
              f'95% CI [{boot["ci95_lower"]:+.3f}, {boot["ci95_upper"]:+.3f}]', flush=True)
    pd.DataFrame(bootstrap_results).to_csv(out / 'paired_bootstrap_results.csv', index=False)
    selected_name = decisions['retained']['model']
    if selected_name not in bootstrap_by_model and bootstrap_by_model:
        selected_name = min(bootstrap_by_model, key=lambda name: next(
            float(item['cv_mean_mae']) for item in cv_df.to_dict('records') if item['model'] == name))
    if selected_name in bootstrap_by_model:
        boot, draws = bootstrap_by_model[selected_name]
        figure_bootstrap(out, draws, selected_name, boot)
    figure_cv(out, cv_df)
    figure_validation(out, val_metrics)
    figure_terms(out, selected)
    provenance = ('Retrospective plot descriptions: availability before the theatrical release '
                  'has NOT been established. No prerelease predictive claim permitted.')
    report = {
        'version': '0.2', 'quick_smoke_test_not_reportable': bool(args.quick),
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'source_type': 'TMDb/OMDb retrospective film plot descriptions',
        'master': str(master_path), 'corpus': str(corpus_path), 'splits': str(splits_path),
        'sha256_input_files': {p.name: sha256_file(p) for p in (master_path, corpus_path, splits_path)},
        'columns': fields,
        'train_films': len(train), 'validation_films': len(val), 'heldout_test_films_not_evaluated': test_n,
        'selection_is_train_only': True, 'text_vectorizer_fit_inside_each_cv_fold': True,
        'test_ids_or_scores_exported': False, 'validation_used_for_model_selection': False,
        'cv_design': {'method': 'KFold shuffled within the canonical TRAIN population',
                      'folds': args.cv_folds, 'seed': args.seed,
                      'selection_metric': 'mean_fold_MAE',
                      'alpha_fixed': args.alpha, 'vectorizer_max_features': args.max_features,
                      'svd_components': args.components, 'feature_selection_k': args.selection,
                      'nested_svd_prefixes': True,
                      'svd_n_iter': args.svd_n_iter,
                      'min_relative_cv_mae_improvement_pct': args.min_improvement_pct},
        'decisions': decisions, 'final_fit_details': details,
        'validation_metrics': val_metrics.to_dict('records'),
        'paired_bootstrap_vs_direct': bootstrap_results,
        'warnings': [provenance,
                     'The final test cohort remains untouched; validation examined once after CV choices.',
                     'Randomized KFold within training is not a rolling chronological backtest.',
                     'SVD is not mean-centered PCA; its nested prefixes share a fold-specific high-rank fit.',
                     'Selection F statistics are univariate; p-values are unadjusted and selected terms are noncausal.',
                     'Film-level percentile bootstrap assumes exchangeability among validation film errors.',
                     'Selection and bootstrap examine descriptive retrospective performance, not prerelease prediction.']
    }
    (out / 'analysis_summary.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    lines = [
        'DMC WORD TF-IDF FEATURE-SELECTION COMPARISON v0.2',
        f'Train {len(train):,} | Validation {len(val):,} | Final test {test_n:,} UNTOUCHED',
        f'CV best {decisions["raw_best"]["model"]} / retained {decisions["retained"]["model"]}',
        'Model selection performed with TRAIN-only fold MAE. Validation never used for tuning.',
        'VALIDATION RESULTS:', val_metrics.to_string(index=False, float_format=lambda v: f'{v:.4f}'),
        'PAIRED BOOTSTRAP:', pd.DataFrame(bootstrap_results).to_string(index=False) if bootstrap_results else '(none)',
        'CAUTION: ' + provenance,
    ]
    (out / 'analysis_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'methods_and_interpretation.md').write_text(
        '# Methods and reporting notes\n\n'
        f'The film corpus was matched by `film_id` to the canonical Phase 1C split. '
        f'Of these, {len(train):,} films entered train-only {args.cv_folds}-fold randomized CV, '
        f'{len(val):,} were reserved for a single post-selection validation evaluation, '
        f'and {test_n:,} final-test films were not transformed, modeled, or evaluated. '
        f'Within each CV fold, a word-and-bigram TF-IDF vocabulary was fitted exclusively to '
        f'the fold-training documents. Candidate methods were Ridge on sparse TF-IDF, '
        f'training-fold `f_regression` feature selection, and TruncatedSVD latent features. '
        f'The model with smallest training-CV average MAE was considered the unconstrained winner; '
        f'the unreduced TF-IDF reference was retained unless the CV advantage met '
        f'the preregistered {args.min_improvement_pct:g}% threshold. '\
        '\n\n'
        '## Model selection and validation\n\n'
        f'Unconstrained CV choice: **{decisions["raw_best"]["model"]}**. '
        f'Retained choice: **{decisions["retained"]["model"]}**. '
        'One final fit on all training films preceded the separate validation comparison '
        'of the unreduced reference, the best-SVD candidate, and the best supervised-selection candidate. '\
        '\n\n'
        'Paired percentile bootstrap resampled film-level differences in absolute validation error; '
        'a positive baseline-minus-challenger difference favors the challenger. '
        'Neither an observed small MAE advantage nor a confidence interval crossing zero '
        'justifies a claim of robust predictive superiority. '\
        '\n\n'
        '## Limitations\n\n'
        + provenance + '\n'
        'Cross-validation was shuffled inside the original training cohort rather than restricted '
        'to forward-in-time folds. Selected terms and weights describe associations, not causal effects.\n',
        encoding='utf-8')
    print(f'DONE: {out}', flush=True)
    print('Final test NOT scored. Retrospective plot provenance remains unverified for prerelease use.', flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', required=True)
    parser.add_argument('--master')
    parser.add_argument('--corpus')
    parser.add_argument('--splits')
    parser.add_argument('--text-column')
    parser.add_argument('--split-column')
    parser.add_argument('--output')
    parser.add_argument('--svd-components', default='50,100,200')
    parser.add_argument('--selection-k', default='500,2000,5000')
    parser.add_argument('--max-features', type=int, default=20000)
    parser.add_argument('--min-df', type=int, default=3)
    parser.add_argument('--max-df', type=float, default=.95)
    parser.add_argument('--alpha', type=float, default=10.0)
    parser.add_argument('--cv-folds', type=int, default=3)
    parser.add_argument('--bootstrap-reps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--svd-n-iter', type=int, default=5)
    parser.add_argument('--min-improvement-pct', type=float, default=1.0)
    parser.add_argument('--quick', action='store_true', help='Tiny fast smoke-test grid, not official comparison')
    args = parser.parse_args(argv)
    args.components = parse_integers(args.svd_components)
    args.selection = parse_integers(args.selection_k)
    if args.quick:
        args.components = args.components[:1]
        args.selection = args.selection[:1]
        args.cv_folds = 2
        args.bootstrap_reps = 200
    if not (args.max_features >= 10 and args.min_df >= 1 and 0 < args.max_df <= 1
            and args.alpha > 0 and args.svd_n_iter >= 1 and args.min_improvement_pct >= 0):
        parser.error('Invalid vocabulary, alpha, max_df, SVD iteration or threshold setting.')
    return args


if __name__ == '__main__':
    run(parse_args())
