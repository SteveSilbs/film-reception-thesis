#!/usr/bin/env python3
"""First four-target TF-IDF baseline, train-only vocabulary; validation-only metrics.

Retrospective plot corpus, *not* a historically established pre-release corpus.
This script never transforms, predicts, or scores the frozen test partition.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sklearn

CONFIG_REL = 'config/chapter2_2_tfidf_word_baseline_v03.json'
OUT_REL = 'reports/chapter2/tfidf_word_baseline_v03'
METRICS_FILE = 'validation_metrics.csv'
PREDICTIONS_FILE = 'validation_predictions.csv'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_config(root: Path) -> dict:
    return json.loads((root / CONFIG_REL).read_text(encoding='utf-8'))


def invariant(condition: bool, reason: str):
    if not bool(condition):
        raise ValueError(reason)


def validate_input_frames(corpus: pd.DataFrame, targets: pd.DataFrame, cfg: dict):
    columns_c = {'film_id','split','description_text','has_text','description_words',
                 'historically_prerelease_verified','source_conflict_flag'}
    columns_t = {'film_id','split', *cfg['target_names']}
    invariant(columns_c.issubset(corpus.columns), f'Corpus missing columns: {columns_c-set(corpus.columns)}')
    invariant(columns_t.issubset(targets.columns), f'Targets missing columns: {columns_t-set(targets.columns)}')
    n = cfg['master_n']
    invariant(len(corpus) == n and len(targets) == n, 'Both inputs must have 13,180 rows')
    invariant(corpus.film_id.notna().all() and targets.film_id.notna().all(), 'Null film_id')
    invariant(not corpus.film_id.duplicated().any() and not targets.film_id.duplicated().any(), 'Duplicated film_id')
    invariant(set(corpus.film_id) == set(targets.film_id), 'Film-ID sets differ')
    invariant(set(corpus.split) == set(cfg['split_n']), 'Split membership keys differ')
    invariant(corpus.split.value_counts().to_dict() == cfg['split_n'], 'Split counts changed')
    invariant(targets.split.value_counts().to_dict() == cfg['split_n'], 'Target split counts changed')
    pairs = corpus[['film_id','split']].merge(targets[['film_id','split']], on='film_id', validate='one_to_one', suffixes=('_c','_t'))
    invariant((pairs.split_c == pairs.split_t).all(), 'Film split memberships differ')
    invariant(corpus['has_text'].isin([True,False]).all(), 'Missing has_text flag')
    invariant(int(corpus.has_text.sum()) == cfg['source_n']['usable_text'], 'Text coverage changed')
    invariant(int((~corpus.has_text).sum()) == cfg['source_n']['missing_or_held'], 'Missing-text count changed')
    text_values = corpus.description_text.fillna('').astype(str)
    nonempty = text_values.str.strip().ne('')
    invariant((nonempty == corpus.has_text.astype(bool)).all(), 'Text/has_text disagreement')
    invariant(not corpus.historically_prerelease_verified.fillna(False).astype(bool).any(), 'Unexpected pre-release certification claim')
    for c in cfg['target_names']:
        invariant(pd.to_numeric(targets[c], errors='coerce').notna().all(), f'Non-numeric or missing {c}')
    a = targets.audience_score.astype(float).to_numpy()
    c = targets.critic_score.astype(float).to_numpy()
    g = targets.signed_gap_audience_minus_critic.astype(float).to_numpy()
    ab = targets.absolute_gap.astype(float).to_numpy()
    invariant(np.allclose(g, a - c, rtol=0, atol=1e-10), 'Signed gap failed reconciliation')
    invariant(np.allclose(ab, np.abs(g), rtol=0, atol=1e-10), 'Absolute gap failed reconciliation')
    return corpus[['film_id','split','description_text','has_text','source_conflict_flag']].merge(
        targets[['film_id',*cfg['target_names']]], on='film_id', validate='one_to_one', sort=False)


def metric_values(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    invariant(y.shape == p.shape and y.ndim == 1, 'Prediction dimension mismatch')
    invariant(np.isfinite(y).all() and np.isfinite(p).all(), 'Invalid numeric prediction')
    return {'mae':float(mean_absolute_error(y,p)),
            'rmse':float(np.sqrt(mean_squared_error(y,p))),
            'r2':float(r2_score(y,p))}


def check_train_only_fit(train: pd.DataFrame, val: pd.DataFrame):
    invariant(len(train) > 0 and len(val) > 0, 'Empty fit or score split')
    invariant(set(train.film_id).isdisjoint(set(val.film_id)), 'Train/validation film overlap')
    invariant(train.split.eq('train').all(), 'Train filter wrong')
    invariant(val.split.eq('validation').all(), 'Validation filter wrong')


def vectorizer_from_spec(cfg):
    spec = dict(cfg['preprocessing']['tfidf'])
    spec['ngram_range'] = tuple(spec['ngram_range'])
    return TfidfVectorizer(**spec)


def fit_and_evaluate(frame: pd.DataFrame, cfg: dict):
    train = frame.loc[frame.split.eq('train')].sort_values('film_id').copy()
    val = frame.loc[frame.split.eq('validation')].sort_values('film_id').copy()
    # Test is never transformed, predicted, evaluated, or used in model fitting.
    check_train_only_fit(train,val)
    train_text = train.description_text.fillna('').astype(str)
    val_text = val.description_text.fillna('').astype(str)
    vectorizer = vectorizer_from_spec(cfg)
    x_train = vectorizer.fit_transform(train_text)
    x_val = vectorizer.transform(val_text)
    invariant(x_train.shape[1] > 0, 'Empty train-only TF-IDF vocabulary')
    invariant(x_train.shape[0] == len(train) and x_val.shape[0] == len(val), 'TF-IDF shape inconsistency')
    record = {'film_id':val.film_id.to_numpy()}
    rows = []
    def add(model_name, target, pred):
        pred = np.asarray(pred, dtype=float).reshape(-1)
        record[f'pred_{model_name}_{target}'] = pred
        rows.append({'model':model_name,'target':target,'n_train':len(train),
                     'n_validation':len(val),**metric_values(val[target].to_numpy(),pred)})
    for target in cfg['target_names']:
        dummy = DummyRegressor(**cfg['estimators']['dummy'])
        dummy.fit(x_train, train[target].to_numpy(dtype=float))
        add('dummy',target,dummy.predict(x_val))
        ridge = Ridge(**cfg['estimators']['ridge'])
        ridge.fit(x_train, train[target].to_numpy(dtype=float))
        add('ridge',target,ridge.predict(x_val))
    pred_signed = record['pred_ridge_audience_score'] - record['pred_ridge_critic_score']
    add('derived_ridge','signed_gap_audience_minus_critic',pred_signed)
    add('derived_ridge','absolute_gap',np.abs(pred_signed))
    predictions = pd.DataFrame(record).sort_values('film_id').reset_index(drop=True)
    metrics = pd.DataFrame(rows).sort_values(['target','model']).reset_index(drop=True)
    diagnostics = {
      'n_train':len(train), 'n_validation':len(val),
      'n_test_not_scored':int(frame.split.eq('test').sum()),
      'missing_train':int((~train.has_text).sum()),
      'missing_validation':int((~val.has_text).sum()),
      'conflicted_train':int(train.source_conflict_flag.sum()),
      'conflicted_validation':int(val.source_conflict_flag.sum()),
      'vocabulary_size':len(vectorizer.vocabulary_),
      'train_matrix_nnz':int(x_train.nnz),
      'validation_matrix_nnz':int(x_val.nnz),
      'train_matrix_shape':list(x_train.shape),
      'validation_matrix_shape':list(x_val.shape),
      'test_transform_or_prediction_performed':False,
    }
    return metrics,predictions,diagnostics


def run(root: Path):
    cfg = load_config(root)
    invariant(cfg['evaluation']['test_split_policy'] == 'LOCKED_NOT_SCORED_NOT_TRANSFORMED', 'Test policy altered')
    files = cfg['inputs']
    cp = root / files['corpus']; tp = root / files['targets']; source_report = root / files['corpus_report']
    invariant(cp.exists() and tp.exists() and source_report.exists(), 'Missing v0.2 source inputs/report')
    invariant(sha256(cp) == files['corpus_sha256'], 'Corpus hash drift; fail closed')
    invariant(sha256(tp) == files['targets_sha256'], 'Targets hash drift; fail closed')
    upstream = json.loads(source_report.read_text(encoding='utf-8'))
    invariant(upstream.get('status')=='PASS_V02_RETROSPECTIVE_CORPUS_NOT_PRERELEASE_CERTIFIED', 'Upstream corpus HOLD or changed')
    invariant(upstream['output_sha256'][cp.name]==sha256(cp), 'Source report corpus hash mismatch')
    invariant(upstream['output_sha256'][tp.name]==sha256(tp), 'Source report target hash mismatch')
    corpus = pd.read_parquet(cp)
    targets = pd.read_parquet(tp)
    frame = validate_input_frames(corpus,targets,cfg)
    metrics,pred,diagnostics=fit_and_evaluate(frame,cfg)
    out=root / OUT_REL
    products=[out/METRICS_FILE,out/PREDICTIONS_FILE,out/'report.json',out/'summary.txt']
    invariant(not any(p.exists() for p in products), 'v0.3 output already exists; refusing overwrite (versioned run)')
    out.mkdir(parents=True,exist_ok=True)
    metrics.to_csv(out/METRICS_FILE,index=False,float_format='%.12g')
    pred.to_csv(out/PREDICTIONS_FILE,index=False,float_format='%.12g')
    report={
      'phase':'chapter2_2_tfidf_word_baseline','version':'v0.3',
      'status':'PASS_V03_RETROSPECTIVE_TFIDF_TRAIN_VALIDATION_ONLY',
      'study_type':cfg['study_type'],'input_shas':{
        'corpus':sha256(cp),'targets':sha256(tp),'v02_report':sha256(source_report),
        'v03_spec':sha256(root/CONFIG_REL)},
      'counts':{'canonical_films':len(frame),'eligible_text_films':int(frame.has_text.sum()),
        'targets':len(cfg['target_names']),'validation_metric_rows':len(metrics),'validation_prediction_rows':len(pred)},
      'diagnostics':diagnostics,
      'methods':{'features':'fixed word unigram/bigram TF-IDF fitted only on train',
         'models':['dummy mean','ridge alpha=10','derived ridge gap comparisons'],
         'scoring':'validation only, no hyperparameter selection',
         'trained_on':'train','scored_on':'validation','test':'untransformed and unscored'},
      'versions':{'python':sys.version.split()[0], 'numpy':np.__version__,
          'pandas':pd.__version__,'scikit_learn':sklearn.__version__},
      'output_sha256':{p.name:sha256(p) for p in products[:2]},
      'caveats':['Cached descriptions are NOT certified to predate theatrical release.',
        'No retrospective model run is a legitimate historical pre-release forecast.',
        'The original final test cohort has been used in earlier research and is not untouched for the overall thesis.',
        'Current v0.3 results are exploratory first baselines, not finalized model selection.',
        'Missing-text films retained as zero TF-IDF vectors; no leakage-based imputation.',
        'Only 0.2% of films have missing text; 23 source conflicts have target-blind deterministic selection.']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    summary=[f"DMC CHAPTER 2.2 v0.3 — RETROSPECTIVE PLOT TF-IDF BASELINE",
      f"STATUS: {report['status']}",
      f"Canonical films: {len(frame):,}; fit: {diagnostics['n_train']:,} train; validation: {diagnostics['n_validation']:,}; TEST: NOT SCORED",
      f"Vocabulary (training only): {diagnostics['vocabulary_size']:,} features",
      f"Training missing text: {diagnostics['missing_train']}; validation missing text: {diagnostics['missing_validation']}",
      'All four outcomes: validation MAE / RMSE / R² for Dummy, Ridge, and derived Ridge gap alternatives:',
      metrics.to_string(index=False,float_format=lambda v:f'{v:.5f}'),
      'Warning: cached text is NOT certified pre-release. No original model results changed.']
    (out/'summary.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    print('\n'.join(summary))
    print('Report:',out/'report.json')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    args=parser.parse_args()
    try:
        run(Path(args.root).resolve())
    except Exception as e:
        print(f'HOLD_V03_TFIDF_BASELINE: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__':
    main()
