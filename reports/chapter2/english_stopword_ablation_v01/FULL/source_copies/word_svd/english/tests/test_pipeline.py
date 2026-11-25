from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'run_word_tfidf_pca.py'
spec = importlib.util.spec_from_file_location('word_tfidf_pca', SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_split_normalization():
    assert mod.standardize_split('TRAIN_OOF') == 'train'
    assert mod.standardize_split('Val') == 'validation'
    assert mod.standardize_split('final-test') == 'test'
    assert mod.standardize_split('not a split') is None


def test_plot_duplicate_conflicts():
    a = pd.DataFrame({'film_id': ['1', '1'], 'plot': ['one text', 'other text']})
    with pytest.raises(ValueError, match='DIFFERENT'):
        mod.make_corpus(a, 'plot', None, 10, 100)


def test_review_aggregation():
    a = pd.DataFrame({'film_id': ['1', '1', '1', '2'],
                      'review_text': ['good', 'bad', 'meh', 'nice']})
    docs, col = mod.make_corpus(a, 'reviews', None, 2, 200)
    assert col == 'review_text'
    assert docs.loc[docs['film_id'] == '1', 'document'].iloc[0] == 'good bad'


def test_duplicate_split_detection():
    a = pd.DataFrame({'film_id': ['1', '1'], 'split': ['train', 'test']})
    with pytest.raises(ValueError, match='conflicting'):
        mod.load_split(a, None)


def test_derived_split_counts():
    a = pd.DataFrame({'film_id': [str(i) for i in range(100)],
                      'release_year': np.arange(100)})
    b = mod.derived_temporal_split(a, 'release_year')
    assert b['split'].value_counts().to_dict() == {'train': 70, 'validation': 15, 'test': 15}


def test_end_to_end_csv_only(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'data' / 'processed').mkdir(parents=True)
    rng = np.random.default_rng(12)
    n = 90
    films = [f'f{i:04d}' for i in range(n)]
    texts = []
    scores = []
    for i in range(n):
        val = i % 3
        text = (('wonderful atmospheric charming warm elegant brilliant ' if val == 2 else
                 'grim clumsy boring dull derivative confusing ' if val == 0 else
                 'journey cast dialogue story tension characters ') +
                'cinema family mystery adventure ' + ' '.join(['frame', 'sequence'] * (i % 4 + 1)))
        texts.append(text)
        scores.append(float(np.clip(50 + 30 * (val-1) + rng.normal(0, 4), 0, 100)))
    pd.DataFrame({'film_id': films, 'critic_score': scores}).to_csv(repo / 'master.csv', index=False)
    pd.DataFrame({'film_id': films, 'selected_text': texts}).to_csv(repo / 'corpus.csv', index=False)
    pd.DataFrame({'film_id': films, 'split': ['train']*60 + ['validation']*15 + ['test']*15}).to_csv(repo / 'splits.csv', index=False)
    out = tmp_path / 'out'
    args = mod.parse_args(['--repo-root', str(repo), '--master', str(repo / 'master.csv'),
                           '--corpus', str(repo / 'corpus.csv'), '--splits', str(repo / 'splits.csv'),
                           '--output', str(out), '--min-df', '1', '--n-components', '5',
                           '--max-features', '100', '--no-model-dump'])
    run = mod.execute(args)
    assert run['split_test_films_not_evaluated'] == 15
    assert run['feature_extraction_train_only'] is True
    assert len(pd.read_csv(out / 'validation_predictions.csv')) == 15
    assert (out / 'top_predictive_terms.png').exists()
    assert (out / 'component_top_words.csv').exists()
    assert len(pd.read_csv(out / 'validation_metrics.csv')) == 3
    assert run['test_ids_or_metrics_exported'] is False


def test_pca_small_corpus(tmp_path):
    repo = tmp_path / 'repo2'
    repo.mkdir()
    n = 50
    ids = [f'f{i}' for i in range(n)]
    p = tmp_path / 'plot.csv'
    m = tmp_path / 'master.csv'
    s = tmp_path / 'split.csv'
    pd.DataFrame({'film_id': ids, 'description': [f'cat horse fox {(i%5)} movie {"good" if i%2 else "bad"}' for i in range(n)]}).to_csv(p, index=False)
    pd.DataFrame({'film_id': ids, 'critic_score': [float(i*2) for i in range(n)]}).to_csv(m, index=False)
    pd.DataFrame({'film_id': ids, 'split': ['train']*30 + ['validation']*10 + ['test']*10}).to_csv(s, index=False)
    args = mod.parse_args(['--repo-root', str(repo), '--master', str(m),
                           '--corpus', str(p), '--splits', str(s),
                           '--output', str(tmp_path / 'pcaout'), '--min-df', '1',
                           '--n-components', '3', '--max-features', '30',
                           '--reducer', 'pca', '--no-model-dump'])
    result = mod.execute(args)
    assert result['reducer'] == 'PCA (centered)'


def test_chapter2_2_description_text_detected():
    input_df = pd.DataFrame({'film_id': ['f1', 'f2'],
                             'description_text': ['A film about friendship.', 'A film about rivalry.'],
                             'split': ['train', 'validation']})
    docs, chosen = mod.make_corpus(input_df, 'plot', None, 20, 20000)
    assert chosen == 'description_text'
    assert docs['document'].tolist() == input_df['description_text'].tolist()
