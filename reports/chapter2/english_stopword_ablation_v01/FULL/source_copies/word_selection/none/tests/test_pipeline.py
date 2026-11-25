import json
from argparse import Namespace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_tfidf_feature_selection_v02 as impl


def make_synthetic_repo(tmp_path, train_n=52, val_n=14, test_n=10):
    processed = tmp_path / 'data' / 'processed'
    processed.mkdir(parents=True, exist_ok=True)
    rows, corpus, splits = [], [], []
    n = train_n + val_n + test_n
    themes = ['documentary archive research', 'comedy family laughter',
              'horror evil killer', 'romance heartfelt adventure']
    for i in range(n):
        film = f'F{i:05d}'
        group = i % 4
        rows.append({'film_id': film, 'critic_score': max(0, min(100, 45 + 10*group + (i%5-2)*2))})
        corpus.append({'film_id': film, 'description_text': (
            f'{themes[group]} story filmmaker characters drama audience film world '
            f'{"uniquevalidationword" if train_n <= i < train_n + val_n else "trainingphrase"} '
            f'film work art review movie scene.'), 'other': i})
        splits.append({'film_id': film, 'split': 'train' if i < train_n else
                       ('validation' if i < train_n + val_n else 'test')})
    pd.DataFrame(rows).to_csv(processed / 'master.csv', index=False)
    pd.DataFrame(corpus).to_csv(processed / 'corpus.csv', index=False)
    pd.DataFrame(splits).to_csv(processed / 'splits.csv', index=False)
    return processed


def basic_args(tmp_path, processed):
    return Namespace(repo_root=str(tmp_path), master=str(processed/'master.csv'),
                     corpus=str(processed/'corpus.csv'), splits=str(processed/'splits.csv'),
                     text_column='description_text', split_column=None,
                     output=str(tmp_path/'output'), max_features=100, min_df=1, max_df=.99,
                     components=[3, 7], selection=[4, 9], alpha=10.0,
                     cv_folds=2, bootstrap_reps=150, seed=42, svd_n_iter=2,
                     min_improvement_pct=1.0, quick=True)


def test_input_parser():
    assert impl.standardize_split('final-test') == 'test'
    assert impl.standardize_split('Train OOF') == 'train'
    assert impl.parse_integers('100,50,100') == [50,100]
    with pytest.raises(ValueError):
        impl.parse_integers('1,2')


def test_corpus_split_integrity(tmp_path):
    processed = make_synthetic_repo(tmp_path)
    data, fields = impl.load_frames(processed/'master.csv', processed/'corpus.csv',
                                    processed/'splits.csv', None, None)
    assert fields['text_column'] == 'description_text'
    assert data['split'].value_counts().to_dict() == {'train':52, 'validation':14, 'test':10}


def test_conflicting_corpus_rejected(tmp_path):
    processed = make_synthetic_repo(tmp_path)
    path = processed/'corpus.csv'
    df = pd.read_csv(path)
    df = pd.concat([df, df.iloc[:1].assign(description_text='DIFFERENT text')], ignore_index=True)
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Conflicting texts'):
        impl.load_frames(processed/'master.csv', path, processed/'splits.csv', None, None)


def test_selection_uses_fold_only():
    args = Namespace(min_df=1, max_df=1.0, max_features=100)
    vec = impl.vectorizer_factory(args)
    X = vec.fit_transform(['alpha banana happy movie', 'banana movie scene happy',
                           'alpha scene banana movie'])
    assert 'neverintraining' not in vec.vocabulary_
    xdev = vec.transform(['neverintraining movie banana'])
    assert xdev.shape[1] == X.shape[1]
    order, f, p = impl.ordered_feature_rank(X, np.array([10,40,60]))
    assert len(order) == X.shape[1]


def test_paired_bootstrap_zero_difference():
    y = np.arange(0, 20, dtype=float)
    pred = y + 3
    got, draws = impl.paired_bootstrap(y, pred, pred, seed=4, reps=200)
    assert got['paired_mae_improvement'] == 0
    assert np.all(draws == 0)
    assert got['ci95_lower'] == got['ci95_upper'] == 0


def test_paired_bootstrap_known_advantage():
    y = np.arange(0, 20, dtype=float)
    got, draws = impl.paired_bootstrap(y, y+2, y+1, seed=4, reps=200)
    assert abs(got['paired_mae_improvement'] - 1) < 1e-9
    assert got['ci95_lower'] > 0


def test_rule_retains_baseline_for_small_improvement():
    cv = pd.DataFrame([
        {'model': 'tfidf_ridge_direct','family':'direct','size':100,'cv_mean_mae':20},
        {'model': 'tfidf_kbest4_ridge','family':'kbest','size':4,'cv_mean_mae':19.9},
        {'model': 'tfidf_svd3_ridge','family':'svd','size':3,'cv_mean_mae':21},
    ])
    choices = impl.choose_models(cv, min_improvement_pct=1.0)
    assert choices['raw_best']['model'] == 'tfidf_kbest4_ridge'
    assert choices['retained']['model'] == 'tfidf_ridge_direct'


def test_full_synthetic_run(tmp_path):
    processed = make_synthetic_repo(tmp_path)
    args = basic_args(tmp_path, processed)
    report = impl.run(args)
    assert report['train_films'] == 52 and report['validation_films'] == 14
    assert report['heldout_test_films_not_evaluated'] == 10
    assert report['selection_is_train_only']
    assert not report['validation_used_for_model_selection']
    path = tmp_path/'output'
    predictions = pd.read_csv(path/'validation_predictions.csv')
    assert len(predictions) == 14
    assert not predictions['film_id'].str.startswith('F0007').any()
    metrics = pd.read_csv(path/'validation_metrics.csv')
    assert 'tfidf_ridge_direct' in set(metrics.model)
    assert any(str(x).startswith('tfidf_svd') for x in metrics.model)
    assert any(str(x).startswith('tfidf_kbest') for x in metrics.model)
    assert (path/'cv_mae_comparison.png').exists()
    assert (path/'paired_bootstrap_results.csv').exists()
    assert (path/'selected_supervised_terms.csv').exists()
    assert (path/'svd_component_variance.csv').exists()
    assert len(pd.read_csv(path/'cv_fold_metrics.csv')) == 10
    assert (path/'analysis_summary.json').is_file()
    assert report['final_fit_details']['final_svd_full_rank_fitted'] == 7


def test_results_reproducible(tmp_path):
    processed = make_synthetic_repo(tmp_path)
    args = basic_args(tmp_path, processed)
    report1 = impl.run(args)
    preds1 = pd.read_csv(tmp_path/'output'/'validation_predictions.csv')
    report2 = impl.run(args)
    preds2 = pd.read_csv(tmp_path/'output'/'validation_predictions.csv')
    pd.testing.assert_frame_equal(preds1, preds2)
    assert report1['decisions']['retained']['model'] == report2['decisions']['retained']['model']
