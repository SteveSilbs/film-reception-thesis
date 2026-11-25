from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from plot_next15_actor_trends import (normalize_panel, fit_actor_line, rank_actors,
                                      run, parse_args, check_rank_parity)


def synthetic_panel(n=36):
    data = []
    for i in range(n):
        # Number of films decreases strictly with rank.
        total = n + 22 - i
        actor = f'SYNTH_{i:02d}'
        for j in range(total):
            x = 1973.25 + j * 0.57
            data.append({'person_id': f'synth_{i:02d}', 'actor_name': actor,
                         'film_key': f'fake_{i:02d}_{j:03d}',
                         'film_title': f'Synthetic Film {i} {j}',
                         'release_year': int(x), 'decimal_year': x,
                         'critic_score': float(65 + (i-7)*0.05 - 1.24 * (x - 1973.25)),
                         'audience_score': float(53 + (i-7)*0.05 + 0.76 * (x - 1973.25))})
    return pd.DataFrame(data)


def test_rank_next15_is_not_top15():
    panel = normalize_panel(synthetic_panel())
    rank = rank_actors(panel)
    next15 = rank.iloc[15:30]
    assert next15.actor_name.tolist() == [f'SYNTH_{i:02d}' for i in range(15, 30)]
    assert next15['rank'].tolist() == list(range(16, 31))
    assert (next15.n_films.to_numpy() == np.arange(43, 28, -1)).all()


def test_fitted_linear_lines_exact():
    p = normalize_panel(synthetic_panel(32))
    a = p[p.person_id == 'synth_20']
    c = fit_actor_line(a, 'critic_score')
    u = fit_actor_line(a, 'audience_score')
    assert c['slope_per_decade'] == pytest.approx(-12.4, abs=1e-10)
    assert u['slope_per_decade'] == pytest.approx(7.6, abs=1e-10)
    assert c['fit_score_at_start'] == pytest.approx(a.critic_score.iloc[0], abs=1e-10)
    assert c['fit_score_at_end'] == pytest.approx(a.critic_score.iloc[-1], abs=1e-10)
    assert c['n_distinct_release_years'] >= 3


def test_missing_scores_rejected():
    p = synthetic_panel(31)
    p.loc[0, 'critic_score'] = float('nan')
    with pytest.raises(ValueError, match='missing'):
        normalize_panel(p)


def test_duplicate_score_conflict_rejected():
    p = synthetic_panel(31)
    extra = p.iloc[[0]].copy()
    extra.loc[extra.index[0], 'critic_score'] = 88.0
    p = pd.concat([p, extra], ignore_index=True)
    with pytest.raises(ValueError, match='Conflicting'):
        normalize_panel(p)


def test_end_to_end_synthetic_full_five_outputs(tmp_path: Path):
    repo = tmp_path / 'repo'
    ppath = repo / 'reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz'
    ppath.parent.mkdir(parents=True)
    synthetic_panel().to_csv(ppath, index=False, compression='gzip')
    args = parse_args(['--repo-root', str(repo), '--allow-ranking-drift'])
    summary = run(args)
    assert summary['status'] == 'PASS_NEXT15_LINEAR_TRENDS'
    assert summary['parity']['top30_exact_rank_name_and_count_parity'] is False
    assert len(summary['selected_actors']) == 15
    assert summary['selected_actors'][0]['name'] == 'SYNTH_15'
    out = repo / 'reports/chapter3/next15_actor_linear_trends_v01'
    for name in ['01_next15_critic_score_linear_trends.png',
                 '02_next15_audience_score_linear_trends.png',
                 '01_next15_critic_score_linear_trends.svg',
                 '02_next15_audience_score_linear_trends.svg',
                 'next15_actor_selection.csv', 'next15_actor_film_points.csv',
                 'next15_fitted_linear_trends.csv', 'run_summary.json']:
        assert (out / name).exists(), name
    fits = pd.read_csv(out / 'next15_fitted_linear_trends.csv')
    assert len(fits) == 30
    assert np.allclose(fits.loc[fits.target == 'critic_score', 'slope_per_decade'], -12.4)
    assert np.allclose(fits.loc[fits.target == 'audience_score', 'slope_per_decade'], 7.6)
    assert json.loads((out/'run_summary.json').read_text())['source']['mode'] == 'previously_generated_film_panel'


def test_original_actor_panel_slope_parity_if_available():
    """Optional local sanity: the original previously generated top-15 film points were available."""
    p = Path('/mnt/data/Actor_Plots.zip')
    if not p.exists():
        pytest.skip('Original Actor_Plots.zip is not in this environment')
    with zipfile.ZipFile(p) as z:
        import io
        films = pd.read_csv(io.BytesIO(z.read('top15_actor_film_points.csv')))
        slopes = pd.read_csv(io.BytesIO(z.read('top15_actor_slope_details.csv')))
    for a in slopes.itertuples(index=False):
        d = films.loc[films.person_id == a.person_id]
        k = 'critic_score' if a.measure == 'critic' else 'audience_score'
        obs = fit_actor_line(d, k)
        assert obs['slope_per_decade'] == pytest.approx(a.slope_per_decade, abs=1e-8)


def test_automatic_master_bridge_fallback(tmp_path: Path):
    repo = tmp_path / 'repo'
    d = synthetic_panel(35)
    # Explicit actor credit bridge and one canonical film row per film_key.
    master = d[['film_key', 'release_year', 'critic_score', 'audience_score', 'film_title']].drop_duplicates('film_key')
    master = master.rename(columns={'film_key': 'imdb_id', 'film_title': 'title'}).copy()
    master['release_date_theaters'] = master.release_year.astype(str) + '-06-01'
    bridge = d[['person_id', 'film_key', 'actor_name']].rename(columns={'actor_name': 'person_name'}).copy()
    bridge['role'] = 'actor'
    mpath = repo / 'data/processed/synthetic_master.csv'
    bpath = repo / 'reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz'
    mpath.parent.mkdir(parents=True)
    bpath.parent.mkdir(parents=True)
    master.to_csv(mpath, index=False)
    bridge.to_csv(bpath, index=False, compression='gzip')
    result = run(parse_args(['--repo-root', str(repo), '--master', str(mpath), '--allow-ranking-drift']))
    assert result['source']['mode'] == 'canonical_master_plus_phase5l_bridge'
    assert result['source']['original_actor_join_audit']['matched_distinct_actors'] == 35
    assert result['selected_actors'][0]['rank'] == 16
