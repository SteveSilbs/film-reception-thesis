#!/usr/bin/env python3
"""DMC Chapter 3: actor film-reception career trajectories (descriptive, no prediction)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

MASTER_DEFAULT = Path('data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet')
BRIDGE_DEFAULT = Path('reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz')
OUTPUT_DEFAULT = Path('reports/chapter3/actor_career_trajectories_v01')
SCORES = [('critic_score', 'Critic'), ('audience_score', 'Audience')]
DATE_CANDIDATES = [
    'release_date_us_preferred', 'release_date_theaters',
    'us_theatrical_release_date', 'release_date_us', 'release_date',
]
TITLE_CANDIDATES = ['title', 'film_title', 'movie_title', 'title_primary']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Input missing: {path}')
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path)
    if str(path).lower().endswith(('.csv', '.csv.gz')):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f'Unsupported file format: {path}')


def pick(df: pd.DataFrame, possibilities: list[str], purpose: str, required: bool = True):
    for c in possibilities:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f'Cannot identify {purpose}. Candidate columns {possibilities}. Available: {list(df.columns)}')
    return None


def clean_key(s: pd.Series) -> pd.Series:
    return s.astype('string').fillna('').str.strip()


def role_is_actor(s: pd.Series) -> pd.Series:
    # Phase 5L uses role=actor. Allow explicit acting-category synonyms only.
    return s.fillna('').astype(str).str.strip().str.lower().isin(
        ['actor', 'actress', 'acting', 'cast', 'principal_cast', 'principal cast'])


def build_panel(master: pd.DataFrame, bridge: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    original_bridge_rows = len(bridge)
    role_col = pick(bridge, ['role', 'credit_role', 'person_role', 'entity_role', 'entity_type'], 'acting credit role')
    people_col = pick(bridge, ['person_id', 'imdb_person_id', 'nconst', 'entity_id'], 'stable actor identifier')
    bridge_key_col = pick(bridge, ['film_key', 'imdb_id', 'film_id'], 'bridge film identifier')
    name_col = pick(bridge, ['person_name', 'actor_name', 'name', 'entity_name'], 'actor name', required=False)
    b = bridge.loc[role_is_actor(bridge[role_col]), [people_col, bridge_key_col] + ([name_col] if name_col else [])].copy()
    b.columns = ['person_id', 'source_film_key'] + (['actor_name'] if name_col else [])
    b['person_id'] = clean_key(b['person_id'])
    b['source_film_key'] = clean_key(b['source_film_key'])
    b = b[(b.person_id != '') & (b.source_film_key != '')].copy()
    if name_col is None:
        b['actor_name'] = b['person_id']
    else:
        b['actor_name'] = b['actor_name'].fillna('').astype(str).str.strip()
        b.loc[b.actor_name.eq(''), 'actor_name'] = b.loc[b.actor_name.eq(''), 'person_id']
    total_acting_rows = len(b)
    duplicate_credit_rows = int(b.duplicated(['person_id', 'source_film_key']).sum())
    b = b.drop_duplicates(['person_id', 'source_film_key'], keep='first').copy()

    for score, _ in SCORES:
        if score not in master.columns:
            raise ValueError(f'Master has no {score}.')
    year_col = pick(master, ['release_year', 'year'], 'canonical release year')
    m = master.copy()
    for col in ['imdb_id', 'film_id']:
        if col in m.columns:
            m[col] = clean_key(m[col])
    match_candidates = []
    for col in ['imdb_id', 'film_id']:
        if col in m.columns:
            ids = set(m.loc[m[col] != '', col])
            overlap = int(b.source_film_key.isin(ids).sum())
            match_candidates.append((overlap, col))
    if not match_candidates:
        raise ValueError('Canonical master has neither imdb_id nor film_id.')
    match_count, join_col = max(match_candidates)
    coverage = match_count / max(1, len(b))
    if coverage < 0.9:
        raise ValueError(f'Unsafe actor-film linkage: best bridge-to-master match is {join_col} at {coverage:.1%}. Inspect keys rather than guessing.')
    if m[join_col].eq('').any():
        m = m.loc[m[join_col] != ''].copy()
    if m[join_col].duplicated().any():
        raise ValueError(f'Master {join_col} contains duplicate film identifiers: refusing many-to-many merge')

    m['release_year_source'] = pd.to_numeric(m[year_col], errors='coerce')
    m['critic_score'] = pd.to_numeric(m.critic_score, errors='coerce')
    m['audience_score'] = pd.to_numeric(m.audience_score, errors='coerce')
    for score, _ in SCORES:
        non_missing = m[score].notna()
        if (~m.loc[non_missing, score].between(0, 100)).any():
            raise ValueError(f'Canonical {score} outside 0–100; score parsing or data inconsistent')

    title_col = pick(m, TITLE_CANDIDATES, 'movie title', required=False)
    m['film_title_canonical'] = m[title_col].fillna('').astype(str) if title_col else ''

    # Year is authoritative. Use an exact date only when its year agrees with
    # canonical release_year; try all documented date fields in priority order.
    m['has_valid_release_date'] = False
    m['decimal_year'] = m['release_year_source'] + 0.5
    m['release_date_for_order'] = pd.NaT
    m['release_date_source'] = ''
    existing_date_cols = [c for c in DATE_CANDIDATES if c in m.columns]
    for c in existing_date_cols:
        raw = m[c].astype('string').str.strip()
        # A bare four-digit year is not an exact release date.
        raw = raw.mask(raw.str.fullmatch(r'\d{4}').fillna(False))
        parsed = pd.to_datetime(raw, errors='coerce', utc=True, format='mixed')
        valid = parsed.notna() & parsed.dt.year.eq(m['release_year_source']) & ~m['has_valid_release_date']
        if not valid.any():
            continue
        per_year = np.where(parsed.dt.is_leap_year.fillna(False), 366., 365.)
        fractions = (parsed.dt.dayofyear - 1) / per_year
        m.loc[valid, 'decimal_year'] = m.loc[valid, 'release_year_source'] + fractions.loc[valid]
        m.loc[valid, 'release_date_for_order'] = parsed.loc[valid].dt.tz_localize(None)
        m.loc[valid, 'release_date_source'] = c
        m.loc[valid, 'has_valid_release_date'] = True
    best_date_col = existing_date_cols[0] if existing_date_cols else None
    cols = [join_col, 'film_title_canonical', 'release_year_source', 'decimal_year',
            'has_valid_release_date', 'release_date_for_order', 'release_date_source', 'critic_score', 'audience_score']
    panel = b.merge(m[cols], left_on='source_film_key', right_on=join_col,
                    how='inner', validate='many_to_one', indicator=True)
    if join_col != 'source_film_key':
        panel = panel.drop(columns=[join_col])
    panel = panel.rename(columns={'source_film_key': 'film_key', 'film_title_canonical': 'film_title',
                                  'release_year_source': 'release_year'})
    panel['release_year'] = pd.to_numeric(panel['release_year'], errors='coerce')
    missing_year = int(panel.release_year.isna().sum())
    panel = panel.loc[panel.release_year.notna() & panel.critic_score.notna() & panel.audience_score.notna()].copy()
    panel['release_year'] = panel.release_year.astype(int)
    panel['film_title'] = panel.film_title.replace('', pd.NA).fillna(panel.film_key)
    panel = panel.sort_values(['person_id', 'decimal_year', 'film_key'], kind='stable')
    audit = {
        'bridge_rows_original': original_bridge_rows, 'acting_rows_before_dedupe': total_acting_rows,
        'duplicate_actor_film_credit_rows_removed': duplicate_credit_rows,
        'acting_rows_deduplicated': len(b), 'join_column_master': join_col,
        'pre_join_coverage_actor_film_rows': round(coverage, 6),
        'matched_actor_film_rows_with_both_scores_and_year': int(len(panel)),
        'matched_distinct_films': int(panel.film_key.nunique()),
        'matched_distinct_actors': int(panel.person_id.nunique()),
        'matched_year_missing_after_join_before_filter': missing_year,
        'date_columns_available': existing_date_cols,
        'date_source_usage': {str(k):int(v) for k,v in panel.release_date_source.value_counts().items()},
        'film_rows_with_full_date': int(panel.has_valid_release_date.sum()),
        'film_rows_year_only': int((~panel.has_valid_release_date).sum()),
    }
    return panel, audit


def calculate_slopes(panel: pd.DataFrame, score: str) -> pd.DataFrame:
    """OLS slopes across all observed films, score points per year; no fit if duration is zero."""
    d = panel[['person_id', 'decimal_year', score]].dropna().copy()
    d['x2'] = d.decimal_year ** 2
    d['xy'] = d.decimal_year * d[score]
    d['y2'] = d[score] ** 2
    agg = d.groupby('person_id', sort=False).agg(
        n=(score, 'size'), sx=('decimal_year', 'sum'), sy=(score, 'sum'),
        sx2=('x2', 'sum'), sxy=('xy', 'sum'), sy2=('y2', 'sum'),
        min_x=('decimal_year', 'min'), max_x=('decimal_year', 'max')
    )
    # Centered sums; slight rounding near zero is removed by positive threshold.
    sxx = agg.sx2 - (agg.sx ** 2) / agg.n
    sxy = agg.sxy - agg.sx * agg.sy / agg.n
    syy = agg.sy2 - (agg.sy ** 2) / agg.n
    enough = (agg.n >= 2) & (agg.max_x - agg.min_x > 0) & (sxx > 1e-8)
    agg[f'{score}_slope_per_year'] = np.where(enough, sxy / sxx.replace(0., np.nan), np.nan)
    agg[f'{score}_slope_per_decade'] = 10 * agg[f'{score}_slope_per_year']
    # R2 for regression with intercept, 0 for constant outcomes if finite slope.
    r2 = np.where((syy > 1e-8) & enough, np.clip((sxy ** 2) / (sxx * syy), 0, 1), np.nan)
    agg[f'{score}_r2'] = r2
    return agg[[f'{score}_slope_per_year', f'{score}_slope_per_decade', f'{score}_r2', 'n']].rename(columns={'n': f'{score}_n'})


def career_table(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.sort_values(['person_id', 'decimal_year', 'film_key'], kind='stable')
    grouped = d.groupby('person_id', sort=False)
    first = grouped.first()[['actor_name', 'film_key', 'film_title', 'release_year', 'decimal_year',
                             'has_valid_release_date', 'critic_score', 'audience_score']].add_prefix('first_')
    last = grouped.last()[['film_key', 'film_title', 'release_year', 'decimal_year',
                           'has_valid_release_date', 'critic_score', 'audience_score']].add_prefix('last_')
    counts = grouped.agg(n_films=('film_key', 'nunique'), n_distinct_release_years=('release_year', 'nunique'),
                         n_full_date=('has_valid_release_date', 'sum'))
    t = first.join(last).join(counts)
    t['observed_span_years'] = t.last_decimal_year - t.first_decimal_year
    t['observed_span_calendar_years'] = t.last_release_year - t.first_release_year
    t['first_year_film_ties'] = grouped['release_year'].transform('min').eq(d.release_year).groupby(d.person_id).sum()
    t['last_year_film_ties'] = grouped['release_year'].transform('max').eq(d.release_year).groupby(d.person_id).sum()
    for score, _ in SCORES:
        t[f'{score}_change_first_last'] = t[f'last_{score}'] - t[f'first_{score}']
        t = t.join(calculate_slopes(d, score))
    # A release-year tie with incomplete dates cannot establish an exact first/last.
    year_stats = d.groupby(['person_id','release_year']).agg(
        n=('film_key','size'), missing_dates=('has_valid_release_date', lambda x: int((~x).sum())),
        unique_times=('decimal_year','nunique')
    )
    first_keys = pd.MultiIndex.from_arrays([t.index, t.first_release_year], names=['person_id','release_year'])
    last_keys = pd.MultiIndex.from_arrays([t.index, t.last_release_year], names=['person_id','release_year'])
    fs, ls = year_stats.reindex(first_keys), year_stats.reindex(last_keys)
    t['first_endpoint_order_uncertain'] = (fs.n.to_numpy() > 1) & (
        (fs.missing_dates.to_numpy() > 0) | (fs.unique_times.to_numpy() < fs.n.to_numpy()))
    t['last_endpoint_order_uncertain'] = (ls.n.to_numpy() > 1) & (
        (ls.missing_dates.to_numpy() > 0) | (ls.unique_times.to_numpy() < ls.n.to_numpy()))
    t['endpoint_eligible'] = ((t.n_films >= 2) & (t.observed_span_calendar_years >= 1)
                              & ~t.first_endpoint_order_uncertain & ~t.last_endpoint_order_uncertain)
    t['slope_eligible'] = (t.n_films >= 3) & (t.observed_span_calendar_years >= 1)
    # OLS summaries in same-calendar-year careers have no defensible annual trajectory.
    for score, _ in SCORES:
        for suffix in ['slope_per_year','slope_per_decade','r2']:
            t.loc[t.observed_span_calendar_years < 1, f'{score}_{suffix}'] = np.nan
    t['robust_career_eligible'] = (t.n_films >= 5) & (t.observed_span_calendar_years >= 10)
    # Same-year endpoints not used for primary paired comparisons; within-year order may be unknown.
    t = t.reset_index().rename(columns={'first_actor_name':'actor_name'})
    return t


def categorize(delta: pd.Series, band: float = 0) -> pd.Series:
    if band < 0:
        raise ValueError('Neutral band cannot be negative')
    return pd.Series(np.select([delta < -band, delta > band], ['Down', 'Up'], default='Neutral'),
                     index=delta.index)


def setup_axes(ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.18)


def savefig(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=210, bbox_inches='tight')
    plt.close()


def fig_first_last(t: pd.DataFrame, out: Path):
    sub = t.loc[t.endpoint_eligible]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharex=True, sharey=True)
    for ax, (score, label) in zip(axes, SCORES):
        ax.scatter(sub[f'first_{score}'], sub[f'last_{score}'], s=8, alpha=.12, rasterized=True)
        ax.plot([0, 100], [0, 100], '--', linewidth=1)
        ax.set_xlim(-2, 102); ax.set_ylim(-2, 102); ax.set_aspect('equal', adjustable='box')
        setup_axes(ax, f'{label}: first vs. last observed film\nN={len(sub):,} actors',
                   'Earliest observed film score (0–100)', 'Latest observed film score (0–100)')
    fig.suptitle('Actor career endpoints within the film corpus (dashed line: no change)', fontsize=13)
    savefig(out/'01_first_vs_last_critic_audience.png')


def fig_changes(t: pd.DataFrame, out: Path, band: float, *, alt: bool = False):
    sub = t.loc[t.endpoint_eligible]
    labels = ['Down', 'Neutral', 'Up']
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5), sharey=True)
    counts = []
    for ax, (score, label) in zip(axes, SCORES):
        c = categorize(sub[f'{score}_change_first_last'], band).value_counts().reindex(labels, fill_value=0)
        counts.append(c)
        rects = ax.bar(labels, c.values)
        ax.bar_label(rects, padding=3, fmt='%d')
        setup_axes(ax, f'{label} endpoint movement', 'First-to-last score change', 'Number of actors')
        ax.set_ylim(0, max(1, max(c.values))*1.15)
    fig.suptitle(f'First-to-last change; Neutral = within ±{band:g} points (N={len(sub):,})', fontsize=13)
    savefig(out/('02c_up_down_neutral_5point_sensitivity.png' if alt else '02_up_down_neutral_counts.png'))
    if alt:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (score, label) in zip(axes, SCORES):
        ax.hist(sub[f'{score}_change_first_last'].dropna(), bins=np.arange(-102.5, 105, 5))
        ax.axvline(0, linestyle='--', linewidth=1)
        setup_axes(ax, f'{label} score difference', 'Latest minus earliest score (points)', 'Number of actors')
        ax.set_xlim(-100, 100)
    fig.suptitle('Distribution of first-to-last observed film-score differences', fontsize=13)
    savefig(out/'02b_first_last_change_histograms.png')


def fig_slopes(t: pd.DataFrame, out: Path):
    sub = t.loc[t.slope_eligible]
    robust = sub.loc[sub.robust_career_eligible]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (score, label) in zip(axes, SCORES):
        vals = robust[f'{score}_slope_per_decade'].dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if not vals.empty:
            lo, hi = np.percentile(vals, [1, 99])
            if lo == hi: lo -= 1; hi += 1
            ax.hist(vals, bins=50, range=(lo, hi))
            ax.axvline(0, linewidth=1, linestyle='--')
        setup_axes(ax, f'{label}: per-actor OLS slope\nN={len(vals):,} actors',
                   'Score points / 10 observed years', 'Number of actors')
    fig.suptitle('All-film fitted slopes: robust support (≥5 films, ≥10 calendar years)\nHistograms clip outer 1% of slopes for display only', fontsize=12)
    savefig(out/'03_slope_histograms_robust.png')
    fig, ax = plt.subplots(figsize=(7.2, 6.5))
    x = robust.critic_score_slope_per_decade
    y = robust.audience_score_slope_per_decade
    valid = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    ax.scatter(x, y, s=10, alpha=.15, rasterized=True)
    if len(x):
        lox, hix = np.percentile(x, [1,99]); loy, hiy = np.percentile(y, [1,99])
        ax.set_xlim(lox-1, hix+1); ax.set_ylim(loy-1, hiy+1)
    ax.axhline(0, linestyle='--', linewidth=1); ax.axvline(0, linestyle='--', linewidth=1)
    setup_axes(ax, f'Critic vs audience career slopes (N={len(x):,})',
               'Critic score points per decade', 'Audience score points per decade')
    savefig(out/'03b_actor_critic_vs_audience_slopes.png')


def fig_example_careers(panel: pd.DataFrame, t: pd.DataFrame, out: Path, top_n: int):
    eligible = t.loc[t.robust_career_eligible].sort_values(
        ['n_films','observed_span_calendar_years','person_id'], ascending=[False,False,True])
    chosen = eligible.head(top_n)
    if chosen.empty:
        return
    ncols = 3
    nrows = math.ceil(len(chosen) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(14.6, max(4.0, 3.6*nrows)), sharey=True, squeeze=False)
    map_g = {name: g.sort_values(['decimal_year','film_key']) for name, g in panel[panel.person_id.isin(set(chosen.person_id))].groupby('person_id')}
    for ax, (_, actor) in zip(axs.flat, chosen.iterrows()):
        d = map_g[actor.person_id]
        xx = d.decimal_year.to_numpy(float)
        for score, name in SCORES:
            yy = d[score].to_numpy(float)
            line = ax.plot(xx, yy, marker='o', markersize=2.7, linewidth=.8, alpha=.65, label=name)[0]
            slope = actor[f'{score}_slope_per_year']
            if pd.notna(slope):
                b = float(yy.mean() - slope * xx.mean())
                ax.plot([xx.min(),xx.max()], [b + slope*xx.min(), b + slope*xx.max()],
                        linestyle='--', linewidth=1.5, color=line.get_color())
        ax.set_title(f"{str(actor.actor_name)[:29]} — {int(actor.n_films)} films\n"
                     f"C {actor.critic_score_slope_per_decade:+.1f}, A {actor.audience_score_slope_per_decade:+.1f} points/decade", fontsize=9)
        ax.set_ylim(0,100); ax.grid(alpha=.17)
        ax.set_xlabel('Film release year')
        ax.set_ylabel('RT score (0–100)')
    for ax in list(axs.flat)[len(chosen):]: ax.axis('off')
    first_ax = axs.flat[0]
    handles, labels = first_ax.get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], loc='upper right', ncol=2)
    fig.suptitle('Selected prolific actors: every observed film, with all-film OLS trends\n'
                 '(dashed = fitted trend; lines connect films, not continuous performance)', fontsize=12, y=1.005)
    savefig(out/'03c_sample_actor_all_film_trajectories.png')
    chosen[['person_id','actor_name','n_films','observed_span_calendar_years',
            'critic_score_slope_per_decade','audience_score_slope_per_decade']].to_csv(
        out/'example_actors_in_figure_03c.csv',index=False)



def fig_all_actor_overlay(panel: pd.DataFrame, t: pd.DataFrame, out: Path):
    """Actual observed actor polylines, all films, overlaid faintly for overview."""
    eligible_ids = set(t.loc[t.slope_eligible, 'person_id'])
    gpanel = panel.loc[panel.person_id.isin(eligible_ids)].sort_values(
        ['person_id','decimal_year','film_key'])
    lines = [g for _, g in gpanel.groupby('person_id', sort=False)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharex=True, sharey=True)
    max_span = 1.
    for ax, (score, label) in zip(axes, SCORES):
        segments = []
        for g in lines:
            years = g.decimal_year.to_numpy(float)
            max_span = max(max_span, float(years.max()-years.min()))
            yy = g[score].to_numpy(float)
            if len(years)>=3 and np.ptp(years)>=1:
                segments.append(np.column_stack((years-years.min(),yy)))
        if segments:
            collection = LineCollection(segments, linewidths=.4, alpha=.012, rasterized=True)
            ax.add_collection(collection)
        setup_axes(ax, f'{label}: all {len(segments):,} actor trajectories',
                   'Years since earliest observed film', 'Film RT score (0–100)')
        ax.set_ylim(0,100)
    for ax in axes: ax.set_xlim(0, max_span + .5)
    fig.suptitle('All eligible actors: one faint line per actor connecting ALL observed films\n'
                 '(Heavy overplotting is expected; use the individual example figure for detail)',fontsize=12)
    savefig(out/'03e_all_actor_film_trajectory_overlay.png')


def fig_all_actor_slope_rank(t: pd.DataFrame, out: Path):
    """Every slope-eligible actor appears as a point, making full coverage legible."""
    s = t.loc[t.slope_eligible].copy()
    fig, axes = plt.subplots(1,2,figsize=(12.8,4.7), sharey=False)
    for ax,(score,label) in zip(axes,SCORES):
        vals = s[f'{score}_slope_per_decade'].dropna().sort_values().to_numpy(float)
        if not len(vals): continue
        ax.scatter(np.arange(1,len(vals)+1), vals, alpha=.23, s=3, rasterized=True)
        lo,hi=np.percentile(vals,[1,99])
        ax.set_ylim(lo - .5, hi + .5)
        ax.axhline(0,linestyle='--',linewidth=1)
        setup_axes(ax, f'{label} slopes: {len(vals):,} actors',
                   'Actor rank (sorted by fitted slope)','OLS slope (score points / decade)')
    fig.suptitle('One point per slope-eligible actor (y-axis clips extreme 1% for display)',fontsize=12)
    savefig(out/'03d_every_actor_slope_rank.png')


def run(args):
    repo = Path(args.repo_root).expanduser().resolve()
    master_path = (repo / args.master).resolve() if not Path(args.master).is_absolute() else Path(args.master)
    bridge_path = (repo / args.bridge).resolve() if not Path(args.bridge).is_absolute() else Path(args.bridge)
    out = (repo / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f'Master  : {master_path}')
    print(f'Bridge  : {bridge_path}')
    print(f'Output  : {out}')
    panel, audit = build_panel(load_frame(master_path), load_frame(bridge_path))
    summary = career_table(panel)
    # sanity: first/last values must refer to actual records of the actor
    assert summary.person_id.nunique() == len(summary)
    assert panel.duplicated(['person_id','film_key']).sum() == 0
    if not len(summary):
        raise RuntimeError('No actor data matched; check bridge role and film linkage.')
    eligible = summary[summary.endpoint_eligible].copy()
    summary['critic_endpoint_category_exact'] = categorize(summary.critic_score_change_first_last, 0)
    summary['audience_endpoint_category_exact'] = categorize(summary.audience_score_change_first_last, 0)
    summary['critic_endpoint_category_with_band'] = categorize(summary.critic_score_change_first_last, args.neutral_band)
    summary['audience_endpoint_category_with_band'] = categorize(summary.audience_score_change_first_last, args.neutral_band)
    panel.drop(columns=['release_date_for_order'], errors='ignore').to_csv(out/'actor_film_score_panel.csv.gz',index=False,compression='gzip')
    summary.to_csv(out/'all_actors_first_last_and_ols_slopes.csv',index=False)
    eligible.to_csv(out/'actors_eligible_first_last.csv',index=False)
    counts = []
    for band in [0.0, 5.0, float(args.neutral_band)]:
        for score,label in SCORES:
            counts.extend({'outcome':label, 'neutral_threshold_points':band, 'category':cat,
                           'n_actors':int(categorize(eligible[f'{score}_change_first_last'],band).eq(cat).sum())}
                          for cat in ['Down','Neutral','Up'])
    pd.DataFrame(counts).drop_duplicates().to_csv(out/'career_change_category_counts.csv',index=False)
    # The single available diagram includes 0 or selected tolerance, but category CSV always includes both.
    fig_first_last(summary,out)
    fig_changes(summary,out,args.neutral_band)
    if args.neutral_band != 5.0:
        fig_changes(summary,out,5.0, alt=True)
    fig_slopes(summary,out)
    fig_example_careers(panel,summary,out,args.example_actors)
    fig_all_actor_slope_rank(summary,out)
    fig_all_actor_overlay(panel,summary,out)
    audit.update({
        'status':'COMPLETE_DESCRIPTIVE_ACTOR_CAREER_TRAJECTORIES',
        'source_master_sha256':sha256(master_path), 'source_bridge_sha256':sha256(bridge_path),
        'full_corpus_actor_profiles':int(len(summary)),
        'single_film_actor_profiles':int((summary.n_films==1).sum()),
        'endpoint_eligible_actors_n_ge_2_distinct_years_unambiguous':int(summary.endpoint_eligible.sum()),
        'endpoint_actors_excluded_due_to_first_or_last_year_tie':int(((summary.first_endpoint_order_uncertain | summary.last_endpoint_order_uncertain) & (summary.n_films >= 2) & (summary.observed_span_calendar_years >= 1)).sum()),
        'slope_eligible_actors_n_ge_3_distinct_years':int(summary.slope_eligible.sum()),
        'robust_actors_n_ge_5_span_ge_10_calendar_years':int(summary.robust_career_eligible.sum()),
        'neutral_band_in_primary_chart_points':args.neutral_band,
        'more_than_one_film_in_first_observed_year_actors':int((summary.first_year_film_ties>1).sum()),
        'more_than_one_film_in_last_observed_year_actors':int((summary.last_year_film_ties>1).sum()),
        'earliest_latest_mean_film_score_not_actor_performance':True,
        'sample_ends_at_2023_04_12_and_starts_1970':True,
        'complete_professional_careers_not_established':True,
        'no_random_train_test_splits':True,
        'mean_critic_first_last_change':float(eligible.critic_score_change_first_last.mean()) if len(eligible) else None,
        'mean_audience_first_last_change':float(eligible.audience_score_change_first_last.mean()) if len(eligible) else None,
        'median_critic_slope_per_decade_robust':float(summary.loc[summary.robust_career_eligible,'critic_score_slope_per_decade'].median()),
        'median_audience_slope_per_decade_robust':float(summary.loc[summary.robust_career_eligible,'audience_score_slope_per_decade'].median()),
        'notes': [
          'Scores belong to films, not to the quality of actor performances.',
          'Career boundaries are first/last films observed within the study corpus, not debut/retirement.',
          'One actor may appear in many films per year; stable film_id resolves same-time ties.',
          'Year-only entries are positioned at mid-year. Endpoints with uncertain same-year ordering are excluded from the primary endpoint comparison.',
          'Film scores are repeated across every credited actor; actor observations are not independent.',
          'No causal claim, historical release-week-score claim, or prediction claim is made.',
          'All available film scores from the canonical master; missing-score films excluded, eligibility documented.',
          'Slope is simple within-actor unadjusted OLS, not adjusted for genre, period, role prominence or exposure.',
        ],
    })
    (out/'analysis_summary.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
    readable = [
        'DMC Chapter 3 — Actor first/last and complete observed-film trajectories',
        f"Actors observed: {audit['full_corpus_actor_profiles']:,}",
        f"Actors with ≥2 films, distinct years, unambiguous endpoints: {audit['endpoint_eligible_actors_n_ge_2_distinct_years_unambiguous']:,}",
        f"Actors with ≥3 films in distinct years (OLS): {audit['slope_eligible_actors_n_ge_3_distinct_years']:,}",
        f"Robust support (≥5 films, ≥10 calendar years): {audit['robust_actors_n_ge_5_span_ge_10_calendar_years']:,}",
        f"Mean observed first-to-last critic score change: {audit['mean_critic_first_last_change']:.3f}",
        f"Mean observed first-to-last audience score change: {audit['mean_audience_first_last_change']:.3f}",
        f"Robust actors median critic slope, pts/decade: {audit['median_critic_slope_per_decade_robust']:.3f}",
        f"Robust actors median audience slope, pts/decade: {audit['median_audience_slope_per_decade_robust']:.3f}",
        'NB: These are observed 1970–2023 corpus trajectories, not complete actor careers.',
    ]
    (out/'summary.txt').write_text('\n'.join(readable)+'\n',encoding='utf-8')
    print('\n'.join(readable))
    print(f'Figures + CSVs saved: {out}')
    return audit


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',required=True, help='DMC thesis repo root')
    p.add_argument('--master',default=str(MASTER_DEFAULT))
    p.add_argument('--bridge',default=str(BRIDGE_DEFAULT))
    p.add_argument('--output',default=str(OUTPUT_DEFAULT))
    p.add_argument('--neutral-band', type=float, default=0.0,
                   help='Primary neutral category +/- this many score points (default 0 exact tie). A +/-5 alternative is also tabulated.')
    p.add_argument('--example-actors',type=int,default=12,
                   help='Number of prolific actor trajectories to show (default 12)')
    args=p.parse_args(argv)
    if args.neutral_band < 0 or args.example_actors < 1 or args.example_actors > 36:
        p.error('Use a nonnegative neutral band and 1–36 example actors.')
    return args


if __name__=='__main__':
    run(parse_args())
