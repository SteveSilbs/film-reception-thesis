#!/usr/bin/env python3
"""DMC Phase 6S v0.3: descriptive validation + frozen stratified blind review sample.

Reads only previously scored review parquet and film-level metadata for analytics;
produces aggregate diagnostics and a restricted pseudonymized sample registry.
NO raw review text, human labels, named critics, URLs, or score retraining.
Fresh/Rotten measures VERDICT CONCORDANCE only, NOT semantic ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import sys
import tempfile


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def word_bin(n: int) -> str:
    if n < 10:
        return 'under_10'
    if n < 25:
        return '10_to_24'
    if n < 50:
        return '25_to_49'
    return '50_plus'


def film_era(year: int) -> str:
    if year < 1990:
        return '1970_1989'
    if year < 2005:
        return '1990_2004'
    if year < 2015:
        return '2005_2014'
    return '2015_2023'


def rank_for_review(seed: str, review_key: str) -> int:
    # The sample is independent of input row order; first 128 SHA256 bits provide rank.
    return int.from_bytes(hashlib.sha256((str(seed) + ':' + review_key).encode('ascii')).digest()[:16], 'big')


@dataclass
class Cell:
    n: int = 0
    references: Counter = field(default_factory=Counter)
    tb: Counter = field(default_factory=Counter)
    vader: Counter = field(default_factory=Counter)
    method_pairs: Counter = field(default_factory=Counter)
    ref_tb: Counter = field(default_factory=Counter)
    ref_vader: Counter = field(default_factory=Counter)
    # Binary correct-vs-correct paired matrix on same nonneutral subset.
    comparable_correctness: Counter = field(default_factory=Counter)

    def add(self, ref: str, tb: str, vader: str) -> None:
        self.n += 1
        self.references[ref] += 1
        self.tb[tb] += 1
        self.vader[vader] += 1
        self.method_pairs[f'{tb}|{vader}'] += 1
        self.ref_tb[f'{ref}|{tb}'] += 1
        self.ref_vader[f'{ref}|{vader}'] += 1
        if tb != 'neutral' and vader != 'neutral':
            self.comparable_correctness[f'{int(tb == ref)}|{int(vader == ref)}'] += 1


def model_metrics(cell: Cell, model: str) -> dict:
    mapping = cell.ref_tb if model == 'textblob' else cell.ref_vader
    n = cell.n
    nonneutral = n - mapping['negative|neutral'] - mapping['positive|neutral']
    correct = mapping['negative|negative'] + mapping['positive|positive']
    neg_total = mapping['negative|negative'] + mapping['negative|positive']
    pos_total = mapping['positive|positive'] + mapping['positive|negative']
    recall_neg = mapping['negative|negative'] / neg_total if neg_total else None
    recall_pos = mapping['positive|positive'] / pos_total if pos_total else None
    return {
        'n': n,
        'negative_n': cell.tb['negative'] if model == 'textblob' else cell.vader['negative'],
        'neutral_n': cell.tb['neutral'] if model == 'textblob' else cell.vader['neutral'],
        'positive_n': cell.tb['positive'] if model == 'textblob' else cell.vader['positive'],
        'nonneutral_n': nonneutral,
        'neutral_abstain_fraction': (n - nonneutral) / n if n else None,
        'nonneutral_coverage': nonneutral / n if n else None,
        'strict_binary_reference_concordance': correct / n if n else None,
        'selective_reference_concordance': correct / nonneutral if nonneutral else None,
        'selective_negative_recall': recall_neg,
        'selective_positive_recall': recall_pos,
        'selective_balanced_reference_concordance': (recall_neg + recall_pos) / 2 if recall_neg is not None and recall_pos is not None else None,
        'reference_positive_n': cell.references['positive'],
        'reference_negative_n': cell.references['negative'],
    }


def strata(ref: str, words: int, is_top: bool) -> str:
    # Original v0.1 frozen eight strata; selection must not depend on model classes.
    return '|'.join((ref, 'short' if words < 10 else 'long', 'top' if is_top else 'other'))


def select_smallest(heap: list, max_count: int, rank: int, key: str, record: dict) -> None:
    # Store *negative* ranks so heap[0] is largest retained rank.
    entry = (-rank, key, record)
    if len(heap) < max_count:
        heapq.heappush(heap, entry)
    elif rank < -heap[0][0]:
        heapq.heapreplace(heap, entry)


def validate_inputs(root: Path, spec: dict):
    p_v2 = root / spec['input_report']
    v2 = read_json(p_v2)
    if v2.get('status') != 'PASS_V02_DUAL_SCORING' or v2.get('qa_count_mismatches'):
        raise ValueError('Phase 6S v0.2 did not pass its scoring gate')
    for key, expected in spec['v02_report_pins'].items():
        if v2.get(key) != expected:
            raise ValueError(f'Frozen v0.2 provenance mismatch: {key}')
    if v2['counts']['score_eligible_review_rows'] != spec['expected_review_rows']:
        raise ValueError('Unexpected canonical review count')
    if v2['counts']['unique_canonical_films'] != spec['expected_film_rows']:
        raise ValueError('Unexpected canonical film count')
    paths = {k: root / v2['outputs'][k] for k in ('review_parquet', 'film_parquet')}
    for k,p in paths.items():
        if not p.is_file() or sha256_file(p) != v2['output_sha256'][k]:
            raise ValueError(f'v0.2 immutable Parquet changed: {k}')
        if sha256_file(p) != spec['expected_input_sha256'][k]:
            raise ValueError(f'v0.2 input does not match validation-freeze pins: {k}')
    return v2, paths


def validate_year_map(master: Path, spec: dict) -> dict[str, int]:
    import pandas as pd
    year_field = spec['release_year_field']
    df = pd.read_parquet(master, columns=['film_id', year_field])
    if len(df) != spec['expected_film_rows'] or df['film_id'].isna().any() or not df['film_id'].is_unique:
        raise ValueError('Canonical master identity is not a unique 13,180-film spine')
    if df[year_field].isna().any():
        raise ValueError('Missing release year in canonical film population')
    mapping = {}
    for ident, year in zip(df['film_id'], df[year_field]):
        try:
            y = int(year)
        except (ValueError, TypeError):
            raise ValueError(f'Invalid film release year for film_id {ident}') from None
        if not 1970 <= y <= 2023:
            raise ValueError('Release year outside canonical 1970–2023 population')
        mapping[str(ident).strip()] = y
    return mapping


def run(root: Path, spec: dict, batch_size=40000) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    v2, paths = validate_inputs(root, spec)
    design_path = root / 'config/phase6s_design_freeze_v01.json'
    if sha256_file(design_path) != spec['v02_report_pins']['design_v01_sha256']:
        raise ValueError('Historical v0.1 design freeze changed')
    original_design = read_json(design_path)
    manual = original_design['validation']['manual_coding']
    if (manual['planned_total_reviews'] != 400 or manual['planned_double_coded_reviews'] != 80 or
            manual['selection_seed'] != 6202601 or manual['target_per_stratum_if_available'] != 50 or
            manual['primary_strata'] != ['Fresh/Rotten','Top Critic status','under_10_words_vs_at_least_10_words']):
        raise ValueError('Unexpected original v0.1 human annotation plan')
    if (spec['annotation_sampling']['seed'] != manual['selection_seed'] or
            spec['annotation_sampling']['per_cell'] != manual['target_per_stratum_if_available']):
        raise ValueError('v0.3 annotation sampling must inherit original v0.1 plan')
    master = root / spec['canonical_master_path']
    years = validate_year_map(master, spec)
    pf = pq.ParquetFile(paths['review_parquet'])
    required = {'film_id','review_key_sha256','reference_label','textblob_class','vader_class','words_in_excerpt','is_top_critic'}
    missing = required - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f'v0.2 review Parquet missing columns: {sorted(missing)}')
    if pf.metadata.num_rows != spec['expected_review_rows']:
        raise ValueError('Unexpected review Parquet row count')
    registry_target = root / spec['outputs']['sample_registry_parquet']
    report_dir = root / spec['outputs']['report_directory']
    artifacts = [registry_target, *(report_dir / n for n in ('report.json','summary.txt','validation_groups.csv','sample_strata_counts.csv'))]
    if any(p.exists() for p in artifacts):
        raise FileExistsError('v0.3 output already exists; refuse to overwrite. Move/archive it first after reviewing.')

    cells: dict[tuple[str, str], Cell] = defaultdict(Cell)
    populations: Counter = Counter()
    sample_heaps: dict[str,list] = defaultdict(list)
    seen_reviews = set()
    ids_seen = set()
    seed = spec['annotation_sampling']['seed']
    sample_size = spec['annotation_sampling']['per_cell']
    n=0
    for batch in pf.iter_batches(batch_size=batch_size,columns=sorted(required)):
        cols = batch.to_pydict()
        for j in range(batch.num_rows):
            n+=1
            fid=str(cols['film_id'][j]); key=cols['review_key_sha256'][j]
            if fid not in years:
                raise ValueError('Noncanonical film ID in v0.2 review Parquet')
            if (not isinstance(key,str) or len(key)!=64 or any(c not in '0123456789abcdef' for c in key) or key in seen_reviews):
                raise ValueError('Invalid or duplicate review hash')
            seen_reviews.add(key)
            ids_seen.add(fid)
            ref=cols['reference_label'][j]; tb=cols['textblob_class'][j]; vd=cols['vader_class'][j]
            words=cols['words_in_excerpt'][j]; top=cols['is_top_critic'][j]
            if ref not in ('positive','negative') or tb not in ('positive','neutral','negative') or vd not in ('positive','neutral','negative'):
                raise ValueError('Invalid sentiment category')
            if not isinstance(words,int) or words<1 or not isinstance(top,bool):
                raise ValueError('Invalid words_in_excerpt/is_top_critic column')
            scopes=(('overall','all'), ('critic_type','top' if top else 'other'),
                    ('length',word_bin(words)), ('release_era',film_era(years[fid])), ('reference',ref))
            for g in scopes:
                cells[g].add(ref,tb,vd)
            s=strata(ref,words,top)
            populations[s]+=1
            sample_record={'film_id':fid, 'review_key_sha256':key, 'sampling_stratum':s}
            select_smallest(sample_heaps[s], sample_size, rank_for_review(seed,key), key, sample_record)
    if n != spec['expected_review_rows'] or len(ids_seen) != v2['counts']['films_with_text']:
        raise ValueError('Review scan did not reproduce v0.2 review/film coverage')
    full=cells[('overall','all')]
    if any(full.tb[k] != v for k,v in v2['textblob_classes'].items()) or any(full.vader[k] != v for k,v in v2['vader_classes'].items()):
        raise ValueError('Model class totals do not reproduce v0.2')
    if any(full.method_pairs[k] != v for k,v in v2['method_class_cross_tab'].items()):
        raise ValueError('Model cross-tab does not reproduce v0.2')
    if any(full.ref_tb[k]!=v for k,v in v2['reference_vs_textblob_cross_tab'].items()) or any(full.ref_vader[k]!=v for k,v in v2['reference_vs_vader_cross_tab'].items()):
        raise ValueError('Reference cross-tabs do not reproduce v0.2')

    selected=[]; strata_info=[]
    for s in sorted(populations):
        entries=sorted(sample_heaps[s], key=lambda x:(-x[0],x[1]))
        pop=populations[s]
        take=len(entries)
        strata_info.append({'sampling_stratum':s,'population_n':pop,'sample_n':take,'inverse_selection_weight':pop/take})
        for _, key, record in entries:
            selected.append({**record,'sampling_cell_n':pop,'sampling_draw_n':take,'inverse_selection_weight':pop/take})
    if len(strata_info) != 8 or len(selected) != manual['planned_total_reviews']:
        raise ValueError('Original sample design cannot draw 8 balanced groups of 50')
    double_keys=set()
    double_per_cell = manual['planned_double_coded_reviews'] // len(strata_info)
    if double_per_cell * len(strata_info) != manual['planned_double_coded_reviews']:
        raise ValueError('Double-coded target cannot be split evenly across frozen strata')
    for stratum in sorted(populations):
        entries=[entry for entry in selected if entry['sampling_stratum']==stratum]
        chosen=sorted(entries,key=lambda e:(rank_for_review(str(seed)+'-DOUBLE',e['review_key_sha256']),e['review_key_sha256']))[:double_per_cell]
        double_keys.update(e['review_key_sha256'] for e in chosen)
    if len(double_keys) != 80:
        raise ValueError('Reliability sample is not 80 unique excerpts')
    for i,entry in enumerate(selected,1):
        entry['annotation_id']=f'S{i:04d}'
        entry['double_code']=entry['review_key_sha256'] in double_keys
    sample_rows=[{'annotation_id':s['annotation_id'], 'review_key_sha256':s['review_key_sha256'],
                  'film_id':s['film_id'], 'sampling_stratum':s['sampling_stratum'],
                  'sampling_cell_n':s['sampling_cell_n'], 'sampling_draw_n':s['sampling_draw_n'],
                  'inverse_selection_weight':s['inverse_selection_weight'], 'double_code':s['double_code']} for s in selected]
    summaries=[]
    for (group,level),cell in sorted(cells.items()):
        for model in ('textblob','vader'):
            summaries.append({'group':group,'level':level,'model':model,**model_metrics(cell,model)})
    # Only aggregate counts and anonymized sampling registry are exported.
    import pandas as pd
    with tempfile.TemporaryDirectory(prefix='dmc_phase6s_v03_') as tmp:
        tmp_path=Path(tmp)
        tmp_report=tmp_path/'report.json';tmp_summary=tmp_path/'summary.txt'
        tmp_groups=tmp_path/'validation_groups.csv';tmp_strata=tmp_path/'sample_strata_counts.csv';tmp_reg=tmp_path/'sample.parquet'
        pd.DataFrame.from_records(summaries).to_csv(tmp_groups,index=False,float_format='%.12g',lineterminator='\n')
        pd.DataFrame.from_records(strata_info).to_csv(tmp_strata,index=False,float_format='%.12g',lineterminator='\n')
        registry_schema=pa.schema([pa.field('annotation_id',pa.string()),pa.field('review_key_sha256',pa.string()),
                    pa.field('film_id',pa.string()),pa.field('sampling_stratum',pa.string()),
                    pa.field('sampling_cell_n',pa.int64()),pa.field('sampling_draw_n',pa.int64()),
                    pa.field('inverse_selection_weight',pa.float64()), pa.field('double_code',pa.bool_())])
        pq.write_table(pa.Table.from_pylist(sample_rows,schema=registry_schema),tmp_reg,compression='snappy')
        pair=full.comparable_correctness
        paired={'both_correct':pair['1|1'],'textblob_only_correct':pair['1|0'],
                'vader_only_correct':pair['0|1'],'neither_correct':pair['0|0'],
                'both_nonneutral_n':sum(pair.values())}
        report={
            'phase':'6S','version':'v0.3','status':'PASS_V03_VALIDATION_AND_BLIND_SAMPLE',
            'interpretation':'DESCRIPTIVE_VERDICT_CONCORDANCE_ONLY_NO_GOLD_STANDARD_ACCURACY',
            'n_review_scores':n,'n_films_with_text':len(ids_seen),
            'film_release_year_field':spec['release_year_field'],
            'textblob':model_metrics(full,'textblob'),
            'vader':model_metrics(full,'vader'),
            'exact_3way_method_agreement_n':sum(k.split('|')[0] == k.split('|')[1] and v or 0 for k,v in full.method_pairs.items()),
            'paired_common_nonneutral':paired,
            'sample_plan':{'seed':seed,'method':'deterministic SHA256-ranked independent per stratum',
                'strata':'Fresh/Rotten × TopCritic status × <10-vs-≥10 words (original v0.1 design)',
                'strata_nonempty':len(strata_info),'per_cell_cap':sample_size,
                'sample_n':len(selected),'double_coded_n':len(double_keys),'blinded_review_text_not_exported':True,
                'annotation_setup':'Use separate local-only excerpt resolver; coders must not receive registry or model outputs',
                'sampling_nonrepresentative':True, 'inverse_selection_weights_recorded':True,
                'selection_frozen_in_original_v01':True},
            'input_hashes':{'v02_review_parquet':sha256_file(paths['review_parquet']),
                 'v02_film_parquet':sha256_file(paths['film_parquet']),
                 'v02_report':sha256_file(root/spec['input_report']),
                 'v03_spec':sha256_file(root/'config/phase6s_v03_validation_spec.json'),
                 'master_release_year_metadata':sha256_file(master)},
            'output_paths':{'validation_groups':spec['outputs']['report_directory']+'/validation_groups.csv',
                'sample_strata':spec['outputs']['report_directory']+'/sample_strata_counts.csv',
                'sample_registry':spec['outputs']['sample_registry_parquet']},
            'warnings':['Rotten Tomatoes Fresh/Rotten labels are editorial verdicts, not an independent human text-sentiment gold standard.',
                'TextBlob/VADER agreement and reference alignment are descriptive; no inference or causal interpretation.',
                'Selective non-neutral metrics have different denominators; compare models on the same-review subset.',
                'Reviews are clustered within films, critics and publications. No review-level iid confidence intervals.',
                'Human sample is intentionally stratified and nonrepresentative; use design weights for population estimation.',
                'Review identifier hashes in the sample registry are pseudonymous, not anonymous. Keep registry local.']}
        report['output_sha256']={'validation_groups':sha256_file(tmp_groups),'sample_strata':sha256_file(tmp_strata),
                  'sample_registry':sha256_file(tmp_reg)}
        tmp_report.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',encoding='utf-8')
        summary=(f'DMC PHASE 6S v0.3 — VERDICT-CONCORDANCE VALIDATION & BLIND HUMAN SAMPLE\n'
                 f'STATUS: {report["status"]}\n'
                 f'Canonical review excerpts: {n:,}\n'
                 f'TextBlob non-neutral coverage: {report["textblob"]["nonneutral_coverage"]:.4%}\n'
                 f'VADER non-neutral coverage: {report["vader"]["nonneutral_coverage"]:.4%}\n'
                 f'Exact model 3-class agreement: {report["exact_3way_method_agreement_n"]/n:.4%}\n'
                 f'Same-review two-model non-neutral comparison N: {paired["both_nonneutral_n"]:,}\n'
                 f'Blinded review sample selected (without text): {len(selected):,} in {len(strata_info)} frozen strata; double-coded={len(double_keys)}\n'
                 'No gold-standard accuracy claim, model retraining, or prior phase changes.\n')
        tmp_summary.write_text(summary,encoding='utf-8')
        destinations={tmp_report:report_dir/'report.json',tmp_summary:report_dir/'summary.txt',
            tmp_groups:report_dir/'validation_groups.csv',tmp_strata:report_dir/'sample_strata_counts.csv',tmp_reg:registry_target}
        registry_target.parent.mkdir(parents=True,exist_ok=True)
        report_dir.mkdir(parents=True,exist_ok=True)
        for src,dst in destinations.items():
            if dst.exists():
                raise FileExistsError(f'v0.3 output unexpectedly appeared: {dst}')
        published=[]
        try:
            for src,dst in destinations.items():
                os.replace(src,dst)
                published.append(dst)
        except OSError:
            for dst in reversed(published):
                dst.unlink(missing_ok=True)
            raise
    print(summary)
    print(f'Report: {report_dir/"report.json"}')
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    args=p.parse_args(argv)
    try:
        root=args.root.resolve();spec=read_json(root/'config/phase6s_v03_validation_spec.json')
        run(root,spec)
        return 0
    except Exception as exc:
        print(f'PHASE 6S v0.3 FAILED: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
