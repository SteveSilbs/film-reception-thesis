#!/usr/bin/env python3
"""Run prior scikit-learn TF-IDF scripts in isolated thesis copies, then compare.

Only stdlib imports here; sklearn is needed in the user experiment environment.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

EXCLUDE_DIRS = {'.git', '.hg', '.svn', '__pycache__', '.pytest_cache', '.mypy_cache',
                '.ruff_cache', 'node_modules', 'DMC_TFIDF_Stopword_Comparison_v01'}
METRIC_REGEX = re.compile(r'(?i)^(?:mae|rmse|mse|r2|r_squared|r2_score|mean_absolute_error|mean_squared_error|root_mean_squared_error|accuracy|accuracy_score|f1|f1_score|auc|roc_auc|precision|recall|explained_variance|silhouette(?:_score)?)(?:_(?:mean|std|oof|train|validation|test|cv|macro|weighted|micro|fold|score))*$')
IDENTITY_KEYS = ('target', 'model', 'model_name', 'candidate', 'representation', 'analyzer', 'alpha',
                 'split', 'set', 'dataset', 'period', 'fold', 'cv_fold', 'scoring', 'metric_name',
                 'feature_type', 'text_source', 'vectorizer', 'c', 'kernel', 'segment', 'group')
ABS_WIN = re.compile(r'(?i)(?:[a-z]:[\\/]|\\\\[^\\]+\\[^\\]+)')


def stamp():
    return dt.datetime.now().strftime('%Y%m%d_%H%M%S')


def as_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ['message']
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def find_scripts(repo):
    sdir = repo / 'scripts'
    results = []
    paths = list(sdir.rglob('*.py')) if sdir.is_dir() else []
    paths += list(repo.glob('Run_*TFIDF*.ps1')) + list(repo.glob('Run_*Corpus*.ps1'))
    for f in sorted(set(paths), key=lambda x: str(x).lower()):
        try:
            body = f.read_text(encoding='utf-8-sig', errors='replace')
        except OSError:
            continue
        name = f.name.lower()
        relative = f.relative_to(repo).as_posix()
        core_name = bool(re.search(r'chapter_?2[_\.]?2|phase_?2[_\.]?2', name))
        version = re.search(r'v0?([3-7])(?:\D|$)', name)
        tfidf_text = ('tfidf' in body.lower() or 'tf-idf' in body.lower()
                      or 'tfidf' in name or 'tf-idf' in name)
        direct = ('TfidfVectorizer' in body or 'CountVectorizer' in body or 'TfidfTransformer' in body)
        if f.suffix.lower() == '.ps1':
            group = 'extra' if ('tfidf' in name or 'corpus' in name) else 'other'
        elif core_name and version:
            group = 'core'
        elif ('tfidf' in name or 'cross_corpus' in name or 'word_tfidf' in name) and (tfidf_text or direct):
            group = 'extra'
        else:
            group = 'other'
        if group == 'other' and not (direct or tfidf_text):
            continue
        commented = '\n'.join(line for line in body.splitlines() if not line.lstrip().startswith('#'))
        risk = bool(ABS_WIN.search(commented))
        results.append(dict(path=relative, batch=group,
                            direct_vectorizer=('yes' if direct else 'no'),
                            references_tfidf=('yes' if tfidf_text else 'no'),
                            absolute_windows_path_risk=('YES' if risk else 'no'),
                            version=(version.group(1) if version else ''),
                            kind=f.suffix.lower()))
    # Prefer known PowerShell entry points over a Python script whose CLI args
    # might be supplied in that wrapper; don't run both automatically.
    pss = [r for r in results if r['batch'] == 'extra' and r['kind'] == '.ps1']
    for rec in results:
        if rec['batch'] != 'extra' or rec['kind'] != '.py':
            continue
        stem = Path(rec['path']).stem.lower().replace('run_', '').replace('build_', '')
        for ps in pss:
            ps_stem = Path(ps['path']).stem.lower().replace('run_', '')
            if ('word_tfidf' in stem and 'word_tfidf' in ps_stem) or ('cross_corpus' in stem and 'cross_corpus' in ps_stem):
                rec['batch'] = 'extra_python_alternative'
                break
    return results


def choose_scripts(inventory, batch):
    allowed = {'Core': {'core'}, 'Extra': {'extra'}, 'All': {'core', 'extra'}}[batch]
    selected = [rec for rec in inventory if rec['batch'] in allowed]
    return sorted(selected, key=lambda r: (0 if r['batch'] == 'core' else 1,
                                           int(r['version']) if r['version'] else 99,
                                           r['path'].lower()))


def file_summary(root):
    count, size = 0, 0
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.lower().startswith('.venv') and
                   not (Path(dirpath) / d).is_symlink()]
        for name in files:
            f = Path(dirpath) / name
            if f.is_symlink():
                continue
            try:
                count += 1
                size += f.stat().st_size
            except OSError:
                pass
    return count, size


def ignore_files(dirpath, names):
    excluded = []
    for n in names:
        p = Path(dirpath) / n
        if (n in EXCLUDE_DIRS or n.lower().startswith('.venv') or
                p.is_symlink() or n in {'Thumbs.db', '.DS_Store'}):
            excluded.append(n)
    return excluded


def snapshot_reports(repo):
    snapshot = {}
    root = repo / 'reports'
    if not root.exists():
        return snapshot
    for f in root.rglob('*'):
        if not f.is_file() or f.is_symlink():
            continue
        try:
            st = f.stat()
            snapshot[f.relative_to(repo).as_posix()] = (st.st_size, st.st_mtime_ns)
        except OSError:
            pass
    return snapshot


def updated_report_files(repo, before):
    after = snapshot_reports(repo)
    return {k for k, st in after.items() if before.get(k) != st}


def verify_patch(kit, log_dir):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(kit / 'patch'), env.get('PYTHONPATH')]))
    env['DMC_SW_MODE'] = 'english'
    code = '''from sklearn.feature_extraction.text import TfidfVectorizer
x = ['the wolf meets the fox', 'the fox eats food']
for kind, kwargs in [('word', {'analyzer':'word'}), ('char_wb', {'analyzer':'char_wb','ngram_range':(3,5)})]:
    p = TfidfVectorizer(**kwargs).fit(x)
    a = p.build_analyzer()
    if kind == 'word':
        assert 'the' not in a(x[0]) and 'wolf' in a(x[0]), a(x[0])
    else:
        assert 'the' not in p.build_preprocessor()(x[0]).lower().split(), p.build_preprocessor()(x[0])
        assert 'wolf' in p.build_preprocessor()(x[0]).lower().split()
print('PASS: scikit-learn word/char_wb preprocessing intervention verified')
'''
    (log_dir / 'smoke_program.py').write_text(code, encoding='utf-8')
    t = subprocess.run([sys.executable, str(kit / 'patch' / 'launch.py'), str(log_dir / 'smoke_program.py')], env=env, capture_output=True, text=True)
    (log_dir / 'patch_smoketest.txt').write_text(t.stdout + t.stderr, encoding='utf-8')
    if t.returncode:
        raise RuntimeError('Stopword patch smoke test failed. See logs/patch_smoketest.txt. ' + t.stderr[-1000:])


def run_jobs(repo, clone, scripts, label, kit, results_dir, skip_absolute):
    records = []
    logs = results_dir / 'logs' / label
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['DMC_SW_MODE'] = label
    env['DMC_SW_AUDIT_LOG'] = str((logs / 'vectorizer_events.jsonl').resolve())
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str((kit / 'patch').resolve()), str(clone), env.get('PYTHONPATH')]))
    env['MPLBACKEND'] = 'Agg'
    # This signals to downstream code only. Input data and groups are never changed.
    for idx, s in enumerate(scripts, start=1):
        script_file = clone / s['path']
        env['DMC_SW_SCRIPT'] = s['path']
        logfile = logs / f'{idx:02d}_{script_file.stem}.log'
        if s['absolute_windows_path_risk'] == 'YES' and skip_absolute:
            records.append(dict(mode=label, script=s['path'], status='BLOCKED_HARDCODED_ABSOLUTE_PATH', exit_code='', seconds='', log=str(logfile)))
            logfile.write_text('Blocked: possible hard-coded Windows absolute path. See README for -AllowAbsolutePaths.\n', encoding='utf-8')
            continue
        if script_file.suffix.lower() == '.ps1':
            if os.name != 'nt':
                records.append(dict(mode=label, script=s['path'], status='SKIPPED_PS1_NON_WINDOWS', exit_code='', seconds='', log=str(logfile)))
                continue
            cmd = ['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script_file)]
        else:
            cmd = [sys.executable, str(kit / 'patch' / 'launch.py'), str(script_file)]
        print(f'  [{label}] {idx}/{len(scripts)} {s["path"]}', flush=True)
        t0 = time.monotonic()
        with logfile.open('w', encoding='utf-8', errors='replace') as out:
            out.write('COMMAND: ' + ' '.join(cmd) + '\n')
            out.write('WORKDIR: ' + str(clone) + '\n\n')
            out.flush()
            try:
                proc = subprocess.run(cmd, cwd=clone, env=env, stdout=out, stderr=subprocess.STDOUT)
                rc = proc.returncode
                status = 'PASS' if rc == 0 else 'FAILED'
            except Exception as exc:
                rc = -1
                status = 'FAILED_LAUNCH'
                out.write('\nEXCEPTION: ' + repr(exc) + '\n')
        records.append(dict(mode=label, script=s['path'], status=status, exit_code=rc,
                            seconds=round(time.monotonic()-t0, 2), log=str(logfile)))
        print(f'    {status} (exit={rc})', flush=True)
    return records


def is_metric(key):
    key = str(key).strip().lower().replace('-', '_').replace(' ', '_')
    return METRIC_REGEX.fullmatch(key) is not None or re.fullmatch(r'(?:train|validation|val|test|oof|cv|holdout|dev)_(?:mae|rmse|mse|r2|r_squared|accuracy|f1|auc|roc_auc)(?:_(?:mean|std|score))?', key) is not None


def numeric(x):
    if isinstance(x, bool) or x is None:
        return None
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def row_identity(row, index):
    details = []
    normalized = {str(k).lower().strip(): v for k, v in row.items()}
    for k in IDENTITY_KEYS:
        v = normalized.get(k)
        if v is not None and str(v).strip() and len(str(v)) < 140:
            details.append(f'{k}={str(v).strip()}')
    # Index distinguishes repeated CV folds or metrics with no model/target info.
    return '|'.join(details) if details else f'row={index}'


def extract_csv(file):
    out = {}
    try:
        with file.open('r', encoding='utf-8-sig', newline='', errors='replace') as fh:
            reader = csv.DictReader(fh)
            headers = [c.strip().lower() for c in (reader.fieldnames or [])]
            in_long_form = ('metric' in headers or 'metric_name' in headers) and any(c in headers for c in ('value','metric_value','score'))
            if not reader.fieldnames or not (any(is_metric(c) for c in reader.fieldnames) or in_long_form):
                return out
            for i, row in enumerate(reader):
                if i > 15000:  # safeguards against row-level predictions, not summary metrics
                    break
                identity = f'row={i}|' + row_identity(row, i)
                row_lc = {str(k).strip().lower():v for k,v in row.items()}
                label = row_lc.get('metric_name') or row_lc.get('metric')
                val = row_lc.get('value', row_lc.get('metric_value', row_lc.get('score')))
                if label and is_metric(str(label)) and (fv := numeric(val)) is not None:
                    out[(identity, str(label).strip().lower())] = fv
                for col, value in row.items():
                    if is_metric(col) and (v := numeric(value)) is not None:
                        out[(identity, col.strip().lower())] = v
    except (OSError, UnicodeError, csv.Error):
        pass
    return out


def extract_json(file):
    try:
        content = json.loads(file.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    out = {}
    counter = [0]
    def walk(obj, trail):
        counter[0] += 1
        if counter[0] > 50000 or len(trail) > 14:
            return
        if isinstance(obj, dict):
            label = obj.get('metric_name', obj.get('metric'))
            val = obj.get('value', obj.get('metric_value', obj.get('score')))
            if label and is_metric(str(label)) and (fv := numeric(val)) is not None:
                out[('/'.join(trail), str(label).strip().lower())] = fv
            for key, val in obj.items():
                if is_metric(key) and (v := numeric(val)) is not None:
                    out[('/'.join(trail), str(key).lower())] = v
                elif isinstance(val, (dict, list)):
                    walk(val, trail + [str(key)])
        elif isinstance(obj, list):
            for i, value in enumerate(obj[:5000]):
                if isinstance(value, dict):
                    ident = row_identity(value, i)
                    walk(value, trail + [f'row={i}|'+ident])
                elif isinstance(value, (dict, list)):
                    walk(value, trail + [str(i)])
    walk(content, [])
    return out


def extract_txt(file):
    out = {}
    expression = re.compile(r'(?i)\b(mae|rmse|mse|r2|r_squared|auc|f1|accuracy)\s*[=:]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)')
    try:
        with file.open('r', encoding='utf-8-sig', errors='replace') as f:
            for i, line in enumerate(f):
                if i > 12000:
                    break
                for m in expression.finditer(line):
                    v = numeric(m.group(2))
                    if v is not None:
                        out[(f'line={i+1} '+line[:m.start()].strip()[:70], m.group(1).lower())] = v
    except OSError:
        pass
    return out


def read_metrics(repo, allowed_files=None):
    results = {}
    root = repo / 'reports'
    if not root.is_dir():
        return results
    for file in root.rglob('*'):
        if not file.is_file() or file.suffix.lower() not in ('.json', '.csv', '.txt'):
            continue
        rel = file.relative_to(repo).as_posix()
        if allowed_files is not None and rel not in allowed_files:
            continue
        try:
            if file.stat().st_size > 12_000_000:
                continue
        except OSError:
            continue
        m = extract_csv(file) if file.suffix.lower() == '.csv' else (extract_json(file) if file.suffix.lower() == '.json' else extract_txt(file))
        for (ident, metric), value in m.items():
            results[(rel, ident, metric)] = value
    return results


def direction(metric):
    if metric.startswith(('mae', 'mse', 'rmse', 'mean_absolute_', 'mean_squared_', 'root_mean_squared_')):
        return 'lower'
    return 'higher'


def comparisons(old, new, label, restrict=None):
    rows = []
    keys = sorted(set(old) | set(new))
    for key in keys:
        file, ident, metric = key
        if restrict is not None and file not in restrict:
            continue
        a, b = old.get(key), new.get(key)
        if a is None or b is None:
            status = 'NO_MATCH'
            delta = pct = ''
        else:
            delta = round(b-a, 8)
            pct = round(100 * (a-b)/abs(a), 5) if a != 0 and direction(metric) == 'lower' else (round(100 * (b-a)/abs(a), 5) if a != 0 else '')
            if label.startswith('HISTORICAL_'):
                status = 'MATCH' if math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-6) else 'DRIFT'
            else:
                status = 'IMPROVED' if (delta < 0 if direction(metric)=='lower' else delta > 0) else ('WORSE' if delta else 'TIE')
        rows.append(dict(comparison=label, artifact=file, identity=ident, metric=metric,
                         lower_or_higher_is_better=direction(metric), baseline=a if a is not None else '',
                         english_or_rerun=b if b is not None else '', difference_new_minus_old=delta,
                         percent_improvement=pct, verdict=status))
    return rows


def aggregate_audit(results_dir):
    rows = []
    for p in sorted((results_dir/'logs').rglob('vectorizer_events.jsonl')):
        for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                row = json.loads(line)
                row['log_file'] = str(p)
                rows.append(row)
            except json.JSONDecodeError:
                continue
    count = Counter((r.get('mode'), r.get('script'), r.get('type'), r.get('analyzer'), r.get('treatment')) for r in rows)
    return [dict(mode=k[0], script=k[1], vectorizer=k[2], analyzer=k[3], treatment=k[4],
                 build_analyzer_calls=v) for k, v in sorted(count.items(), key=lambda x: str(x[0]))]


def html_table(rows, cols, limit=100):
    h = '<table><thead><tr>' + ''.join('<th>'+html.escape(c)+'</th>' for c in cols) + '</tr></thead><tbody>'
    for r in rows[:limit]:
        h += '<tr>' + ''.join('<td>'+html.escape(str(r.get(c,'')))+'</td>' for c in cols) + '</tr>'
    return h + '</tbody></table>'


def write_report(results_dir, meta, runs, audit, cmp_rows, inventory):
    counts = Counter(x['verdict'] for x in cmp_rows if x['comparison']=='RERUN_NONE_VS_ENGLISH')
    actual = sum(1 for r in audit if r['mode']=='english' and r['treatment'] in ('ENGLISH_WORD_FILTER','ENGLISH_PRECHAR_FILTER') and r['build_analyzer_calls']>0)
    full = [r for r in cmp_rows if r['comparison']=='RERUN_NONE_VS_ENGLISH' and r['verdict'] != 'NO_MATCH']
    baseline_checks=[r for r in cmp_rows if r['comparison']=='HISTORICAL_VS_RERUN_NONE' and r['verdict']!='NO_MATCH']
    drift=sum(1 for r in baseline_checks if r['verdict']=='DRIFT')
    complete = bool(actual and full and all(r['status']=='PASS' for r in runs))
    info = (('PAIRED COMPARISON COMPLETE — BASELINE DRIFT DETECTED' if drift else ('PAIRED COMPARISON COMPLETE — HISTORICAL PARITY UNVERIFIED' if not baseline_checks else 'SUCCESSFUL PAIRED COMPARISON')) if complete else 'PARTIAL / UNVERIFIED: read run logs and coverage inventory')
    meta.update({'comparison_status':info, 'paired_metric_rows':len(full), 'english_treatment_types_observed':actual,
                 'historical_metric_checks':len(baseline_checks),'historical_baseline_drift_count':drift,
                 'paired_metric_verdict_counts':dict(counts), 'scripts_passed':sum(r['status']=='PASS' for r in runs),
                 'scripts_attempted':len(runs)})
    (results_dir/'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    style = '''<style>body{font:15px/1.5 system-ui,Arial,sans-serif;color:#222;max-width:1350px;margin:30px auto;padding:0 22px}h1,h2{color:#19345b}table{border-collapse:collapse;width:100%;font-size:12px;margin:14px 0;display:block;overflow-x:auto}th,td{border:1px solid #ddd;padding:5px 8px;text-align:left;white-space:nowrap}th{background:#e9edf5;position:sticky;top:0}tr:nth-child(even){background:#f8f9fc}code{background:#f4f5f7;padding:2px 4px}p{max-width:900px}</style>'''
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>DMC TF-IDF English Stopwords Paired Re-run</title>',style,
             '<h1>Chapter 2 TF-IDF — stopword experiment</h1>',
             '<p><b>'+html.escape(info)+'</b></p>',
             '<p>Paired comparison: both conditions ran in separate copies of the same local repository. '
             'The English treatment filters whole words for word-vectorizers; character/char_wb models '
             'first remove stopwords from preprocessed text, then build character n-grams. '
             'The latter is <b>not</b> equivalent to setting <code>stop_words="english"</code> on a character vectorizer.</p>',
             '<p><b>Headline:</b> '+str(len(full))+' matched numeric metrics; '+html.escape(str(dict(counts)))+'. '
             'Historical baseline checks: '+str(len(baseline_checks))+', differing: '+str(drift)+'. '
             'A better CV metric is not automatically independent validation improvement. '
             'Do not claim a held-out test result unless that exact split was explicitly evaluated.</p>',
             '<h2>Executed scripts</h2>',html_table(runs,['mode','script','status','exit_code','seconds','log'],200),
             '<h2>Observed vectorizer behavior</h2>',html_table(audit,['mode','script','vectorizer','analyzer','treatment','build_analyzer_calls'],100),
             '<h2>Rerun without stopwords versus rerun with English stopwords</h2>',
             html_table([r for r in cmp_rows if r['comparison']=='RERUN_NONE_VS_ENGLISH'],
                        ['artifact','identity','metric','baseline','english_or_rerun','difference_new_minus_old','percent_improvement','verdict'],160),
             '<h2>Original historical reports versus new no-stopword rerun</h2>',
             '<p>This checks baseline reproducibility; investigate differences before attributing results to stopwords.</p>',
             html_table([r for r in cmp_rows if r['comparison']=='HISTORICAL_VS_RERUN_NONE'],
                        ['artifact','identity','metric','baseline','english_or_rerun','difference_new_minus_old','verdict'],60),
             '<h2>Full files</h2><p>See <code>metrics_comparison.csv</code>, <code>scripts_run.csv</code>, '
             '<code>vectorizer_coverage.csv</code>, <code>script_inventory.csv</code>, and script logs. '
             'Detailed output copies are under <code>work/none/reports</code> and <code>work/english/reports</code>.</p>',
             '<p><b>Interpretation:</b> +% improvement means a reduction in MAE/RMSE or an increase in R². '
             'It is calculated relative to the absolute baseline value, which can be misleading near zero. '
             'Missing matches are reported as NO_MATCH; they are not tied or zero changes.</p>',
             '</html>']
    (results_dir/'COMPARISON_REPORT.html').write_text('\n'.join(parts), encoding='utf-8')
    lines = ['DMC STOPWORD RERUN COMPARISON',info, '',f'Paired metrics: {len(full)}',
             f'Paired verdicts: {dict(counts)}',f'Scripts completed PASS: {meta["scripts_passed"]}/{len(runs)}',
             '', 'Please open COMPARISON_REPORT.html in a web browser.',
             'See metrics_comparison.csv and logs for full details.',
             'Do not call this an exact original-model reproduction if scripts were missing or failed.',
             'No data was downloaded; all corpora were read from the user thesis project.']
    (results_dir/'READ_RESULTS_FIRST.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'+info)
    print('Paired metric rows:',len(full),' Treatment configurations observed:', actual)
    print('REPORT:', results_dir/'COMPARISON_REPORT.html')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--kit', required=True, type=Path)
    ap.add_argument('--batch', choices=['Inventory','Core','Extra','All'], default='Core')
    ap.add_argument('--allow-absolute-paths', action='store_true')
    args=ap.parse_args()
    repo=args.repo.resolve()
    kit=args.kit.resolve()
    if not (repo/'scripts').is_dir() or not (repo/'reports').is_dir():
        ap.error('Repository must contain scripts/ and reports/ folders.')
    inventory=find_scripts(repo)
    if args.batch == 'Inventory':
        target=repo.parent/'DMC_Stopword_Comparison_Runs'/('inventory_'+stamp())
        target.mkdir(parents=True,exist_ok=True)
        as_csv(target/'script_inventory.csv',inventory)
        print('Found',len(inventory),'relevant/adjacent scripts. Inventory:',target/'script_inventory.csv')
        for rec in inventory:
            print(' ',rec['batch'].ljust(27),rec['path'])
        return 0
    selected=choose_scripts(inventory,args.batch)
    if not selected:
        print('ERROR: No matching runnable scripts discovered for batch',args.batch)
        print('Run: .\\Run_Stopword_Comparison.ps1 -Batch Inventory')
        return 3
    nfiles,nbytes=file_summary(repo)
    print(f'Discovered {len(selected)} programs for {args.batch}. Project copy: {nfiles:,} files, {nbytes/1e9:.2f} GB per mode.')
    print('The source project is NOT the execution working directory. Each mode gets a separate physical copy.')
    if nbytes > 40*1e9:
        print('ERROR: Project is over 40 GB. A full paired copy would be unusually expensive.')
        print('Reduce source tree size first (without deleting needed raw data) or make a separate small thesis repo copy.')
        return 4
    output=repo.parent/'DMC_Stopword_Comparison_Runs'/f'{stamp()}_{args.batch.lower()}'
    output.mkdir(parents=True,exist_ok=False)
    as_csv(output/'script_inventory.csv',inventory)
    (output/'logs').mkdir(exist_ok=True)
    original_metrics=read_metrics(repo)
    print(f'Historical metrics already present: {len(original_metrics)}')
    modes=['none','english']
    for label in modes:
        clone=output/'work'/label
        print(f'Copying source project to: {clone}',flush=True)
        shutil.copytree(repo,clone,ignore=ignore_files,symlinks=False)
    verify_patch(kit,output/'logs')
    mode_metrics={}
    changed_by_mode={}
    all_runs=[]
    for label in modes:
        clone=output/'work'/label
        before=snapshot_reports(clone)
        all_runs+=run_jobs(repo,clone,selected,label,kit,output,skip_absolute=not args.allow_absolute_paths)
        changed=updated_report_files(clone,before)
        changed_by_mode[label]=changed
        mode_metrics[label]=read_metrics(clone,changed)
        print(f'Changed or created {len(changed)} reports files; {len(mode_metrics[label])} numeric metric cells.',flush=True)
    as_csv(output/'scripts_run.csv',all_runs)
    audit=aggregate_audit(output)
    as_csv(output/'vectorizer_coverage.csv',audit)
    comparison=[]
    comparison+=comparisons(mode_metrics['none'],mode_metrics['english'],'RERUN_NONE_VS_ENGLISH',
                            restrict=changed_by_mode['none'] & changed_by_mode['english'])
    comparison+=comparisons(original_metrics,mode_metrics['none'],'HISTORICAL_VS_RERUN_NONE',
                            restrict=changed_by_mode['none'])
    as_csv(output/'metrics_comparison.csv',comparison)
    meta={'timestamp':dt.datetime.now().isoformat(), 'batch':args.batch,
          'source_repository':str(repo),'experiment_workspace':str(output),
          'source_project_file_count':nfiles,'source_project_copy_bytes':nbytes,
          'python_executable':sys.executable,'selected_scripts':[s['path'] for s in selected],
          'modes':modes,'original_historical_metric_cells':len(original_metrics),
          'changed_reports':{key:len(value) for key,value in changed_by_mode.items()},
          'metrics_extracted':{key:len(value) for key,value in mode_metrics.items()},
          'science_note':'word: native English stopword filter; char/char_wb: English word removal before char n-gram generation; same originals and CV script; must check coverage and logs.',
          'limitations':'Cannot infer metrics where scripts use nonstandard formats, nor patch custom tokenizers or TF-IDF Transformer pipelines without CountVectorizer; hard-coded paths blocked unless explicitly allowed.'}
    write_report(output,meta,all_runs,audit,comparison,inventory)
    if not (output/'COMPARISON_REPORT.html').exists():
        return 5
    if meta['paired_metric_rows']==0 or meta['english_treatment_types_observed']==0:
        print('WARNING: No verified paired effect. See script inventory and logs.')
        return 6
    return 0

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Interrupted; source project unaffected by work clones.',file=sys.stderr)
        raise SystemExit(130)
    except Exception as ex:
        print('ERROR:',repr(ex),file=sys.stderr)
        raise
