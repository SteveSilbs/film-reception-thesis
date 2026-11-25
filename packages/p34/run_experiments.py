#!/usr/bin/env python3
"""Reproducible, paired None-vs-English-stopword ablation of original thesis scripts.

All original scripts are shipped unmodified. The English-arm sources are copied
and patched *only* in the specific TfidfVectorizer stop_words=None arguments.
The original thesis repo and its reports are never modified by the launcher.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

PACKAGES={
    'word_svd':dict(batch='1', source='DMC_Word_TFIDF_DimReduction_v011', entry='run_word_tfidf_pca.py',
                    args=['--repo-root','{repo}','--source','plot','--reducer','svd','--n-components','200','--output','{out}'],
                    quick_args=['--n-components','50'], description='Plot word TF-IDF / TruncatedSVD + Ridge'),
    'word_selection':dict(batch='1', source='DMC_Word_TFIDF_FeatureSelection_v02',entry='run_tfidf_feature_selection_v02.py',
                    args=['--repo-root','{repo}','--output','{out}'],quick_args=['--quick'],
                    description='Plot word TF-IDF / Ridge, SVD and SelectKBest'),
    'matched_plot_review':dict(batch='1',source='DMC_Chapter2_Matched_Corpus_TFIDF_v01',entry='matched_tfidf.py',
                    args=['--repo-root','{repo}','--output','{out}'],
                    quick_args=['--quick','--bootstrap-repetitions','100','--randomization-repetitions','100'],
                    description='Matched Critic-Score comparison of plot vs review text'),
    'review_ridge':dict(batch='2', source='DMC_Chapter2_Cross_Corpus_Text_Analysis_v011',entry='cross_corpus_analysis.py',
                    args=['--repo-root','{repo}','--mode','reviews','--output','{out}'],
                    quick_args=['--quick'],description='Review-text word TF-IDF + Ridge (Critic Score)'),
    'divisive':dict(batch='2',source='DMC_Chapter2_Divisive_Review_TFIDF_Features_v01',entry='divisive_review_tfidf_v01.py',
                    args=['--repo','{repo}','--output','{out}'],quick_args=[],
                    description='Divisive word features, Signed Gap / Absolute Gap'),
    'review_ablation':dict(batch='2',source='DMC_Chapter2_Review_TFIDF_Feature_Ablation_v02',entry='review_feature_ablation_v02.py',
                    args=['--repo-root','{repo}','--output','{out}','--no-baseline-parity-check'],
                    quick_args=['--quick'],description='Critic word-feature ablation (stopword condition caveat)'),
    'chronological_stack':dict(batch='3',source='DMC_Chapter2_Metadata_Review_TFIDF_Stacking_v01',entry='metadata_review_stacking_v01.py',
                    args=['--repo','{repo}','--output','{out}','--jobs','{jobs}'],quick_args=['--quick'],
                    description='Chronological review Ridge + metadata second-stage stacking'),
    'full_data_stack':dict(batch='3',source='DMC_Chapter2_AllData_Nonchronological_Review_Metadata_Fusion_v01',entry='all_data_review_metadata_fusion_v01.py',
                    args=['--repo','{repo}','--output','{out}','--jobs','{jobs}'],quick_args=['--quick'],
                    description='Nested 5x5 full-data review Ridge + metadata stacking'),
}

FILE_REQUIREMENTS={
    'master': 'data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet',
    'split': 'data/processed/phase1c_temporal_split_assignments_v01.parquet',
    'plot': 'data/processed/chapter2_2_plot_corpus_v02.parquet',
    'reviews':'data/raw/rotten_tomatoes_movie_reviews.csv',
}
NEEDS={
    'word_svd':['master','split','plot'],
    'word_selection':['master','split','plot'],
    'matched_plot_review':['master','split','plot','reviews'],
    'review_ridge':['master','split','reviews'],
    'divisive':['master','reviews'],
    'review_ablation':['master','split','plot','reviews'],
    'chronological_stack':['master','split','reviews'],
    'full_data_stack':['master','split','reviews'],
}
STOPWORDS_PATTERN=re.compile(r'\bstop_words\s*=\s*None\b')


def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def utc(): return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(p:Path,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n',encoding='utf-8')


def select_experiments(batch:str, only:str):
    selected=[k for k,v in PACKAGES.items() if batch=='all' or v['batch']==batch]
    if only:
        requested=[x.strip() for x in only.split(',') if x.strip()]
        unknown=[x for x in requested if x not in PACKAGES]
        if unknown:raise ValueError(f'Unknown experiments: {unknown}. Valid: {list(PACKAGES)}')
        selected=[x for x in selected if x in requested]
        if len(selected)!=len(requested):
            raise ValueError(f'--only names {requested} do not all belong to selected batch {batch}')
    return selected


def validate_source_entry(package_root:Path,exp:str):
    info=PACKAGES[exp]
    src=package_root/'sources'/info['source']
    f=src/info['entry']
    if not f.is_file():raise FileNotFoundError(f'Missing bundled original script: {f}')
    n=len(STOPWORDS_PATTERN.findall(f.read_text(encoding='utf-8-sig')))
    if n!=1:raise ValueError(f'{f} should contain exactly one explicit stop_words=None; found {n}. Aborting rather than guessing.')
    return src


def prepare_variant(package_root:Path, source_home:Path, exp:str, arm:str, force=False):
    src=validate_source_entry(package_root,exp)
    dst=source_home/exp/arm
    if force and dst.exists():shutil.rmtree(dst)
    dst.mkdir(parents=True,exist_ok=True)
    # Always restage original source code to prevent silent edits in the isolated copies.
    for file in src.rglob('*'):
        if not file.is_file() or '__pycache__' in file.parts or '.pytest_cache' in file.parts:continue
        relative=file.relative_to(src)
        target=dst/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        data=file.read_bytes()
        if arm=='english' and file.suffix=='.py':
            old=data.decode('utf-8-sig')
            amended,n=STOPWORDS_PATTERN.subn('stop_words="english"',old)
            data=amended.encode('utf-8') if n else data
        target.write_bytes(data)
    main=dst/PACKAGES[exp]['entry']
    control_count=len(STOPWORDS_PATTERN.findall(src.joinpath(PACKAGES[exp]['entry']).read_text('utf-8-sig')))
    treatment_text=main.read_text('utf-8-sig')
    assert control_count==1
    if arm=='english' and 'stop_words="english"' not in treatment_text:
        raise AssertionError('The English variant was not successfully patched')
    source_diff=[]
    for f in sorted(src.rglob('*.py')):
        target=dst/f.relative_to(src)
        if sha(f)!=sha(target):
            old=f.read_text('utf-8-sig');new=target.read_text('utf-8-sig')
            n=len(STOPWORDS_PATTERN.findall(old))
            if n==0 or new!=STOPWORDS_PATTERN.sub('stop_words="english"',old):
                raise AssertionError(f'Unauthorized source change in {target}')
            source_diff.append({'file':str(f.relative_to(src)),'replacements':n,'sha256_before':sha(f),'sha256_after':sha(target)})
    if arm=='none' and source_diff:raise AssertionError('None arm source was modified')
    if arm=='english' and not source_diff:raise AssertionError('English arm did not patch a TF-IDF call')
    write_json(dst/'_STOPWORD_SOURCE_AUDIT.json',{'experiment':exp,'arm':arm,'replacement_files':source_diff,'source_original':str(src),'source_copy':str(dst)})
    return main,source_diff


def preflight(repo:Path, package_root:Path, experiments):
    if not repo.is_dir():raise FileNotFoundError(f'Thesis repository not found: {repo}')
    failures=[]
    for exp in experiments:
        validate_source_entry(package_root,exp)
        missing=[str(repo/FILE_REQUIREMENTS[x]) for x in NEEDS[exp] if not (repo/FILE_REQUIREMENTS[x]).is_file()]
        print(f'{exp:22s} ' + ('READY' if not missing else 'MISSING INPUTS'))
        for path in missing:print('    MISSING:',path)
        failures.extend(missing)
    if failures:raise FileNotFoundError('Required thesis data files are missing. See MISSING paths above. These were never bundled with the program.')


def run_command(cmd, log:Path, env=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print('COMMAND:',subprocess.list2cmdline(cmd),flush=True)
    with log.open('w',encoding='utf-8') as f:
        f.write('COMMAND: '+subprocess.list2cmdline(cmd)+'\n')
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace',bufsize=1,env=env)
        assert proc.stdout
        for line in proc.stdout:
            print(line,end='',flush=True)
            f.write(line)
        code=proc.wait()
        f.write(f'EXIT_CODE: {code}\n')
    return code


def execute(repo:Path, pkgroot:Path, exp:str, arm:str, root:Path, quick:bool, jobs:int,force:bool):
    output=root/'results'/exp/arm
    if force and output.exists():
        if not str(output.resolve()).startswith(str((root/'results').resolve())+os.sep):raise ValueError('Unsafe output path')
        shutil.rmtree(output)
    marker=output/'_PAIR_RUN_COMPLETE.json'
    if marker.is_file() and not force:
        print(f'SKIP existing successful run: {exp}/{arm} ({output})')
        return 'SKIPPED'
    output.mkdir(parents=True,exist_ok=True)
    main,changes=prepare_variant(pkgroot,root/'source_copies',exp,arm)
    info=PACKAGES[exp]
    options=[s.format(repo=str(repo),out=str(output),jobs=str(jobs)) for s in info['args']]
    if quick:options += info['quick_args']
    if quick and exp=='divisive':
        print('NOTE: divisive script has no QUICK mode; it uses the full film sample.')
    # No PYTHONPATH injected: the original script resolves its local helpers from
    # its own copied folder, just as in the original archive.
    env=os.environ.copy()
    env.setdefault('MPLBACKEND','Agg')
    env.setdefault('PYTHONUTF8','1')
    env.setdefault('OPENBLAS_NUM_THREADS',str(max(1,jobs)))
    cmd=[sys.executable,str(main),*options]
    write_json(output/'_PAIR_RUN_START.json',{'experiment':exp,'arm':arm,'started':utc(),'command':cmd,
        'source_patch':changes,'quick_unreportable':bool(quick)})
    rc=run_command(cmd,output/'console.log',env)
    if rc!=0:
        print(f'FAILED {exp}/{arm}, exit={rc}. See: {output/"console.log"}')
        return 'FAILED'
    write_json(marker,{'status':'SUCCESS','experiment':exp,'arm':arm,'finished':utc(),'script_sha256':sha(main),
        'source_patch':changes,'quick_unreportable':bool(quick),'command':cmd})
    print(f'COMPLETED {exp}/{arm}: {output}')
    return 'SUCCESS'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,required=True)
    p.add_argument('--batch',choices=['1','2','3','all'],default='1')
    p.add_argument('--only',default='',help='Optional comma-separated experiment ids within batch')
    p.add_argument('--quick',action='store_true',help='Fast SMALL-SAMPLE smoke test, NOT for thesis results')
    p.add_argument('--force',action='store_true',help='Delete and replace ONLY outputs within this ablation folder')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--compare-only',action='store_true')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--package-root',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args(argv)
    repo=args.repo_root.resolve()
    pkgroot=args.package_root.resolve()
    selected=select_experiments(args.batch,args.only)
    print('=== DMC ENGLISH STOPWORD ABLATION v0.1 ===')
    print('Repo:',repo)
    print('Original sources:',pkgroot/'sources')
    print('Experiments:', ', '.join(selected))
    print('Regime: '+('QUICK — not thesis-reportable' if args.quick else 'FULL'))
    print('Scikit-learn install:',__import__('sklearn').__version__)
    print('Python interpreter:',sys.executable)
    if not args.compare_only:preflight(repo,pkgroot,selected)
    elif not repo.is_dir():raise FileNotFoundError(repo)
    if args.preflight:
        print('PREFLIGHT PASS; no data analysis performed.')
        return 0
    root=repo/'reports'/'chapter2'/'english_stopword_ablation_v01'/('QUICK' if args.quick else 'FULL')
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/'experiment_registry.json',{'selected':selected,'quick':args.quick,'jobs':args.jobs,'repo':str(repo),'timestamp':utc(),'experiments':{x:PACKAGES[x] for x in selected}})
    failed=[]
    if not args.compare_only:
        for exp in selected:
            print('\n'+'='*72+'\nEXPERIMENT '+exp+'\n'+'='*72,flush=True)
            for arm in ['none','english']:
                status=execute(repo,pkgroot,exp,arm,root,args.quick,args.jobs,args.force)
                if status=='FAILED':failed.append(exp+'/'+arm);break
            if failed:break
    from compare_results import compare_experiments
    # Aggregate EVERY experiment already completed in this regime. Otherwise
    # Batch 2/3 would overwrite Batch 1 comparisons in the shared summary.
    compare_experiments(root,list(PACKAGES))
    if failed:
        print('FAILED experiments:',', '.join(failed))
        print('Fix the cause, then rerun the SAME command. Completed paired runs will be skipped.')
        return 1
    print('\nSUCCESS. Open this file:',root/'COMPARE_ALL_EXPERIMENTS.html')
    print('And this CSV:',root/'ALL_METRIC_COMPARISONS.csv')
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        import traceback;traceback.print_exc();sys.exit(1)
