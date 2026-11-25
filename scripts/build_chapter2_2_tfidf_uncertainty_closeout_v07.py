#!/usr/bin/env python3
"""DMC Ch2.2 v0.7: descriptive paired TRAIN-OOF uncertainty and model closeout.

Does not fit, transform, predict, or score validation/final-test films.
No model change, no new candidate selection. Existing v0.6 decision is immutable.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SPEC = 'config/chapter2_2_tfidf_uncertainty_closeout_v07.json'
OUTPUTS = ('paired_bootstrap.csv', 'fold_consistency.csv', 'closeout_decisions.json', 'report.json', 'summary.txt')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1<<20), b''):
            h.update(b)
    return h.hexdigest()


def groups_for(frame):
    result=[]
    for fid, value in zip(frame.film_id, frame.description_text):
        text = '' if pd.isna(value) else str(value)
        normalized=' '.join(text.casefold().split())
        identifier=('text:'+hashlib.sha256(normalized.encode('utf-8')).hexdigest()
                    if normalized else 'missing:'+str(fid))
        result.append(identifier)
    return np.array(result,dtype=object)


def aligned_training(root,cfg):
    paths=cfg['inputs']
    for key,entry in paths.items():
        p=root/entry['path']
        require(p.is_file(),f'Absent prerequisite: {p}')
        require(sha(p)==entry['sha256'],f'Frozen prerequisite mismatch: {key} ({p})')
    v06=json.loads((root/paths['v06_report']['path']).read_text('utf8'))
    require(v06['status']=='PASS_V06_TRAIN_ONLY_ALTERNATIVE_MODELS','v0.6 status failed')
    require(v06['validation_films_not_transformed_or_scored']==2297 and v06['test_films_not_transformed_or_scored']==1881, 'v0.6 partition policy failed')
    for name,key in [('train_oof_predictions.csv','v06_oof'),('cv_results.csv','v06_cv'),('selected_train_only.csv','v06_selected')]:
        require(v06['output_sha256'][name]==paths[key]['sha256'],f'v0.6 SHA mismatch: {name}')
    # Strict row pushdown: read only training rows from the two Parquets.
    corpus=pd.read_parquet(root/paths['corpus']['path'],columns=['film_id','split','description_text'], filters=[('split','==','train')])
    targets=pd.read_parquet(root/paths['targets']['path'],columns=['film_id','split']+cfg['targets'],filters=[('split','==','train')])
    require(len(corpus)==len(targets)==9002, 'Training subset size mismatch')
    require(not corpus.film_id.duplicated().any() and not targets.film_id.duplicated().any(),'Duplicate film ID')
    require(corpus.split.eq('train').all() and targets.split.eq('train').all(),'Nontraining row in input')
    train=corpus.merge(targets.drop(columns='split'),on='film_id',validate='one_to_one').sort_values('film_id').reset_index(drop=True)
    require(len(train)==9002 and train.film_id.is_unique,'Training ID match failure')
    for t in cfg['targets']:
        require(np.isfinite(train[t].to_numpy(float)).all(), 'Invalid target value: '+t)
    ridge=pd.read_csv(root/paths['v04_oof']['path']).sort_values('film_id').reset_index(drop=True)
    svr=pd.read_csv(root/paths['v06_oof']['path']).sort_values('film_id').reset_index(drop=True)
    require(len(ridge)==len(svr)==len(train),'OOF row count mismatch')
    ids=train.film_id.astype(str).tolist()
    require(ids==ridge.film_id.astype(str).tolist()==svr.film_id.astype(str).tolist(),'OOF ID alignment failure')
    scores=pd.read_csv(root/paths['v06_cv']['path'])
    selected=pd.read_csv(root/paths['v06_selected']['path'])
    require(set(selected.target)==set(cfg['targets']) and len(selected)==4,'Selected target count incorrect')
    require(not selected.model_change_warranted.astype(str).str.lower().isin(['true','1']).any(),'v0.6 change gate was not rejected; review manually')
    require(selected.recommended_reference.eq('ridge_v04_frozen').all(),'Frozen Ridge not retained on all four targets')
    require(set(scores.target)==set(cfg['targets']),'Wrong CV targets')
    for t in cfg['targets']:
        y=train[t].to_numpy(float)
        pr=ridge[f'pred_{t}'].to_numpy(float)
        ps=svr[f'pred__linear_svr_c0p1__{t}'].to_numpy(float)
        require(np.isfinite(pr).all() and np.isfinite(ps).all(),'Invalid stored predictions')
        for name,p in [('ridge_v04_frozen',pr),('linear_svr_c0p1',ps)]:
            row=scores.loc[scores.target.eq(t)&scores.candidate.eq(name)]
            require(len(row)==1,'Missing CV comparison row')
            mae=float(np.abs(y-p).mean())
            require(abs(mae-float(row.iloc[0].mae))<=1e-6,'OOF versus v0.6 MAE mismatch: '+t+name)
    return train,ridge,svr,v06


def paired_bootstrap(train,ridge,svr,cfg):
    """Cluster bootstrap film-level losses by identical description group.

    Resamples groups, retaining films in duplicated-description groups together.
    Positive percent improvement = smaller MAE for SVR than Ridge.
    """
    group_ids=pd.factorize(groups_for(train),sort=False)[0]
    n_groups=int(group_ids.max()+1)
    counts=np.bincount(group_ids,minlength=n_groups).astype(float)
    targets=cfg['targets']
    losses=np.zeros((n_groups,8),dtype=float)
    for j,t in enumerate(targets):
        yy=train[t].to_numpy(float)
        er=np.abs(yy-ridge[f'pred_{t}'].to_numpy(float))
        es=np.abs(yy-svr[f'pred__linear_svr_c0p1__{t}'].to_numpy(float))
        np.add.at(losses[:,2*j],group_ids,er)
        np.add.at(losses[:,2*j+1],group_ids,es)
    nboot=int(cfg['bootstrap']['replicates'])
    seed=int(cfg['bootstrap']['seed'])
    rng=np.random.default_rng(seed)
    draws=np.empty((nboot,len(targets)),dtype=float)
    # Chunk indexing prevents a huge (replicates x groups) array allocation.
    batch=int(cfg['bootstrap']['batch_size'])
    for start in range(0,nboot,batch):
        stop=min(start+batch,nboot)
        ix=rng.integers(0,n_groups,size=(stop-start,n_groups),dtype=np.int32)
        group_losses=losses[ix].sum(axis=1)
        den=counts[ix].sum(axis=1)
        require(bool((den>0).all()),'Bootstrap zero film count')
        for j in range(len(targets)):
            mr=group_losses[:,2*j]/den
            ms=group_losses[:,2*j+1]/den
            draws[start:stop,j]=(mr-ms)/mr *100
    rows=[]
    ci=cfg['bootstrap']['ci_quantiles']
    for j,t in enumerate(targets):
        y=train[t].to_numpy(float)
        mr=np.abs(y-ridge[f'pred_{t}'].to_numpy(float)).mean()
        ms=np.abs(y-svr[f'pred__linear_svr_c0p1__{t}'].to_numpy(float)).mean()
        point=100*(mr-ms)/mr
        samples=draws[:,j]
        low,high=np.quantile(samples,ci)
        rows.append({'target':t,'ridge_oof_mae':mr,'svr_c0p1_oof_mae':ms,
                     'point_improvement_pct':point,'bootstrap_ci_low_pct':float(low),
                     'bootstrap_ci_high_pct':float(high),
                     'bootstrap_pr_improvement_gt_zero_descriptive':float((samples>0).mean()),
                     'bootstrap_pr_gain_ge_1pct_descriptive':float((samples>=100*cfg['decision']['model_change_threshold_fraction']).mean()),
                     'bootstrap_replicates':nboot,'plot_groups':n_groups,'train_films':len(train)})
    return pd.DataFrame(rows).sort_values('target').reset_index(drop=True)


def fold_comparisons(train,ridge,svr,cfg):
    group_labels=groups_for(train)
    cv=GroupKFold(n_splits=3)
    rows=[]
    for fold,(_,hold) in enumerate(cv.split(np.arange(len(train)),groups=group_labels)):
        for target in cfg['targets']:
            y=train[target].to_numpy(float)[hold]
            pr=ridge[f'pred_{target}'].to_numpy(float)[hold]
            ps=svr[f'pred__linear_svr_c0p1__{target}'].to_numpy(float)[hold]
            mr=float(np.abs(y-pr).mean()); ms=float(np.abs(y-ps).mean())
            rows.append({'target':target,'fold':fold,'holdout_films':len(hold),
                         'ridge_oof_mae':mr,'svr_c0p1_oof_mae':ms,
                         'svr_improvement_pct':100*(mr-ms)/mr})
    return pd.DataFrame(rows).sort_values(['target','fold']).reset_index(drop=True)


def build_closeout(bootstrap,folds,cfg):
    recs=[]
    for row in bootstrap.itertuples(index=False):
        f=folds.loc[folds.target.eq(row.target)]
        recs.append({'target':row.target,'reference':'ridge_v04_frozen',
                     'exploratory_svr_gain_pct':float(row.point_improvement_pct),
                     'exploratory_gain_ci_pct':[float(row.bootstrap_ci_low_pct),float(row.bootstrap_ci_high_pct)],
                     'svr_positive_fold_count':int((f.svr_improvement_pct>0).sum()),
                     'model_promotion':False,
                     'reason':'v0.6 prespecified >=1% pooled training OOF MAE change gate was not met'})
    return {'status':'TRAIN_ONLY_REFERENCE_FREEZE_NO_NEW_MODEL',
            'reference':'char_wb_3to5_Ridge_alpha10_v04',
            'baseline_v04_validation_already_inspected':True,
            'retrospective_no_historical_prerelease_provenance':True,
            'note':'Bootstrap is descriptive and post-selection; no confirmatory inference or model change.',
            'recommendations':recs,
            'next':'Close out plot-only model search; prepare a thesis-ready consolidated methods/limitations registry. Any future external test requires a separate governance decision.'}


def run(root):
    cfg=json.loads((root/SPEC).read_text('utf8'))
    require(cfg['no_validation_or_test_access'], 'No-validation/test policy disabled')
    require(int(cfg['bootstrap']['replicates'])>=100,'Bootstrap count insufficient')
    train,ridge,svr,v06=aligned_training(root,cfg)
    out=root/cfg['output_dir']
    require(not any((out/n).exists() for n in OUTPUTS),'Existing v0.7 files found; refusing overwrite')
    boot=paired_bootstrap(train,ridge,svr,cfg)
    folds=fold_comparisons(train,ridge,svr,cfg)
    decision=build_closeout(boot,folds,cfg)
    out.mkdir(parents=True,exist_ok=True)
    boot.to_csv(out/'paired_bootstrap.csv',index=False,float_format='%.12g')
    folds.to_csv(out/'fold_consistency.csv',index=False,float_format='%.12g')
    (out/'closeout_decisions.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n',encoding='utf8')
    results={'phase':'chapter2_2_retrospective_tfidf_uncertainty_closeout','version':'v0.7',
             'status':'PASS_V07_TRAIN_OOF_UNCERTAINTY_CLOSEOUT',
             'design':'descriptive paired group-cluster bootstrap of stored train OOF losses',
             'target_count':4,'train_films':len(train),'validation_films_not_accessed':2297,
             'test_films_not_accessed':1881,'no_models_fit_or_selected':True,
             'reference_retained_all_targets':True,'historically_prerelease_certified':False,
             'bootstrap':cfg['bootstrap'],'config_sha256':sha(root/SPEC),
             'input_sha256':{k:sha(root/v['path']) for k,v in cfg['inputs'].items()},
             'output_sha256':{n:sha(out/n) for n in ('paired_bootstrap.csv','fold_consistency.csv','closeout_decisions.json')},
             'limitations':['Bootstrap is conditional on existing grouped cross-validation OOF predictions and on post-hoc choice of C=0.1; it is descriptive, not a formal prospective confidence interval.',
                            'CV folds are not time-forward; training-to-validation temporal shift remains a concern.',
                            'No validation or test observations were examined in v0.7.',
                            'Unstable SGD configurations are not proof that all Elastic Net variants fail.',
                            'Only retrospective cached plot descriptions are available.']}
    (out/'report.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')
    lines=['DMC CHAPTER 2.2 v0.7 — TRAIN OOF PAIRED UNCERTAINTY CLOSEOUT',
           'STATUS: '+results['status'],
           'Train 9,002; validation 2,297 and final test 1,881 NOT ACCESSED',
           'Frozen model reference: TF-IDF char_wb 3-5 + Ridge alpha=10 for all four targets',
           'Paired post-selection descriptive cluster bootstrap: '+str(cfg['bootstrap']['replicates'])+' resamples',
           'Positive improvement % favors LinearSVR C=0.1:']
    for row in boot.itertuples(index=False):
        f=folds.loc[folds.target.eq(row.target)]
        lines.append(f'  {row.target}: {row.point_improvement_pct:+.3f}% CI [{row.bootstrap_ci_low_pct:+.3f}, {row.bootstrap_ci_high_pct:+.3f}]; positive folds {int((f.svr_improvement_pct>0).sum())}/3')
    lines+=['DECISION: No model promoted; prior >=1% train CV gate retained.',
            'Bootstrap intervals are exploratory, not confirmatory and not test-set performance estimates.',
            'No historical pre-release provenance; no validation/test reinspection.']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    args=parser.parse_args()
    try:run(args.root.resolve())
    except (ValueError,FileNotFoundError,KeyError) as err:
        print('FAIL_V07:',err,file=sys.stderr);raise SystemExit(2)

if __name__=='__main__':main()
