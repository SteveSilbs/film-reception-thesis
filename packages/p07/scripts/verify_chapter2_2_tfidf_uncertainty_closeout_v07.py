#!/usr/bin/env python3
"""Independent v0.7 verifier. Recomputes TRAIN OOF paired bootstrap and folds;
never vectorizes text, fits models, or loads validation/test rows.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SPEC='config/chapter2_2_tfidf_uncertainty_closeout_v07.json'
FILES=('paired_bootstrap.csv','fold_consistency.csv','closeout_decisions.json')

def check(ok,msg):
    if not bool(ok):raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as fh:
        for b in iter(lambda:fh.read(1048576),b''):h.update(b)
    return h.hexdigest()

def independent_verify(root):
    config=json.loads((root/SPEC).read_text('utf8'))
    out=root/config['output_dir']
    rep=json.loads((out/'report.json').read_text('utf8'))
    check(rep['status']=='PASS_V07_TRAIN_OOF_UNCERTAINTY_CLOSEOUT','Build not passed')
    check(rep['config_sha256']==sha(root/SPEC),'Config changed')
    check(rep['train_films']==9002 and rep['validation_films_not_accessed']==2297 and rep['test_films_not_accessed']==1881,'Split counts changed')
    check(rep['no_models_fit_or_selected'] is True and rep['reference_retained_all_targets'] is True,'Model policy changed')
    for key,item in config['inputs'].items():
        check(sha(root/item['path'])==item['sha256']==rep['input_sha256'][key],'Input hash mismatch '+key)
    for name in FILES:
        check(sha(out/name)==rep['output_sha256'][name],'Output hash mismatch '+name)
    inputs=config['inputs']
    # Parquet row-group pushdown: strictly training rows, no validation/test reads.
    a=pd.read_parquet(root/inputs['corpus']['path'],columns=['film_id','split','description_text'],filters=[('split','==','train')])
    b=pd.read_parquet(root/inputs['targets']['path'],columns=['film_id','split']+config['targets'],filters=[('split','==','train')])
    check(len(a)==len(b)==9002,'Bad filtered sizes')
    check(a.film_id.is_unique and b.film_id.is_unique,'Duplicate film')
    check(a.split.eq('train').all() and b.split.eq('train').all(),'Nontrain rows filtered')
    tr=a.merge(b.drop(columns='split'),on='film_id',validate='one_to_one').sort_values('film_id').reset_index(drop=True)
    r=pd.read_csv(root/inputs['v04_oof']['path']).sort_values('film_id').reset_index(drop=True)
    s=pd.read_csv(root/inputs['v06_oof']['path']).sort_values('film_id').reset_index(drop=True)
    ids=tr.film_id.astype(str).tolist()
    check(ids==r.film_id.astype(str).tolist()==s.film_id.astype(str).tolist(),'OOF film alignment mismatch')
    stored=pd.read_csv(out/'paired_bootstrap.csv')
    folds=pd.read_csv(out/'fold_consistency.csv')
    check(len(stored)==4 and set(stored.target)==set(config['targets']),'Bootstrap rows mismatch')
    check(len(folds)==12 and set(folds.target)==set(config['targets']),'Fold rows mismatch')
    group_keys=[]
    for fid,x in zip(tr.film_id,tr.description_text):
        t='' if pd.isna(x) else ' '.join(str(x).casefold().split())
        group_keys.append('text:'+hashlib.sha256(t.encode()).hexdigest() if t else 'missing:'+str(fid))
    gids=pd.factorize(np.asarray(group_keys,dtype=object),sort=False)[0]
    ngrp=int(gids.max()+1)
    sizes=np.bincount(gids,minlength=ngrp).astype(float)
    losses=np.zeros((ngrp,8))
    for j,target in enumerate(config['targets']):
        y=tr[target].to_numpy(float)
        er=np.abs(y-r[f'pred_{target}'].to_numpy(float))
        es=np.abs(y-s[f'pred__linear_svr_c0p1__{target}'].to_numpy(float))
        np.add.at(losses[:,2*j],gids,er)
        np.add.at(losses[:,2*j+1],gids,es)
        z=stored.loc[stored.target.eq(target)].iloc[0]
        check(abs(float(z.ridge_oof_mae)-er.mean())<1e-8 and abs(float(z.svr_c0p1_oof_mae)-es.mean())<1e-8,'MAE mismatch '+target)
        check(abs(float(z.point_improvement_pct)-100*(er.mean()-es.mean())/er.mean())<1e-7,'Point gain mismatch')
        check(int(z.plot_groups)==ngrp,'Group count mismatch')
    # Independently reconstruct paired bootstrap using same frozen seed and draw order.
    boot=config['bootstrap']
    rng=np.random.default_rng(int(boot['seed']))
    sims=np.zeros((int(boot['replicates']),4))
    batch=int(boot['batch_size'])
    for start in range(0,len(sims),batch):
        stop=min(start+batch,len(sims))
        indices=rng.integers(0,ngrp,size=(stop-start,ngrp),dtype=np.int32)
        total=losses[indices].sum(axis=1)
        denom=sizes[indices].sum(axis=1)
        check(bool((denom>0).all()),'Zero denominator')
        for j in range(4):
            rmae=total[:,2*j]/denom
            smae=total[:,2*j+1]/denom
            sims[start:stop,j]=100*(rmae-smae)/rmae
    for j,target in enumerate(config['targets']):
        z=stored.loc[stored.target.eq(target)].iloc[0]
        low,high=np.quantile(sims[:,j],boot['ci_quantiles'])
        check(abs(float(z.bootstrap_ci_low_pct)-low)<1e-7 and abs(float(z.bootstrap_ci_high_pct)-high)<1e-7,'Bootstrap interval mismatch '+target)
        check(abs(float(z.bootstrap_pr_improvement_gt_zero_descriptive)-float((sims[:,j]>0).mean()))<1e-8,'Bootstrap probability mismatch')
        check(abs(float(z.bootstrap_pr_gain_ge_1pct_descriptive)-float((sims[:,j]>=100*config['decision']['model_change_threshold_fraction']).mean()))<1e-8,'Change-gate probability mismatch')
    # Reconcile exact fold MAE without using any fitted models.
    for fold,(_,held) in enumerate(GroupKFold(n_splits=3).split(np.arange(len(tr)),groups=np.asarray(group_keys,dtype=object))):
        for target in config['targets']:
            z=folds.loc[folds.target.eq(target)&folds.fold.eq(fold)]
            check(len(z)==1,'Fold row missing')
            q=z.iloc[0]
            y=tr[target].to_numpy(float)[held]
            rr=r[f'pred_{target}'].to_numpy(float)[held]
            ss=s[f'pred__linear_svr_c0p1__{target}'].to_numpy(float)[held]
            mr=np.abs(y-rr).mean(); ms=np.abs(y-ss).mean()
            check(int(q.holdout_films)==len(held),'Fold size mismatch')
            check(abs(float(q.ridge_oof_mae)-mr)<1e-8 and abs(float(q.svr_c0p1_oof_mae)-ms)<1e-8,'Fold MAE mismatch')
            check(abs(float(q.svr_improvement_pct)-100*(mr-ms)/mr)<1e-7,'Fold gain mismatch')
    decisions=json.loads((out/'closeout_decisions.json').read_text('utf8'))
    check(decisions['status']=='TRAIN_ONLY_REFERENCE_FREEZE_NO_NEW_MODEL','Decision status mismatch')
    check(len(decisions['recommendations'])==4 and all(x['model_promotion'] is False and x['reference']=='ridge_v04_frozen' for x in decisions['recommendations']),'Unexpected promotion')
    return {'status':'PASS_V07_TRAIN_OOF_CLOSEOUT_VERIFY','training_oof_films':len(tr),
            'paired_target_comparisons':4,'bootstrap_replicates':len(sims),
            'fold_comparison_rows':len(folds),'output_hashes_verified':len(FILES),
            'validation_and_test_not_accessed':True,'ridge_reference_frozen':True,
            'historically_prerelease_certified':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'))
    args=p.parse_args()
    try:print(json.dumps(independent_verify(args.root.resolve()),indent=2))
    except (ValueError,FileNotFoundError,KeyError) as ex:
        print('FAIL_V07_VERIFY:',ex,file=sys.stderr);raise SystemExit(2)

if __name__=='__main__':main()
