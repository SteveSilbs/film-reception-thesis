#!/usr/bin/env python3
"""Train-only GroupKFold TF-IDF feature/Ridge selection for 4 retrospective targets.

The 1,881 final-test films are never vectorized, fitted, or predicted.
No model selection uses validation outcomes. v0.3 results are preserved untouched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SPEC = 'config/chapter2_2_tfidf_feature_selection_v04.json'
OUTPUTS = ('cv_results.csv','selected_configs.csv','validation_metrics.csv',
           'validation_predictions.csv','selected_train_oof_predictions.csv',
           'duplicate_text_audit.json','report.json','summary.txt')


def digest(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda:fh.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def require(test, message):
    if not bool(test):
        raise ValueError(message)


def scores(y, p):
    y=np.asarray(y,float)
    p=np.asarray(p,float)
    require(y.ndim==1 and p.shape==y.shape and np.isfinite(y).all() and np.isfinite(p).all(), 'Invalid prediction/target shape or values')
    return {'mae':float(mean_absolute_error(y,p)),
            'rmse':float(np.sqrt(mean_squared_error(y,p))),
            'r2':float(r2_score(y,p))}


def text_hash(text: str) -> str:
    normalized=' '.join(str(text).casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def cv_groups(frame:pd.DataFrame):
    """Group identical nonempty plots; missing plots stay unique film groups."""
    groups=[]
    for film_id, text in zip(frame.film_id, frame.description_text):
        t='' if pd.isna(text) else str(text)
        groups.append('text:'+text_hash(t) if t.strip() else 'missing:'+str(film_id))
    return np.array(groups,dtype=object)


def duplicate_audit(train:pd.DataFrame, val:pd.DataFrame):
    def hashed(f):
        return [text_hash(t) for t in f.description_text.fillna('').astype(str) if t.strip()]
    tr=hashed(train); va=hashed(val)
    tr_set=set(tr); va_set=set(va)
    return {
        'training_nonempty_plot_rows':len(tr),
        'training_unique_normalized_plot_hashes':len(tr_set),
        'validation_nonempty_plot_rows':len(va),
        'validation_unique_normalized_plot_hashes':len(va_set),
        'train_validation_shared_plot_hash_count':len(tr_set&va_set),
        'validation_rows_with_text_identical_to_any_training_plot':sum(h in tr_set for h in va),
        'note':'Hashed duplicate counts only; text and hashed per-film records are not exported.'
    }


def vectorizer(spec):
    p=dict(spec['params']); p['ngram_range']=tuple(p['ngram_range'])
    return TfidfVectorizer(**p)


def load_verified_inputs(root:Path,cfg:dict):
    inputs=cfg['inputs']
    for key,hash_key in [('corpus','corpus_sha256'),('targets','targets_sha256'),('v03_spec','v03_spec_sha256'),('v03_validation_metrics','v03_validation_metrics_sha256')]:
        path=root/inputs[key]
        require(path.is_file(), f'Missing input: {path}')
        require(digest(path)==inputs[hash_key],f'Frozen input changed: {path}')
    v03=json.loads((root/inputs['v03_report']).read_text('utf-8'))
    require(v03['status']=='PASS_V03_RETROSPECTIVE_TFIDF_TRAIN_VALIDATION_ONLY', 'v0.3 baseline build not passed')
    require(v03['input_shas']['v03_spec']==inputs['v03_spec_sha256'], 'v0.3 config hash mismatch')
    require(v03['output_sha256']['validation_metrics.csv']==inputs['v03_validation_metrics_sha256'], 'v0.3 report metrics hash mismatch')
    require(v03['diagnostics']['test_transform_or_prediction_performed'] is False, 'v0.3 test policy violated')
    corpus=pd.read_parquet(root/inputs['corpus'])
    targets=pd.read_parquet(root/inputs['targets'])
    from build_chapter2_2_tfidf_baseline_v03 import validate_input_frames
    v03cfg=json.loads((root/inputs['v03_spec']).read_text('utf-8'))
    frame=validate_input_frames(corpus,targets,v03cfg)
    require(len(frame)==cfg['master_n'], 'Canonical population mismatch')
    require(frame.split.value_counts().to_dict()==cfg['split_n'], 'Frozen split membership changed')
    return frame,v03


def select_rows(results:pd.DataFrame,targets:list):
    rows=[]
    for t in targets:
        rr=results.loc[results.target.eq(t)].sort_values(['cv_mae','cv_rmse','representation','alpha'],kind='mergesort')
        require(len(rr)>0, f'No candidates for {t}')
        rows.append(rr.iloc[0].to_dict())
    return pd.DataFrame(rows).sort_values('target').reset_index(drop=True)


def train_cv(train:pd.DataFrame,cfg:dict):
    names=cfg['target_names']
    y=train[names].to_numpy(dtype=float)
    texts=train.description_text.fillna('').astype(str).tolist()
    grouping=cv_groups(train)
    cv=GroupKFold(n_splits=int(cfg['selection']['folds']))
    splits=list(cv.split(np.arange(len(train)),groups=grouping))
    require(all(set(grouping[a]).isdisjoint(set(grouping[b])) for a,b in splits),'Duplicate text crossed CV folds')
    alphas=cfg['selection']['alphas']
    oof={}
    nfeatures={}
    fold_sizes=[]
    for representation in cfg['selection']['representations']:
        name=representation['name']
        for alpha in alphas:
            oof[(name,float(alpha))]=np.full_like(y,np.nan,dtype=float)
        for fold,(fit_idx,hold_idx) in enumerate(splits):
            vec=vectorizer(representation)
            fit_text=[texts[i] for i in fit_idx]
            hold_text=[texts[i] for i in hold_idx]
            xfit=vec.fit_transform(fit_text)
            xhold=vec.transform(hold_text)
            require(xfit.shape[1]>0, f'Empty vocabulary in {name} CV fold {fold}')
            nfeatures[(name,fold)]=xfit.shape[1]
            fold_sizes.append({'representation':name,'fold':fold,'fit_films':len(fit_idx),
                               'holdout_films':len(hold_idx),'vocab_size':xfit.shape[1]})
            for alpha in alphas:
                reg=Ridge(alpha=float(alpha),**cfg['selection']['ridge'])
                reg.fit(xfit,y[fit_idx])
                pred=np.asarray(reg.predict(xhold),float)
                require(pred.shape==(len(hold_idx),len(names)), 'Multioutput shape mismatch')
                oof[(name,float(alpha))][hold_idx,:]=pred
    rows=[]
    for (rep,alpha),pred in sorted(oof.items()):
        require(np.isfinite(pred).all(),'Non-finite or missing OOF prediction')
        for k,target in enumerate(names):
            met=scores(y[:,k],pred[:,k])
            rows.append({'representation':rep,'alpha':alpha,'target':target,'cv_n':len(train),
                         'cv_folds':len(splits),'cv_mae':met['mae'],'cv_rmse':met['rmse'],'cv_r2':met['r2']})
    leaderboard=pd.DataFrame(rows).sort_values(['target','cv_mae','representation','alpha']).reset_index(drop=True)
    selected=select_rows(leaderboard,names)
    selected_oof={'film_id':train.film_id.to_numpy()}
    for k,target in enumerate(names):
        chosen=selected.loc[selected.target.eq(target)].iloc[0]
        selected_oof[f'pred_{target}']=oof[(chosen.representation,float(chosen.alpha))][:,k]
    return leaderboard,selected,pd.DataFrame(selected_oof),fold_sizes


def validation_evaluation(train:pd.DataFrame,val:pd.DataFrame,selected:pd.DataFrame,cfg:dict,v03metrics:pd.DataFrame):
    names=cfg['target_names']
    tr_text=train.description_text.fillna('').astype(str).tolist()
    va_text=val.description_text.fillna('').astype(str).tolist()
    pred_record={'film_id':val.film_id.to_numpy()}
    rows=[]
    for representation in cfg['selection']['representations']:
        rep=representation['name']
        choices=selected.loc[selected.representation.eq(rep)]
        if choices.empty:continue
        vec=vectorizer(representation)
        xfit=vec.fit_transform(tr_text)
        xval=vec.transform(va_text)
        require(xfit.shape[1]>0,'Empty vocabulary in complete train')
        for alpha in sorted(choices.alpha.unique()):
            group=choices.loc[choices.alpha.eq(alpha)]
            tids=[names.index(t) for t in group.target]
            reg=Ridge(alpha=float(alpha),**cfg['selection']['ridge'])
            reg.fit(xfit,train[[names[i] for i in tids]].to_numpy(float))
            pp=np.asarray(reg.predict(xval),float)
            if pp.ndim==1:pp=pp[:,None]
            for j,tidx in enumerate(tids):
                target=names[tidx]
                value=pp[:,j]
                pred_record[f'pred_selected_{target}']=value
                rows.append({'model':'selected_ridge','target':target,'representation':rep,'alpha':float(alpha),
                             'n_train':len(train),'n_validation':len(val),**scores(val[target].to_numpy(float),value)})
    require(len(rows)==len(names),'Wrong number of selected targets')
    signed=pred_record['pred_selected_audience_score']-pred_record['pred_selected_critic_score']
    for target,values in [('signed_gap_audience_minus_critic',signed),('absolute_gap',np.abs(signed))]:
        pred_record[f'pred_derived_selected_{target}']=values
        rows.append({'model':'derived_selected_scores','target':target,'representation':'derived_from_separately_selected_scores','alpha':np.nan,
                     'n_train':len(train),'n_validation':len(val),**scores(val[target].to_numpy(float),values)})
    baseline=v03metrics.loc[v03metrics.model.isin(['dummy','ridge'])].copy()
    require(len(baseline)==8, 'v0.3 frozen validation rows incomplete')
    refs={(str(r.model),str(r.target)):(float(r.mae),float(r.rmse),float(r.r2)) for r in baseline.itertuples(index=False)}
    for row in rows:
        t=row['target'];ref=refs[('ridge',t)]
        row['v03_ridge_mae']=ref[0]
        row['delta_mae_vs_v03_ridge']=row['mae']-ref[0]
        row['delta_rmse_vs_v03_ridge']=row['rmse']-ref[1]
        row['delta_r2_vs_v03_ridge']=row['r2']-ref[2]
        row['v03_dummy_mae']=refs[('dummy',t)][0]
    result=pd.DataFrame(rows).sort_values(['target','model']).reset_index(drop=True)
    pred=pd.DataFrame(pred_record).sort_values('film_id').reset_index(drop=True)
    return result,pred


def run(root:Path):
    cfg=json.loads((root/SPEC).read_text('utf-8'))
    require(cfg['evaluation']['test_policy']=='NO_TRANSFORM_NO_PREDICT_NO_METRIC', 'Test-set policy changed')
    frame,v03report=load_verified_inputs(root,cfg)
    out=root/cfg['output_dir']
    require(not any((out/name).exists() for name in OUTPUTS), 'v0.4 output already exists; refusing overwrite')
    train=frame.loc[frame.split.eq('train')].sort_values('film_id').reset_index(drop=True)
    val=frame.loc[frame.split.eq('validation')].sort_values('film_id').reset_index(drop=True)
    require(len(train)==cfg['split_n']['train'] and len(val)==cfg['split_n']['validation'],'Split count mismatch')
    require(set(train.film_id).isdisjoint(set(val.film_id)), 'Train and validation overlap')
    duplicate=duplicate_audit(train,val)
    cv,selected,oof,foldsizes=train_cv(train,cfg)
    v03metrics=pd.read_csv(root/cfg['inputs']['v03_validation_metrics'])
    metrics,preds=validation_evaluation(train,val,selected,cfg,v03metrics)
    require(len(preds)==len(val) and len(oof)==len(train),'Prediction row mismatch')
    require(set(preds.film_id).isdisjoint(set(frame.loc[frame.split.eq('test'),'film_id'])), 'Test IDs in predictions')
    out.mkdir(parents=True,exist_ok=True)
    exports={'cv_results.csv':cv,'selected_configs.csv':selected,
             'validation_metrics.csv':metrics,'validation_predictions.csv':preds,
             'selected_train_oof_predictions.csv':oof}
    for name,table in exports.items():
        table.to_csv(out/name,index=False,float_format='%.12g')
    (out/'duplicate_text_audit.json').write_text(json.dumps(duplicate,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    result={
        'phase':cfg['phase'],'version':'v0.4',
        'status':'PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY',
        'study_type':cfg['study_type'],'population':cfg['master_n'],'n_train':len(train),'n_validation':len(val),
        'n_final_test_not_touched':cfg['split_n']['test'],
        'test_transform_or_prediction_performed':False,
        'human_prerelease_provenance_verified':False,
        'config_sha256':digest(root/SPEC),
        'input_hashes':{x:digest(root/cfg['inputs'][x]) for x in ('corpus','targets','v03_spec','v03_report','v03_validation_metrics')},
        'cv':{'folds':cfg['selection']['folds'],'grouping':cfg['selection']['grouping'],
              'candidates_per_target':len(cfg['selection']['alphas'])*len(cfg['selection']['representations']),
              'selection_rule':cfg['selection']['selection_metric'],
              'fold_shapes':foldsizes},
        'duplicate_text_audit':duplicate,
        'selected_models':selected.to_dict(orient='records'),
        'validation_results':metrics.astype(object).where(pd.notna(metrics),None).to_dict(orient='records'),
        'output_sha256':{k:digest(out/k) for k in (*exports,'duplicate_text_audit.json')},
        'versions':{'python':sys.version.split()[0],'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},
        'limitations':[
          'Plot descriptions are retrospectively cached, not certified pre-release.',
          'Validation partition was already examined in v0.3, and should not be described as pristine.',
          'The 1,881 final-test films are unvectorized, unpredicted, and unscored by this analysis.',
          'Selection uses train-only 3-fold grouped CV; validation metrics cannot certify future performance.',
          'The parent thesis final-test cohort has been evaluated in earlier branches and is not globally pristine.',
          'Missing plot text is retained as an empty string and maps to a zero sparse vector.',
          'Potential exact train/validation duplicate plots are documented in duplicate_text_audit.json.',
          'All existing v0.2 and v0.3 artifacts remain unmodified.'
        ]
    }
    (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    summary=[
      'DMC CHAPTER 2.2 v0.4 — RETROSPECTIVE TF-IDF FEATURE SELECTION',
      'STATUS: '+result['status'],
      f'Train: {len(train):,}; validation: {len(val):,}; final test: {cfg["split_n"]["test"]:,} NOT SCORED',
      f'GroupKFold: {cfg["selection"]["folds"]} folds; {result["cv"]["candidates_per_target"]} candidates per target',
      'Selections (TRAIN CV MAE only):',
      selected[['target','representation','alpha','cv_mae','cv_rmse','cv_r2']].to_string(index=False,float_format=lambda x:f'{x:.5f}'),
      'Validation comparisons (not selection):',
      metrics[['model','target','mae','rmse','r2','delta_mae_vs_v03_ridge']].to_string(index=False,float_format=lambda x:f'{x:.5f}'),
      'Train-validation identical nonempty text rows: '+str(duplicate['validation_rows_with_text_identical_to_any_training_plot']),
      'Not a pre-release forecast. Earlier results unchanged.'
    ]
    (out/'summary.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    print('\n'.join(summary))
    print('Report:',out/'report.json')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    a=p.parse_args()
    try:run(Path(a.root).resolve())
    except Exception as e:
        print(f'HOLD_V04_TFIDF_SELECTION: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__':main()
