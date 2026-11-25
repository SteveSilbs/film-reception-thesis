#!/usr/bin/env python3
"""DMC Chapter 2.2 v0.6: TRAIN-only CV sparse-model comparison.

Target-blind feature setup; grouped identical texts. No validation/test transforms,
models, predictions, scores, or tuning. Reuse exactly frozen v0.4 Ridge OOF.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVR

SPEC = 'config/chapter2_2_tfidf_alternative_models_v06.json'
OUTPUTS = ('cv_results.csv', 'selected_train_only.csv', 'train_oof_predictions.csv',
           'cv_fold_audit.csv', 'model_readiness.json', 'report.json', 'summary.txt')


def require(condition, msg):
    if not bool(condition):
        raise ValueError(msg)


def digest(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for part in iter(lambda: fh.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def metrics(y, pred):
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    require(y.shape == pred.shape and y.size and np.isfinite(y).all() and np.isfinite(pred).all(), 'Invalid metrics vectors')
    return {'mae': float(mean_absolute_error(y, pred)),
            'rmse': float(np.sqrt(mean_squared_error(y, pred))),
            'r2': float(r2_score(y, pred)),
            'bias': float((pred - y).mean()),
            'predicted_sd': float(pred.std(ddof=0)),
            'actual_sd': float(y.std(ddof=0))}


def text_hash(text):
    return hashlib.sha256(' '.join(str(text).casefold().split()).encode('utf8')).hexdigest()


def groups_for(frame):
    result = []
    for film_id, text in zip(frame.film_id, frame.description_text):
        text = '' if pd.isna(text) else str(text)
        result.append('text:' + text_hash(text) if text.strip() else 'missing:' + str(film_id))
    return np.array(result, dtype=object)


def make_vectorizer(rep):
    params = dict(rep['params'])
    params['ngram_range'] = tuple(params['ngram_range'])
    return TfidfVectorizer(**params)


def estimator(candidate, cfg):
    family = candidate['family']
    if family == 'linear_svr':
        return LinearSVR(C=float(candidate['C']), epsilon=float(candidate['epsilon']), **cfg['model_space']['linear_svr'])
    if family == 'sgd_elasticnet':
        return SGDRegressor(penalty='elasticnet', alpha=float(candidate['alpha']), l1_ratio=float(candidate['l1_ratio']), **cfg['model_space']['sgd'])
    raise ValueError('Unrecognized estimator family: '+str(family))


def model_oof(train, cfg, rep):
    """Strictly train OOF predictions for candidate-model x target.

    Returns wide film-aligned table, fold provenance, and warnings per candidate.
    Never accesses validation or test content.
    """
    texts = train.description_text.fillna('').astype(str).tolist()
    group = groups_for(train)
    folds = list(GroupKFold(n_splits=int(cfg['model_space']['folds'])).split(np.arange(len(train)), groups=group))
    unique_names = [c['name'] for c in cfg['model_space']['candidates']]
    require(len(set(unique_names)) == len(unique_names), 'Duplicate candidate name')
    targets = cfg['target_names']
    data = train[targets].to_numpy(float)
    require(np.isfinite(data).all(), 'Missing training outcomes')
    candidate_preds = {c:np.full((len(train),len(targets)),np.nan) for c in unique_names}
    audit=[]
    for fold_idx, (fitidx, holdidx) in enumerate(folds):
        require(set(group[fitidx]).isdisjoint(set(group[holdidx])), 'Text leakage across CV folds')
        vec = make_vectorizer(rep)
        x_fit = vec.fit_transform([texts[i] for i in fitidx])
        x_hold = vec.transform([texts[i] for i in holdidx])
        require(x_fit.shape[1] > 0, 'Empty CV vocabulary')
        fold_group = pd.Series(group[holdidx])
        audit.append({'fold':fold_idx, 'n_fit':len(fitidx), 'n_holdout':len(holdidx),
                      'vocabulary_size':x_fit.shape[1],
                      'n_holdout_distinct_plot_groups':int(fold_group.nunique()),
                      'n_holdout_nonempty_text':int(sum(bool(texts[i].strip()) for i in holdidx))})
        for candidate in cfg['model_space']['candidates']:
            for j, target in enumerate(targets):
                ym = float(data[fitidx, j].mean())
                ys = float(data[fitidx, j].std())
                ys = ys if ys > 1e-12 else 1.0
                fit_z = (data[fitidx, j]-ym)/ys
                mod = estimator(candidate, cfg)
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter('always', ConvergenceWarning)
                    mod.fit(x_fit, fit_z)
                pred = np.asarray(mod.predict(x_hold), dtype=float)*ys+ym
                require(np.isfinite(pred).all(), f'Non-finite predictions for {candidate["name"]}:{target}')
                candidate_preds[candidate['name']][holdidx,j]=pred
                audit[-1][f'warning_{candidate["name"]}_{target}'] = sum(issubclass(w.category, ConvergenceWarning) for w in recorded)
    out = pd.DataFrame({'film_id':train.film_id.to_numpy()})
    for candidate in cfg['model_space']['candidates']:
        for j,target in enumerate(targets):
            arr=candidate_preds[candidate['name']][:,j]
            require(np.isfinite(arr).all(), 'Incomplete OOF prediction')
            out[f'pred__{candidate["name"]}__{target}']=arr
    return out,pd.DataFrame(audit)


def candidate_metrics(train, new_oof, ridge_oof, cfg):
    names=cfg['target_names']
    require(len(new_oof)==len(train) and len(ridge_oof)==len(train), 'OOF row mismatch')
    require(new_oof.film_id.astype(str).tolist()==train.film_id.astype(str).tolist(), 'Candidate OOF IDs mismatch')
    require(ridge_oof.film_id.astype(str).tolist()==train.film_id.astype(str).tolist(), 'Frozen Ridge OOF IDs mismatch')
    rows=[]
    for target in names:
        y=train[target].to_numpy(dtype=float)
        pred_candidates=[('ridge_v04_frozen','ridge_v04_frozen',ridge_oof[f'pred_{target}'].to_numpy(float))]
        pred_candidates += [(c['name'],c['family'],new_oof[f'pred__{c["name"]}__{target}'].to_numpy(float)) for c in cfg['model_space']['candidates']]
        for name,family,pred in pred_candidates:
            met=metrics(y,pred)
            # Large-gap losses are diagnostic only; these use observed train OOF outcomes.
            mask=(train['absolute_gap'].to_numpy(float)>=40)
            large_mae=float(np.mean(np.abs(pred[mask]-y[mask]))) if ('gap' in target and mask.any()) else np.nan
            rows.append({'target':target,'candidate':name,'family':family,'n_oof':len(y),
                         'large_gap_ge40_n':int(mask.sum()) if 'gap' in target else 0,
                         'large_gap_ge40_mae':large_mae, **met})
    df=pd.DataFrame(rows).sort_values(['target','mae','rmse','candidate']).reset_index(drop=True)
    baseline=df.loc[df.candidate=='ridge_v04_frozen'].set_index('target')
    df['ridge_v04_cv_mae']=df.target.map(baseline.mae)
    df['delta_mae_vs_ridge']=df.mae-df.ridge_v04_cv_mae
    df['relative_mae_improvement_vs_ridge']=(df.ridge_v04_cv_mae-df.mae)/df.ridge_v04_cv_mae
    return df


def select_from_cv(results,cfg):
    threshold=float(cfg['assessment']['meaningful_mae_improvement_threshold_fraction'])
    selected=[]
    for target in cfg['target_names']:
        subset=results.loc[results.target.eq(target)].sort_values(['mae','rmse','candidate'],kind='mergesort')
        chosen=subset.iloc[0].to_dict()
        base=results.loc[results.target.eq(target)&results.candidate.eq('ridge_v04_frozen')].iloc[0]
        gain=(float(base.mae)-float(chosen['mae']))/float(base.mae)
        chosen['primary_cv_candidate']=chosen['candidate']
        chosen['model_change_warranted']=(chosen['candidate']!='ridge_v04_frozen' and gain>=threshold)
        chosen['recommended_reference']=chosen['candidate'] if chosen['model_change_warranted'] else 'ridge_v04_frozen'
        chosen['improvement_threshold_fraction']=threshold
        selected.append(chosen)
    return pd.DataFrame(selected).sort_values('target').reset_index(drop=True)


def load_inputs(root,cfg):
    for key,path in cfg['paths'].items():
        full=root/path
        require(full.is_file(),f'Missing input: {full}')
        expected=cfg['expected_sha256'].get(key)
        if expected:
            require(digest(full)==expected,f'Frozen input changed: {full}')
    v04report=json.loads((root/cfg['paths']['v04_report']).read_text('utf8'))
    v05report=json.loads((root/cfg['paths']['v05_report']).read_text('utf8'))
    v05decision=json.loads((root/cfg['paths']['v05_decisions']).read_text('utf8'))
    require(v04report['status']=='PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY','v0.4 run not passed')
    require(v05report['status']=='PASS_V05_TFIDF_DIAGNOSTICS_NO_MODEL_SELECTION','v0.5 run not passed')
    require(v05report['decision']['decision']=='GO_TARGETED_TRAIN_ONLY_MODEL_ASSESSMENT_NO_FINAL_TEST_YET','Unexpected v0.5 decision')
    require(v05report['final_test_transformed_or_predicted'] is False,'v0.5 touched final test')
    require(v05decision.get('decision')=='GO_TARGETED_TRAIN_ONLY_MODEL_ASSESSMENT_NO_FINAL_TEST_YET', 'v0.5 decision file inconsistent')
    # Reuse frozen validated v0.4 loader: checks canonical/targets/splits/v0.3 hashes.
    from build_chapter2_2_tfidf_feature_selection_v04 import load_verified_inputs
    v04cfg=json.loads((root/cfg['paths']['v04_config']).read_text('utf8'))
    frame,_=load_verified_inputs(root,v04cfg)
    require(len(frame)==cfg['master_n'], 'Canonical film population mismatch')
    require(frame.split.value_counts().to_dict()==cfg['split_n'], 'Frozen split sizes mismatch')
    prior_selected=pd.read_csv(root/cfg['paths']['v04_selected'])
    assert_targets=set(cfg['target_names'])
    require(set(prior_selected.target)==assert_targets and len(prior_selected)==4, 'v0.4 target selection changed')
    require(all(prior_selected.representation.eq('char_wb_3to5')) and all(np.isclose(prior_selected.alpha,10)), 'v0.4 selected representation/alpha changed')
    rep=[r for r in v04cfg['selection']['representations'] if r['name']=='char_wb_3to5']
    require(len(rep)==1,'Frozen character representation missing')
    return frame,rep[0],v04report,v05report


def check_ridge_metrics(train,ridge_oof,cfg,root):
    prior=pd.read_csv(root/cfg['paths']['v04_cv'])
    for t in cfg['target_names']:
        row=prior.loc[prior.target.eq(t)&prior.representation.eq('char_wb_3to5')&np.isclose(prior.alpha,10)]
        require(len(row)==1,'Ridge comparator missing from v0.4 CV')
        observed=metrics(train[t],ridge_oof[f'pred_{t}'])
        require(abs(observed['mae']-float(row.iloc[0].cv_mae))<1e-7,'Frozen Ridge OOF did not match v0.4 CV results')
    return True


def run(root):
    cfg=json.loads((root/SPEC).read_text('utf8'))
    require(cfg['assessment']['no_validation_transforms_or_predictions'] and cfg['assessment']['no_test_transforms_or_predictions'], 'CV-only policy disabled')
    frame,rep,v04report,v05report=load_inputs(root,cfg)
    train=frame.loc[frame.split.eq('train')].sort_values('film_id').reset_index(drop=True)
    require(len(train)==cfg['split_n']['train'],'Training cohort size mismatch')
    ridge_oof=pd.read_csv(root/cfg['paths']['v04_train_oof']).sort_values('film_id').reset_index(drop=True)
    check_ridge_metrics(train,ridge_oof,cfg,root)
    out=root/cfg['output_dir']
    require(not any((out/name).exists() for name in OUTPUTS), 'Existing v0.6 outputs detected; refusing overwrite')
    new_oof,folds=model_oof(train,cfg,rep)
    res=candidate_metrics(train,new_oof,ridge_oof,cfg)
    sel=select_from_cv(res,cfg)
    out.mkdir(parents=True,exist_ok=True)
    res.to_csv(out/'cv_results.csv',index=False,float_format='%.12g')
    sel.to_csv(out/'selected_train_only.csv',index=False,float_format='%.12g')
    new_oof.to_csv(out/'train_oof_predictions.csv',index=False,float_format='%.12g')
    folds.to_csv(out/'cv_fold_audit.csv',index=False)
    readiness={'interpretation':'EXPLORATORY_TRAIN_CV_ONLY_NOT_VALIDATION_SELECTED',
               'criterion':'min train OOF MAE; require >=1% gain over v0.4 Ridge to recommend model change',
               'recommendations':[{ 'target':str(r.target),'best_candidate':str(r.primary_cv_candidate),
                                   'reference_to_carry_forward':str(r.recommended_reference),
                                   'model_change_warranted':bool(r.model_change_warranted),
                                   'gain_fraction':float(r.relative_mae_improvement_vs_ridge)} for r in sel.itertuples(index=False)],
               'caution':'Train-only differences need paired uncertainty before inferential claims; no validation/test results produced.'}
    (out/'model_readiness.json').write_text(json.dumps(readiness,indent=2,allow_nan=False)+'\n',encoding='utf8')
    output_hashes={n:digest(out/n) for n in OUTPUTS if n not in ('report.json','summary.txt')}
    rpt={'phase':cfg['phase'],'version':'v0.6','status':'PASS_V06_TRAIN_ONLY_ALTERNATIVE_MODELS',
         'study_type':cfg['study_type'], 'population':cfg['master_n'], 'train_oof_films':len(train),
         'validation_films_not_transformed_or_scored':cfg['split_n']['validation'],
         'test_films_not_transformed_or_scored':cfg['split_n']['test'],
         'four_targets':cfg['target_names'], 'representation':'char_wb_3to5_frozen_v04',
         'grouped_folds':int(cfg['model_space']['folds']),
         'cv_candidates_per_target':len(cfg['model_space']['candidates'])+1,
         'candidate_models':[x['name'] for x in cfg['model_space']['candidates']],
         'frozen_reference':'ridge_v04_frozen_alpha10',
         'config_sha256':digest(root/SPEC),
         'input_sha256':{k:digest(root/v) for k,v in cfg['paths'].items()},
         'output_sha256':output_hashes,
         'fold_audit':folds.to_dict(orient='records'),
         'selection_train_cv_only':readiness['recommendations'],
         'limitations':['Retrospective cached text is not certified historically prerelease.',
                        'No validation/test outcome modeling, vectors or predictions are used in v0.6 (the v0.4 validation data are not re-analyzed).',
                        'v0.4 validation was inspected previously; CV gains may not transfer.',
                        'No new model is accepted or promoted on validation outcomes.',
                        'Missing-text films use empty strings and train-fold-only TF-IDF.',
                        'SGD elastic net is a stochastic optimization approximation, not exact coordinate-descent ElasticNet.',
                        'Training scores are pooled GroupKFold out-of-fold; no uncertainty intervals yet.']}
    (out/'report.json').write_text(json.dumps(rpt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    lines=['DMC CHAPTER 2.2 v0.6 — TRAIN-ONLY ALTERNATIVE MODEL ASSESSMENT',
           'STATUS: '+rpt['status'],
           f'Train CV {len(train):,}; validation {cfg["split_n"]["validation"]:,} NOT EVALUATED; final test {cfg["split_n"]["test"]:,} NOT EVALUATED',
           'Frozen char_wb 3–5; GroupKFold 3; 4 alternative candidate models + v0.4 Ridge reference.','',
           'TRAIN OOF candidate rankings (lower MAE better):']
    for t in cfg['target_names']:
        lines.append(f'\n{t}:')
        for r in res.loc[res.target.eq(t)].itertuples(index=False):
            lines.append(f'  {r.candidate:24s} MAE={r.mae:.5f}, RMSE={r.rmse:.5f}, R2={r.r2:+.5f}, pred_SD={r.predicted_sd:.4f}, gain_vs_Ridge={100*r.relative_mae_improvement_vs_ridge:+.2f}%')
        s=sel.loc[sel.target.eq(t)].iloc[0]
        lines.append(f'  REFERENCE FOR NEXT PHASE: {s.recommended_reference} (>=1% change rule)')
    lines.extend(['','No v0.6 validation/test predictions. No prospective pre-release claim.'])
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines))
    return rpt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    args=parser.parse_args()
    try:
        run(args.root.resolve())
    except (ValueError,KeyError,FileNotFoundError) as err:
        print('FAIL_V06:',err,file=sys.stderr)
        raise SystemExit(2)

if __name__=='__main__':main()
