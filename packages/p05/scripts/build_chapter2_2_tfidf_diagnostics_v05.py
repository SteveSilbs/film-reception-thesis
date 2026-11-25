#!/usr/bin/env python3
"""Chapter 2.2 v0.5 diagnostics on *frozen* TF-IDF predictions.

No outcome model is refitted, selected, or tuned. Training-only char TF-IDF
is reconstructed solely to measure vocabulary coverage. Final-test films are
never vectorized, predicted, scored, or included in diagnostics.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

CONFIG = 'config/chapter2_2_tfidf_diagnostics_v05.json'
OUT_FILES = (
    'target_shift.csv', 'prediction_error_summary.csv',
    'gap_error_decomposition.csv', 'gap_magnitude_errors.csv',
    'text_feature_coverage.csv', 'text_length_error_bands.csv',
    'diagnostic_decisions.json', 'report.json', 'summary.txt'
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def num_metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    require(y.ndim == 1 and p.shape == y.shape and np.isfinite(y).all() and np.isfinite(p).all(), 'Nonfinite predictions/targets')
    residual = p - y
    den = float(np.sum((y - y.mean())**2))
    return {
        'n':len(y), 'mae':float(np.mean(np.abs(residual))),
        'rmse':float(np.sqrt(np.mean(residual**2))),
        'r2':float(1-np.sum(residual**2)/den) if den>0 else None,
        'bias_pred_minus_actual':float(np.mean(residual)),
        'actual_mean':float(np.mean(y)), 'predicted_mean':float(np.mean(p)),
        'actual_sd':float(np.std(y, ddof=0)), 'predicted_sd':float(np.std(p, ddof=0)),
    }


def quantile(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def describe_shift(train: pd.DataFrame, val: pd.DataFrame, target_names):
    records=[]
    for t in target_names:
        x=train[t].to_numpy(float); y=val[t].to_numpy(float)
        pooled = float(np.sqrt((np.var(x, ddof=1)+np.var(y, ddof=1))/2))
        smean=float((np.mean(y)-np.mean(x))/pooled) if pooled>0 else None
        # Empirical KS distance for descriptive distributional shift; no inferential p-value.
        xx=np.sort(x); yy=np.sort(y); vals=np.unique(np.r_[xx,yy]);
        ecdf_x=np.searchsorted(xx, vals, side='right')/len(xx)
        ecdf_y=np.searchsorted(yy, vals, side='right')/len(yy)
        records.append({
            'target':t,'n_train':len(x),'n_validation':len(y),
            'train_mean':float(x.mean()), 'validation_mean':float(y.mean()),
            'validation_minus_train_mean':float(y.mean()-x.mean()),
            'standardized_mean_difference':smean,
            'train_sd':float(x.std(ddof=0)), 'validation_sd':float(y.std(ddof=0)),
            'train_median':quantile(x,.5),'validation_median':quantile(y,.5),
            'train_p10':quantile(x,.1),'validation_p10':quantile(y,.1),
            'train_p90':quantile(x,.9),'validation_p90':quantile(y,.9),
            'empirical_ks_distance':float(np.max(np.abs(ecdf_x-ecdf_y)))
        })
    return pd.DataFrame(records)


def combine_predictions(frame, predictions, split, targets):
    left=frame.loc[frame.split.eq(split), ['film_id','description_text','has_text','source_conflict_flag',*targets]].copy()
    left['film_id']=left.film_id.astype(str)
    pp=predictions.copy()
    pp['film_id']=pp.film_id.astype(str)
    require(not left.film_id.duplicated().any() and not pp.film_id.duplicated().any(), 'Nonunique IDs')
    require(set(left.film_id)==set(pp.film_id), f'{split} prediction IDs mismatch')
    # v04 has two distinct column prefixes for training OOF versus validation.
    prefix = 'pred_' if split=='train' else 'pred_selected_'
    for t in targets:
        require(prefix+t in pp.columns, f'Missing {split} prediction for {t}')
    joined=left.merge(pp[['film_id',*(prefix+t for t in targets)]], on='film_id',validate='one_to_one')
    for t in targets:
        joined['pred_'+t]=joined[prefix+t].to_numpy(float)
    joined=joined[['film_id','description_text','has_text','source_conflict_flag',*targets,*(f'pred_{t}' for t in targets)]]
    return joined.sort_values('film_id').reset_index(drop=True)


def summarize_prediction_errors(frame_by_split, targets):
    rec=[]
    for sp, df in frame_by_split.items():
        for t in targets:
            m=num_metrics(df[t],df['pred_'+t]);rec.append({'split':sp,'target':t,**m,
              'prediction_role':'grouped_train_oof_3fold' if sp=='train' else 'fit_on_all_train_validate'})
    return pd.DataFrame(rec)


def decompose_gap(df:pd.DataFrame,split:str):
    e_a=df.pred_audience_score.to_numpy(float)-df.audience_score.to_numpy(float)
    e_c=df.pred_critic_score.to_numpy(float)-df.critic_score.to_numpy(float)
    observed=df.signed_gap_audience_minus_critic.to_numpy(float)
    predicted=df.pred_signed_gap_audience_minus_critic.to_numpy(float)
    derived=df.pred_audience_score.to_numpy(float)-df.pred_critic_score.to_numpy(float)
    mse_a=float(np.mean(e_a**2));mse_c=float(np.mean(e_c**2))
    cross=float(np.mean(e_a*e_c))
    derived_gap_mse=float(np.mean((derived-observed)**2))
    signed_direct_mse=float(np.mean((predicted-observed)**2))
    covariance=float(np.mean((e_a-e_a.mean())*(e_c-e_c.mean())))
    return {
       'split':split,'n_films':len(df),'critic_error_bias':float(e_c.mean()),
       'audience_error_bias':float(e_a.mean()),
       'critic_mse':mse_c, 'audience_mse':mse_a,
       'twice_mean_error_product':float(2*cross),
       'derived_signed_gap_mse':derived_gap_mse,
       'identity_mse_a_plus_mse_c_minus_2product':mse_a+mse_c-2*cross,
       'signed_gap_mse_from_direct_model':signed_direct_mse,
       'direct_vs_derived_max_abs_pred_difference':float(np.max(np.abs(derived-predicted))),
       'error_covariance':covariance,
       'error_pearson_corr':float(np.corrcoef(e_a,e_c)[0,1]) if np.std(e_a)>0 and np.std(e_c)>0 else None,
       'signed_gap_true_sd':float(np.std(observed)),
       'signed_gap_predicted_sd':float(np.std(predicted)),
       'absolute_gap_true_sd':float(df.absolute_gap.std(ddof=0)),
       'absolute_gap_predicted_sd':float(df.pred_absolute_gap.std(ddof=0))
    }


def length_band(n):
    if n==0: return '00_empty'
    if n<10: return '01_1_to_9'
    if n<25: return '02_10_to_24'
    if n<50: return '03_25_to_49'
    return '04_50_plus'


def gap_band(n):
    if n<10: return '00_0_to_9'
    if n<20: return '01_10_to_19'
    if n<40: return '02_20_to_39'
    return '03_40_plus'


def grouped_errors(frames, targets, by):
    results=[]
    for sp, df in frames.items():
        if by=='length':
            cat=df.description_text.fillna('').astype(str).map(lambda s:length_band(len(s.split())))
            include=targets
        else:
            cat=df.absolute_gap.astype(float).map(gap_band)
            include=['signed_gap_audience_minus_critic','absolute_gap']
        for label in sorted(cat.unique()):
            mask=cat.eq(label).to_numpy()
            for target in include:
                stats=num_metrics(df.loc[mask,target],df.loc[mask,'pred_'+target])
                results.append({'split':sp,'group':label,'target':target,**stats})
    return pd.DataFrame(results)


def text_diagnostics(train:pd.DataFrame,val:pd.DataFrame, cfg04:dict):
    selected = next(s for s in cfg04['selection']['representations'] if s['name']=='char_wb_3to5')
    kwargs=dict(selected['params']);kwargs['ngram_range']=tuple(kwargs['ngram_range'])
    vec=TfidfVectorizer(**kwargs)
    train_text=train.description_text.fillna('').astype(str).tolist()
    val_text=val.description_text.fillna('').astype(str).tolist()
    xtr=vec.fit_transform(train_text)
    xval=vec.transform(val_text)
    analyzer=vec.build_analyzer()
    vocab=vec.vocabulary_
    require(0<len(vocab)<=25000, 'Unexpected TF-IDF vocabulary size')
    # Feature diagnostics only; no target fitting or outcome-dependent tuning.
    rows=[]
    for split,frame,texts,matrix in [('train',train,train_text,xtr),('validation',val,val_text,xval)]:
        word_counts=np.asarray([len(t.split()) for t in texts])
        nnz=np.diff(matrix.indptr)
        cover=[];unseen=0;allgrams=0
        for t in texts:
            grams=analyzer(t)
            count=sum(g in vocab for g in grams)
            cover.append((count/len(grams)) if grams else np.nan)
            allgrams+=len(grams);unseen+=len(grams)-count
        cover=np.asarray(cover,float)
        rows.append({
            'split':split,'n_films':len(frame),'n_nonempty':int((word_counts>0).sum()),
            'missing_count':int((word_counts==0).sum()),
            'conflict_count':int(frame.source_conflict_flag.fillna(False).astype(bool).sum()),
            'mean_words':float(word_counts.mean()),'median_words':float(np.median(word_counts)),
            'p10_words':float(np.quantile(word_counts,.1)), 'p90_words':float(np.quantile(word_counts,.9)),
            'vocabulary_size_fit_on_training_only':len(vocab),
            'avg_nnz_features_per_film':float(np.mean(nnz)),
            'zero_vector_films':int(np.sum(nnz==0)),
            'char_ngram_occurrences':int(allgrams),
            'char_ngram_unseen_occurrences':int(unseen),
            'char_ngram_occurrence_coverage':float(1-unseen/allgrams) if allgrams else None,
            'mean_per_film_char_ngram_coverage_nonempty':float(np.nanmean(cover)) if np.isfinite(cover).any() else None,
            'method':'char_wb_3to5_fit_train_only_diagnostic_reconstruction'
        })
    return pd.DataFrame(rows)


def decisions(error_summary:pd.DataFrame, shift:pd.DataFrame):
    va=error_summary.loc[error_summary.split.eq('validation')].set_index('target')
    required=['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']
    return {
        'decision':'GO_TARGETED_TRAIN_ONLY_MODEL_ASSESSMENT_NO_FINAL_TEST_YET',
        'overall_receipt':'DIAGNOSTIC_ONLY_NO_MODEL_RESELECTION',
        'score_targets_positive_validation_r2':bool((va.loc[required[:2],'r2']>0).all()),
        'gap_targets_positive_validation_r2':bool((va.loc[required[2:],'r2']>0).all()),
        'interpretation':'Investigate signed and absolute gap instability before choosing additional candidate models; make no validation-driven selection.',
        'next_experiments_must_be_preregistered_train_cv_only':True,
        'final_test_remains_unscored':True,
        'no_historical_prerelease_provenance':True
    }


def load_inputs(root,cfg):
    paths=cfg['input_paths']
    for key,rel in paths.items():
        p=root/rel
        require(p.is_file(), f'Missing input {key}: {p}')
        require(sha(p)==cfg['frozen_sha256'][key], f'Frozen input hash mismatch: {key}')
    r=json.loads((root/paths['v04_report']).read_text('utf-8'))
    require(r['status']=='PASS_V04_TFIDF_TRAIN_CV_VALIDATION_ONLY', 'v0.4 not passed')
    require(r['test_transform_or_prediction_performed'] is False, 'v0.4 touched final test')
    require(r['config_sha256']==cfg['frozen_sha256']['v04_config'], 'v0.4 config mismatch')
    for name,digest in r['output_sha256'].items():
        key={'cv_results.csv':'v04_cv','selected_configs.csv':'v04_selected',
             'validation_metrics.csv':'v04_metrics','validation_predictions.csv':'v04_val_predictions',
             'selected_train_oof_predictions.csv':'v04_train_oof_predictions',
             'duplicate_text_audit.json':'v04_duplicate_audit'}[name]
        require(digest==cfg['frozen_sha256'][key],f'v0.4 report output pin mismatch: {key}')
    spec=json.loads((root/paths['v04_config']).read_text('utf-8'))
    selected=pd.read_csv(root/paths['v04_selected'])
    require(len(selected)==4 and (selected.representation=='char_wb_3to5').all() and (selected.alpha==10).all(), 'Unrecognized frozen selections')
    corpus=pd.read_parquet(root/paths['corpus'],columns=['film_id','split','description_text','has_text','source_conflict_flag'])
    target=pd.read_parquet(root/paths['targets'],columns=['film_id','split',*cfg['target_names']])
    require(len(corpus)==len(target)==cfg['master_n'], 'Wrong canonical population')
    for df in [corpus,target]:
        df['film_id']=df.film_id.astype(str)
        require(df.film_id.notna().all() and not df.film_id.duplicated().any(), 'Duplicate or null film_id')
        require(df.split.value_counts().to_dict()==cfg['split_n'],'Frozen split counts changed')
    require(set(corpus.film_id)==set(target.film_id),'Film populations differ')
    frame=corpus.merge(target,on=['film_id','split'],validate='one_to_one')
    require(len(frame)==cfg['master_n'],'Film splits do not reconcile')
    require(int(frame.has_text.sum())==13169, 'Corpus text count differs')
    require(np.isclose(frame.audience_score-frame.critic_score,frame.signed_gap_audience_minus_critic).all(), 'Signed gap inconsistent')
    require(np.isclose(frame.signed_gap_audience_minus_critic.abs(),frame.absolute_gap).all(),'Absolute gap inconsistent')
    # v04 training and validation predictions are already frozen and hashed.
    oof=pd.read_csv(root/paths['v04_train_oof_predictions'],dtype={'film_id':str})
    valpred=pd.read_csv(root/paths['v04_val_predictions'],dtype={'film_id':str})
    require(len(oof)==9002 and len(valpred)==2297, 'Frozen prediction size mismatch')
    test=set(frame.loc[frame.split.eq('test'),'film_id'])
    require(set(oof.film_id).isdisjoint(test) and set(valpred.film_id).isdisjoint(test),'Test film entered v0.5 predictions')
    train=combine_predictions(frame,oof,'train',cfg['target_names'])
    val=combine_predictions(frame,valpred,'validation',cfg['target_names'])
    require(not set(train.film_id)&set(val.film_id),'Train/val film overlap')
    return train,val,spec


def run(root:Path):
    cfg=json.loads((root/CONFIG).read_text('utf-8'))
    require(cfg['no_test_transform_or_prediction'] is True and cfg['no_existing_outputs_overwritten'] is True,'Frozen policy changed')
    out=root/cfg['out_dir']
    require(not any((out/name).exists() for name in OUT_FILES), 'v0.5 outputs already exist: refusing overwrite')
    tr,va,spec=load_inputs(root,cfg)
    frames={'train':tr,'validation':va}
    shift=describe_shift(tr,va,cfg['target_names'])
    errors=summarize_prediction_errors(frames,cfg['target_names'])
    decomp=pd.DataFrame([decompose_gap(df,s) for s,df in frames.items()])
    require(np.isclose(decomp['derived_signed_gap_mse'],decomp['identity_mse_a_plus_mse_c_minus_2product'],atol=1e-8,rtol=0).all(), 'Error MSE identity failed')
    gap=grouped_errors(frames,cfg['target_names'],'gap')
    length=grouped_errors(frames,cfg['target_names'],'length')
    text=text_diagnostics(tr,va,spec)
    decisions_json=decisions(errors,shift)
    out.mkdir(parents=True,exist_ok=True)
    outputs={'target_shift.csv':shift,'prediction_error_summary.csv':errors,
      'gap_error_decomposition.csv':decomp,'gap_magnitude_errors.csv':gap,
      'text_feature_coverage.csv':text,'text_length_error_bands.csv':length}
    for name,data in outputs.items():data.to_csv(out/name,index=False,float_format='%.12g')
    (out/'diagnostic_decisions.json').write_text(json.dumps(decisions_json,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    report={
      'phase':cfg['phase'],'version':'v0.5','status':'PASS_V05_TFIDF_DIAGNOSTICS_NO_MODEL_SELECTION',
      'study_type':cfg['study_type'],'population':cfg['master_n'],
      'split_sizes':cfg['split_n'], 'final_test_transformed_or_predicted':False,
      'model_fitted':False, 'model_selected':False, 'train_char_vocabulary_reconstructed_only_for_diagnostics':True,
      'v04_predictions_reused_without_modification':True,
      'input_sha256':cfg['frozen_sha256'], 'config_sha256':sha(root/CONFIG),
      'output_sha256':{name:sha(out/name) for name in (*outputs,'diagnostic_decisions.json')},
      'analysis_counts':{'target_shift_rows':len(shift),'error_summary_rows':len(errors),
        'gap_decomposition_rows':len(decomp),'gap_band_rows':len(gap),'length_band_rows':len(length),'text_feature_rows':len(text)},
      'headline':{'validation_r2':{t:float(errors.loc[(errors.split=='validation')&(errors.target==t),'r2'].iloc[0]) for t in cfg['target_names']},
        'train_vs_validation_distribution_smd':{r.target:float(r.standardized_mean_difference) for r in shift.itertuples(index=False)},
        'validation_char_ngram_occurrence_coverage':float(text.loc[text.split=='validation','char_ngram_occurrence_coverage'].iloc[0])},
      'decision':decisions_json,
      'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
      'limitations':['Training grouped out-of-fold estimates use smaller fit folds than validation predictions fitted on all training films; their errors are not directly matched generalization estimates.',
        'Validation outcomes have been inspected in prior phases. No model choice is made using this diagnostic.',
        'Text n-gram coverage is descriptive, not a new predictive feature or model selection.',
        'Cached plots are not certified historically available before release.',
        'Exact duplicate checks cannot exclude semantic near-duplicates.',
        'No inference or causal claims from this diagnostic. Original final-test films never scored.']
    }
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['DMC CHAPTER 2.2 v0.5 — RETROSPECTIVE PLOT TF-IDF DIAGNOSTICS',
      'STATUS: '+report['status'], 'Cohort 13,180; train 9,002; validation 2,297; final test 1,881 UNSCORED',
      'Frozen v0.4 training OOF/validation predictions reused; NO new outcome model fit/selection.',
      'TRAIN vs VALIDATION target-distribution shift (standardized mean differences):']
    for r in shift.itertuples(index=False):lines.append(f'  {r.target}: {r.standardized_mean_difference:+.4f} (train mean={r.train_mean:.3f}, val mean={r.validation_mean:.3f})')
    lines.append('VALIDATION R2 of selected v0.4 models:')
    for r in errors.itertuples(index=False):
        if r.split=='validation':lines.append(f'  {r.target}: {r.r2:+.5f}; MAE={r.mae:.4f}; prediction bias={r.bias_pred_minus_actual:+.4f}')
    lines.append('VALIDATION char ngram coverage: '+f"{report['headline']['validation_char_ngram_occurrence_coverage']:.4%}")
    lines.append('DECISION: '+decisions_json['decision'])
    lines.append('Retrospective corpus; historically pre-release availability NOT proven.')
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print((out/'summary.txt').read_text('utf-8'))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    args=p.parse_args()
    try:run(Path(args.root).resolve())
    except Exception as e:
        print(f'HOLD_V05_TFIDF_DIAGNOSTICS: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)

if __name__=='__main__': main()
