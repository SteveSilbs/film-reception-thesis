#!/usr/bin/env python3
"""Independent read-only QA of Chapter 2.2 v0.5 diagnostic results."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

SPEC='config/chapter2_2_tfidf_diagnostics_v05.json'
RESULTS=('target_shift.csv','prediction_error_summary.csv','gap_error_decomposition.csv',
         'gap_magnitude_errors.csv','text_feature_coverage.csv','text_length_error_bands.csv',
         'diagnostic_decisions.json')

def hash_file(file):
    h=hashlib.sha256()
    with Path(file).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def check(ok,reason):
    if not bool(ok):raise ValueError(reason)

def close(x,y,atol=1e-7):
    return np.isclose(float(x),float(y),rtol=0,atol=atol)

def verify(root:Path):
    cfg=json.loads((root/SPEC).read_text('utf8'))
    out=root/cfg['out_dir']
    report=json.loads((out/'report.json').read_text('utf8'))
    check(report['status']=='PASS_V05_TFIDF_DIAGNOSTICS_NO_MODEL_SELECTION','Build not passed')
    check(report['config_sha256']==hash_file(root/SPEC),'Config hash changed')
    check(report['population']==13180 and report['split_sizes']==cfg['split_n'],'Cohort changed')
    check(report['model_fitted'] is False and report['model_selected'] is False,'New outcome model claimed')
    check(report['final_test_transformed_or_predicted'] is False,'Test set touched')
    check(report['v04_predictions_reused_without_modification'] is True,'Frozen v04 reuse not confirmed')
    for key,path in cfg['input_paths'].items():
        check(hash_file(root/path)==cfg['frozen_sha256'][key],f'Input hash drift {key}')
    check(report['input_sha256']==cfg['frozen_sha256'],'Pinned inputs differ')
    for name in RESULTS:
        check(hash_file(out/name)==report['output_sha256'][name],f'Output mismatch: {name}')
    shift=pd.read_csv(out/'target_shift.csv')
    errors=pd.read_csv(out/'prediction_error_summary.csv')
    decomp=pd.read_csv(out/'gap_error_decomposition.csv')
    gap=pd.read_csv(out/'gap_magnitude_errors.csv')
    txt=pd.read_csv(out/'text_feature_coverage.csv')
    lengths=pd.read_csv(out/'text_length_error_bands.csv')
    dec=json.loads((out/'diagnostic_decisions.json').read_text('utf8'))
    expected=set(cfg['target_names'])
    check(len(shift)==4 and set(shift.target)==expected,'Missing target-shift results')
    check(len(errors)==8 and set(errors.target)==expected and set(errors.split)=={'train','validation'},'Missing split error results')
    check(len(decomp)==2 and set(decomp.split)=={'train','validation'},'Missing gap decomposition')
    check(len(txt)==2 and set(txt.split)=={'train','validation'},'Missing text diagnostics')
    check(len(gap)>0 and len(lengths)>0,'Missing grouped diagnostics')
    check(dec==report['decision'] and dec['final_test_remains_unscored'] is True,'Decision mismatch')
    targets=pd.read_parquet(root/cfg['input_paths']['targets'],columns=['film_id','split',*cfg['target_names']])
    check(len(targets)==13180 and targets.split.value_counts().to_dict()==cfg['split_n'],'Target split drift')
    check(not targets.film_id.duplicated().any(),'Duplicated target IDs')
    targets['film_id']=targets.film_id.astype(str)
    tids=set(targets.loc[targets.split.eq('test'),'film_id'])
    oof=pd.read_csv(root/cfg['input_paths']['v04_train_oof_predictions'],dtype={'film_id':str})
    val=pd.read_csv(root/cfg['input_paths']['v04_val_predictions'],dtype={'film_id':str})
    check(len(oof)==9002 and len(val)==2297,'Frozen prediction counts incorrect')
    check(not (set(oof.film_id)|set(val.film_id))&tids,'Test IDs in frozen prediction files')
    for period,pp,prefix in [('train',oof,'pred_'),('validation',val,'pred_selected_')]:
        y=targets.loc[targets.split.eq(period)].merge(pp,on='film_id',validate='one_to_one')
        check(len(y)==len(pp),'Prediction ID set mismatch')
        for t in cfg['target_names']:
            record=errors.loc[errors.split.eq(period)&errors.target.eq(t)]
            check(len(record)==1,'Absent target/split row')
            r=record.iloc[0]
            residual=y[prefix+t].to_numpy(float)-y[t].to_numpy(float)
            check(close(r.mae,np.mean(np.abs(residual))),f'MAE failed {t} {period}')
            check(close(r.rmse,np.sqrt(np.mean(residual**2))),f'RMSE failed {t} {period}')
            check(close(r.bias_pred_minus_actual,np.mean(residual)),f'Bias failed {t} {period}')
            check(close(r.actual_sd,np.std(y[t].to_numpy(float))),f'Actual SD failed {t} {period}')
        ga=y[prefix+'audience_score'].to_numpy(float)-y.audience_score.to_numpy(float)
        gc=y[prefix+'critic_score'].to_numpy(float)-y.critic_score.to_numpy(float)
        d=decomp.loc[decomp.split.eq(period)].iloc[0]
        check(close(d.critic_mse,np.mean(gc**2)),'Critic MSE mismatch')
        check(close(d.audience_mse,np.mean(ga**2)),'Audience MSE mismatch')
        check(close(d.twice_mean_error_product,2*np.mean(ga*gc)),'Error covariance mismatch')
        derived=y[prefix+'audience_score'].to_numpy(float)-y[prefix+'critic_score'].to_numpy(float)
        true=y.signed_gap_audience_minus_critic.to_numpy(float)
        check(close(d.derived_signed_gap_mse,np.mean((derived-true)**2)),'Signed gap error identity failed')
        check(close(d.identity_mse_a_plus_mse_c_minus_2product,d.derived_signed_gap_mse),'Decomposition identity failed')
        for t in cfg['target_names']:
            ss=shift.loc[shift.target.eq(t)].iloc[0]
            tv=targets.loc[targets.split.eq('train'),t].to_numpy(float)
            vv=targets.loc[targets.split.eq('validation'),t].to_numpy(float)
            check(close(ss.train_mean,tv.mean()) and close(ss.validation_mean,vv.mean()),'Target means differ')
        check(int(txt.loc[txt.split.eq(period),'n_films'].iloc[0])==len(y),'Text coverage split count mismatch')
    check((txt.zero_vector_films>=txt.missing_count).all(),'Zero-vector rate lower than empty text count')
    check(txt.vocabulary_size_fit_on_training_only.eq(25000).all(),'Vocabulary does not match frozen v04')
    check(txt.char_ngram_occurrence_coverage.between(0,1).all(),'Invalid char ngram coverage')
    check(set(gap.target)=={'signed_gap_audience_minus_critic','absolute_gap'},'Invalid gap-group outcomes')
    check(set(lengths.target)==expected,'Invalid length-group outcomes')
    for sp in ('train','validation'):
        for t in expected:
            check(int(lengths.loc[lengths.split.eq(sp)&lengths.target.eq(t),'n'].sum())==cfg['split_n'][sp],f'Length bands fail {sp} {t}')
        for t in ('signed_gap_audience_minus_critic','absolute_gap'):
            check(int(gap.loc[gap.split.eq(sp)&gap.target.eq(t),'n'].sum())==cfg['split_n'][sp],f'Gap bins fail {sp} {t}')
    check(report['analysis_counts']['target_shift_rows']==len(shift) and report['analysis_counts']['error_summary_rows']==len(errors),'Result counts differ')
    outres={
       'status':'PASS_V05_TFIDF_DIAGNOSTICS_VERIFY',
       'film_population':13180,'train_oof_films':9002,'validation_films':2297,
       'final_test_unscored':1881,'four_targets_verified':True,
       'output_hashes_verified':len(RESULTS), 'prior_phase_artifacts_unchanged':True,
       'historically_prerelease_certified':False,
    }
    print(json.dumps(outres,indent=2))
    return outres

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.')
    try:verify(Path(p.parse_args().root).resolve())
    except Exception as e:
        print(f'HOLD_V05_TFIDF_DIAGNOSTICS_VERIFY: {type(e).__name__}: {e}',file=sys.stderr)
        raise SystemExit(1)
if __name__=='__main__':main()
