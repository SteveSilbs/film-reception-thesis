from __future__ import annotations
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5h import *
from dmc_thesis.reproducibility import sha256_file, verify_output_hash_manifest, write_csv_deterministic, write_json_deterministic, write_output_hash_manifest

def _read(p): return pd.read_csv(p,low_memory=False) if p.name.endswith(('.csv','.csv.gz')) else pd.read_parquet(p)
def _assert_pinned(path,manifest):
    payload=json.loads(manifest.read_text()); rel=path.resolve().relative_to(ROOT.resolve()).as_posix(); recs={r['path']:r for r in payload.get('files',[])}
    if rel not in recs: raise ValueError(f'Phase 5H input {rel} not pinned by manifest')
    r=recs[rel]
    if sha256_file(path)!=r['sha256'] or path.stat().st_size!=r['bytes']: raise ValueError(f'Phase 5H input integrity mismatch for {rel}')
def _save(fig,path): path.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)
def _figs(annual,decades,bands,banddec,corr,quart,genre,figdir):
    specs=[]
    fig,ax=plt.subplots(figsize=(10,6)); ax.plot(annual.release_year,annual.runtime_median,alpha=.35,label='Annual median'); ax.plot(annual.release_year,annual.trailing_5y_runtime_median,label='Trailing 5-year median'); ax.set(xlabel='Release year',ylabel='Runtime (minutes)',title='Runtime over time'); ax.legend(); ax.grid(alpha=.2); p=figdir/'phase5h_fig01_runtime_over_time.png'; _save(fig,p); specs.append(('phase5h_fig01_runtime_over_time','Runtime over time',p))
    fig,ax=plt.subplots(figsize=(9,5.5)); ax.plot(decades.release_decade,decades.runtime_median,marker='o'); ax.fill_between(decades.release_decade,decades.runtime_q25,decades.runtime_q75,alpha=.2); ax.set(xlabel='Release decade',ylabel='Runtime (minutes)',title='Runtime distribution by decade'); ax.grid(alpha=.2); p=figdir/'phase5h_fig02_runtime_by_decade.png'; _save(fig,p); specs.append(('phase5h_fig02_runtime_by_decade','Runtime distribution by decade',p))
    fig,ax=plt.subplots(figsize=(10,5.5)); x=np.arange(len(bands)); ax.plot(x,bands.critic_median,marker='o',label='Critic median'); ax.plot(x,bands.audience_median,marker='o',label='Audience median'); ax.set_xticks(x,bands.runtime_band,rotation=35); ax.set(ylabel='RT score',title='Reception by fixed runtime band'); ax.legend(); ax.grid(alpha=.2); p=figdir/'phase5h_fig03_runtime_band_reception.png'; _save(fig,p); specs.append(('phase5h_fig03_runtime_band_reception','Reception by runtime band',p))
    fig,ax=plt.subplots(figsize=(10,5.5)); ax.bar(x,bands.gap_median); ax.axhline(0,ls='--',lw=1); ax.set_xticks(x,bands.runtime_band,rotation=35); ax.set(ylabel='Median audience minus critic gap',title='Critic–audience gap by runtime band'); p=figdir/'phase5h_fig04_runtime_band_gap.png'; _save(fig,p); specs.append(('phase5h_fig04_runtime_band_gap','Gap by runtime band',p))
    c=corr[corr.scope.eq('decade') & corr.outcome.eq('score_gap')]; fig,ax=plt.subplots(figsize=(9,5.5)); ax.plot(c.release_decade,c.spearman_rho,marker='o'); ax.axhline(0,ls='--',lw=1); ax.set(xlabel='Release decade',ylabel='Spearman rho',title='Runtime–gap association by decade'); ax.grid(alpha=.2); p=figdir/'phase5h_fig05_runtime_gap_correlation_by_decade.png'; _save(fig,p); specs.append(('phase5h_fig05_runtime_gap_correlation_by_decade','Runtime-gap correlation by decade',p))
    q=quart.pivot(index='release_decade',columns='runtime_quartile',values='gap_median'); fig,ax=plt.subplots(figsize=(10,5.8));
    for col in q.columns: ax.plot(q.index,q[col],marker='o',label=col)
    ax.axhline(0,ls='--',lw=1); ax.set(xlabel='Release decade',ylabel='Median audience minus critic gap',title='Within-decade relative runtime quartiles'); ax.legend(fontsize=8); ax.grid(alpha=.2); p=figdir/'phase5h_fig06_within_decade_quartiles.png'; _save(fig,p); specs.append(('phase5h_fig06_within_decade_quartiles','Within-decade runtime quartiles',p))
    gd=genre.sort_values('rho_runtime_gap'); fig,ax=plt.subplots(figsize=(9, max(5,0.28*len(gd)))); y=np.arange(len(gd)); ax.barh(y,gd.rho_runtime_gap); ax.axvline(0,ls='--',lw=1); ax.set_yticks(y,gd.primary_genre); ax.set(xlabel='Spearman rho: runtime vs audience-minus-critic gap',title='Genre-stratified runtime–gap associations'); p=figdir/'phase5h_fig07_genre_runtime_gap.png'; _save(fig,p); specs.append(('phase5h_fig07_genre_runtime_gap','Genre runtime-gap associations',p))
    return pd.DataFrame([{'figure_id':i,'title':t,'path':p.relative_to(ROOT).as_posix(),'post_freeze_target_derived':True,'may_influence_model_selection':False,'causal_interpretation_allowed':False} for i,t,p in specs])

def main():
    cfg=yaml.safe_load((ROOT/'config/project.yaml').read_text()); pcfg=cfg['phase5h']['tier3_runtime_reception_signal_hunt_v01']
    verify_output_hash_manifest(ROOT/pcfg['phase5g_output_hash_manifest'],relative_to=ROOT)
    mp=ROOT/pcfg['input_metadata_backbone']; op=ROOT/pcfg['input_outcomes']; _assert_pinned(mp,ROOT/pcfg['phase1a_output_hash_manifest']); _assert_pinned(op,ROOT/pcfg['phase1c_output_hash_manifest'])
    frame,audit=build_phase5h_film_frame_v01(_read(mp),_read(op),expected_rows=int(pcfg['expected_film_rows']))
    cov=runtime_coverage_provenance_v01(frame); annual=annual_runtime_trends_v01(frame); decades=decade_runtime_trends_v01(frame); bands=runtime_band_reception_v01(frame); banddec=runtime_band_decade_reception_v01(frame); corr=runtime_score_correlations_v01(frame); quart=within_decade_runtime_quartile_reception_v01(frame); genre=genre_runtime_correlations_v01(frame,min_support=int(pcfg['genre_stratification']['min_runtime_complete_films']))
    rd=ROOT/pcfg['outputs']['report_dir']; fd=ROOT/pcfg['outputs']['figures_dir']; rd.mkdir(parents=True,exist_ok=True); fd.mkdir(parents=True,exist_ok=True); outputs=[]
    tables=[(cov,'phase5h_v01_runtime_coverage_provenance.csv'),(annual,'phase5h_v01_annual_runtime_trends.csv'),(decades,'phase5h_v01_decade_runtime_trends.csv'),(bands,'phase5h_v01_runtime_band_reception.csv'),(banddec,'phase5h_v01_runtime_band_decade_reception.csv'),(corr,'phase5h_v01_runtime_score_correlations.csv'),(quart,'phase5h_v01_within_decade_runtime_quartile_reception.csv'),(genre,'phase5h_v01_genre_runtime_correlations.csv')]
    for df,n in tables: p=rd/n; write_csv_deterministic(df,p); outputs.append(p)
    figs=_figs(annual,decades,bands,banddec,corr,quart,genre,fd); fp=rd/'phase5h_v01_figure_registry.csv'; write_csv_deterministic(figs,fp); outputs.append(fp); outputs.extend([ROOT/x for x in figs.path])
    protocol={'version':PHASE5H_V01_VERSION,'analysis_status':'post_model_v2_freeze_descriptive_runtime_signal_hunt','runtime_measure':'IMDb runtime when available, otherwise RT runtime','runtime_imputation':False,'fixed_runtime_bands':[x[0] for x in RUNTIME_BANDS],'within_decade_quartiles':True,'genre_min_support':int(pcfg['genre_stratification']['min_runtime_complete_films']),'new_estimator_fits':0,'new_model_selection':False,'causal_claim_allowed':False}
    compliance={'phase5g_output_hashes_verified':True,'phase1a_metadata_input_hash_verified':True,'phase1c_outcome_input_hash_verified':True,'canonical_film_universe_preserved':audit.film_rows==int(pcfg['expected_film_rows']),'runtime_missingness_not_imputed':True,'runtime_source_provenance_reported':True,'fixed_runtime_bands_used':True,'within_decade_quartiles_used':True,'genre_min_support_enforced':True,'model_v1_modified':False,'model_v2_modified':False,'phase5_model_development_reopened':False,'phase6_work_modified':False,'causal_claim_allowed':False}
    summary={'version':PHASE5H_V01_VERSION,'film_rows':audit.film_rows,'runtime_complete_rows':audit.runtime_complete_rows,'runtime_missing_rows':audit.runtime_missing_rows,'runtime_coverage':audit.runtime_coverage,'release_year_min':audit.min_year,'release_year_max':audit.max_year,'runtime_bands':len(bands),'band_decade_rows':len(banddec),'correlation_rows':len(corr),'quartile_rows':len(quart),'genre_correlation_rows':len(genre),'figures':len(figs),'estimator_model_fits_performed':0,'model_v1_modified':False,'model_v2_modified':False,'phase5_model_development_reopened':False,'next_stage':'review_real_phase5h_runtime_findings'}
    for payload,n in [(protocol,'phase5h_v01_analysis_protocol.json'),(compliance,'phase5h_v01_design_compliance.json'),(summary,'phase5h_v01_summary.json')]: p=rd/n; write_json_deterministic(payload,p); outputs.append(p)
    complete=rd/'phase5h_reports_complete.txt'; complete.write_text('\n'.join([f'PASS — Phase 5H v0.1 Tier 3 runtime × reception × time signal hunt complete.',f'Canonical frozen film universe preserved: {audit.film_rows:,}',f'Runtime-complete films: {audit.runtime_complete_rows:,} ({audit.runtime_coverage:.1%})',f'Runtime-missing films retained in universe but excluded from runtime calculations: {audit.runtime_missing_rows:,}',f'Fixed runtime bands: {len(bands)}',f'Runtime-band × decade rows: {len(banddec)}',f'Runtime/reception correlation rows: {len(corr)}',f'Within-decade runtime-quartile rows: {len(quart)}',f'Genre runtime-correlation rows (min support {pcfg["genre_stratification"]["min_runtime_complete_films"]}): {len(genre)}',f'Figures: {len(figs)}','Runtime imputation performed: NO','Estimator model fits performed: 0','Model V1/V2 modified: NO','Phase 5 model development reopened: NO','Causal interpretation allowed: NO'])+'\n',encoding='utf-8'); outputs.append(complete)
    manifest=rd/'phase5h_v01_output_hashes.json'; write_output_hash_manifest(outputs,manifest,relative_to=ROOT)
    print(complete.read_text(),end='')
if __name__=='__main__': main()
