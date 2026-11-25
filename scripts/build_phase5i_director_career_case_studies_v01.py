from __future__ import annotations
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5i import *
from dmc_thesis.reproducibility import sha256_file, verify_output_hash_manifest, write_csv_deterministic, write_json_deterministic, write_output_hash_manifest


def _read(path:Path)->pd.DataFrame:
    n=path.name.lower()
    if n.endswith('.csv') or n.endswith('.csv.gz'): return pd.read_csv(path,low_memory=False)
    if n.endswith('.parquet'): return pd.read_parquet(path)
    raise ValueError(f'Unsupported Phase 5I table: {path}')


def _assert_pinned(path:Path, manifest:Path)->None:
    payload=json.loads(manifest.read_text(encoding='utf-8'))
    rel=path.resolve().relative_to(ROOT.resolve()).as_posix()
    records={str(r['path']):r for r in payload.get('files',[])}
    if rel not in records: raise ValueError(f'Phase 5I input {rel} is not pinned by {manifest.relative_to(ROOT)}')
    r=records[rel]; h=sha256_file(path); b=path.stat().st_size
    if h!=r['sha256'] or b!=r['bytes']: raise ValueError(f'Phase 5I input integrity mismatch for {rel}')


def _save_small_multiples(traj:pd.DataFrame,path:Path)->None:
    fig,axes=plt.subplots(7,3,figsize=(15,23),sharey=True); axes=axes.ravel()
    for ax,(case,g) in zip(axes,traj.groupby('case_study',sort=False)):
        ax.plot(g.career_film_index,g.critic_score,marker='o',alpha=.45,label='Critic')
        ax.plot(g.career_film_index,g.audience_score,marker='o',alpha=.45,label='Audience')
        ax.plot(g.career_film_index,g.rolling5_critic_score_median,linewidth=2)
        ax.plot(g.career_film_index,g.rolling5_audience_score_median,linewidth=2)
        ax.set_title(case,fontsize=9); ax.set_ylim(0,100); ax.grid(alpha=.15)
    for ax in axes[len(traj.case_study.unique()):]: ax.axis('off')
    axes[0].legend(fontsize=7); fig.suptitle('Director career reception trajectories',y=.995); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_stage(summary:pd.DataFrame,path:Path)->None:
    d=summary.copy(); cases=list(dict.fromkeys(d.case_study)); x=np.arange(len(cases)); width=.26
    fig,ax=plt.subplots(figsize=(14,7))
    for i,stage in enumerate(['early','middle','late']):
        g=d[d.career_stage.eq(stage)].set_index('case_study').reindex(cases)
        ax.bar(x+(i-1)*width,g.critic_median,width,label=f'Critic {stage}',alpha=.65)
    ax.set_xticks(x,cases,rotation=65,ha='right'); ax.set_ylim(0,100); ax.set_ylabel('Median critic score'); ax.set_title('Early / middle / late film reception by director'); ax.legend(fontsize=7,ncol=3); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_change(summary:pd.DataFrame,path:Path,col:str,title:str)->None:
    d=summary[summary.three_stage_comparison_supported].sort_values(col,kind='stable'); fig,ax=plt.subplots(figsize=(10,8)); y=np.arange(len(d)); ax.barh(y,d[col]); ax.axvline(0,ls='--',lw=1); ax.set_yticks(y,d.case_study); ax.set_xlabel('Late median minus early median'); ax.set_title(title); ax.grid(axis='x',alpha=.15); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_plane(summary:pd.DataFrame,path:Path)->None:
    fig,ax=plt.subplots(figsize=(9,8)); ax.scatter(summary.critic_median,summary.audience_median,s=np.maximum(summary.film_count,5)*7,alpha=.65); ax.plot([0,100],[0,100],ls='--',lw=1)
    for r in summary.itertuples(): ax.annotate(r.case_study,(r.critic_median,r.audience_median),fontsize=7,xytext=(3,3),textcoords='offset points')
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Career median critic score',ylabel='Career median audience score',title='Director career reception plane'); ax.grid(alpha=.15); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_gap_traj(traj:pd.DataFrame,path:Path)->None:
    fig,axes=plt.subplots(7,3,figsize=(15,23),sharey=True); axes=axes.ravel()
    for ax,(case,g) in zip(axes,traj.groupby('case_study',sort=False)):
        ax.axhline(0,ls='--',lw=.8); ax.plot(g.relative_career_position,g.score_gap,marker='o',alpha=.45); ax.plot(g.relative_career_position,g.rolling5_score_gap_median,lw=2); ax.set_title(case,fontsize=9); ax.grid(alpha=.15)
    for ax in axes[len(traj.case_study.unique()):]: ax.axis('off')
    fig.suptitle('Audience-minus-critic gap across director careers',y=.995); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_rho(summary:pd.DataFrame,path:Path)->None:
    d=summary.sort_values('rho_career_gap',kind='stable'); fig,ax=plt.subplots(figsize=(10,8)); y=np.arange(len(d)); ax.barh(y,d.rho_career_gap); ax.axvline(0,ls='--',lw=1); ax.set_yticks(y,d.case_study); ax.set_xlabel('Spearman rho: career position vs audience-minus-critic gap'); ax.set_title('Direction of disagreement across director careers'); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def main()->None:
    cfg=yaml.safe_load((ROOT/'config/project.yaml').read_text(encoding='utf-8'))
    c=cfg['phase5i']['tier4_director_career_case_studies_v01']
    verify_output_hash_manifest(ROOT/c['phase5h_output_hash_manifest'],relative_to=ROOT)
    bridge=ROOT/c['input_entity_film_bridge']; meta=ROOT/c['input_metadata_backbone']; out=ROOT/c['input_outcomes']
    for p,m in [(bridge,ROOT/c['phase5er_output_hash_manifest']),(meta,ROOT/c['phase1a_output_hash_manifest']),(out,ROOT/c['phase1c_output_hash_manifest'])]:
        if not p.is_file(): raise FileNotFoundError(p)
        _assert_pinned(p,m)
    traj,identity,audit=build_director_trajectory_v01(_read(bridge),_read(meta),_read(out),expected_film_rows=int(c['expected_film_rows']))
    stage=career_stage_summary_v01(traj); summary=director_career_summary_v01(traj)
    rd=ROOT/c['outputs']['report_dir']; fd=ROOT/c['outputs']['figures_dir']; rd.mkdir(parents=True,exist_ok=True); fd.mkdir(parents=True,exist_ok=True); outputs=[]
    for df,name in [(identity,'phase5i_v01_identity_registry_audit.csv'),(traj,'phase5i_v01_director_film_trajectories.csv'),(stage,'phase5i_v01_career_stage_summary.csv'),(summary,'phase5i_v01_director_career_summary.csv')]:
        p=rd/name; write_csv_deterministic(df,p); outputs.append(p)
    specs=[
      ('phase5i_fig01_all_director_trajectories','All director critic/audience trajectories',fd/'phase5i_fig01_all_director_trajectories.png',lambda p:_save_small_multiples(traj,p)),
      ('phase5i_fig02_stage_reception','Early/middle/late critic reception',fd/'phase5i_fig02_stage_reception.png',lambda p:_save_stage(stage,p)),
      ('phase5i_fig03_critic_change','Early-to-late critic change',fd/'phase5i_fig03_critic_change.png',lambda p:_save_change(summary,p,'early_to_late_critic_median_change','Early-to-late critic reception change')),
      ('phase5i_fig04_audience_change','Early-to-late audience change',fd/'phase5i_fig04_audience_change.png',lambda p:_save_change(summary,p,'early_to_late_audience_median_change','Early-to-late audience reception change')),
      ('phase5i_fig05_reception_plane','Director reception plane',fd/'phase5i_fig05_reception_plane.png',lambda p:_save_plane(summary,p)),
      ('phase5i_fig06_gap_trajectories','Director gap trajectories',fd/'phase5i_fig06_gap_trajectories.png',lambda p:_save_gap_traj(traj,p)),
      ('phase5i_fig07_gap_rho','Career-position gap correlations',fd/'phase5i_fig07_gap_rho.png',lambda p:_save_rho(summary,p)),
    ]
    reg=[]
    for fid,desc,p,fn in specs: fn(p); outputs.append(p); reg.append({'figure_id':fid,'description':desc,'path':p.relative_to(ROOT).as_posix()})
    fr=rd/'phase5i_v01_figure_registry.csv'; write_csv_deterministic(pd.DataFrame(reg),fr); outputs.append(fr)
    protocol={'version':PHASE5I_V01_VERSION,'case_studies':21,'underlying_director_identities':22,'coen_policy':'union_Joel_and_Ethan_directing_credits_then_deduplicate_by_film_id','career_stage_definition':'ordered_directing_films_split_into_approximately_equal_thirds','min_films_per_stage_for_emphasized_stage_comparison':MIN_STAGE_FILMS,'rolling_window_films':ROLLING_WINDOW,'film_scores_interpreted_as_directing_quality':False,'new_estimator_fits':0,'new_model_selection':False,'causal_claim_allowed':False}
    compliance={'all_frozen_director_identities_resolved':audit.resolved_identities==22,'coen_joint_films_double_counted':False,'model_v1_modified':False,'model_v2_modified':False,'phase5_model_development_reopened':False,'phase6_work_modified':False,'causal_interpretation_allowed':False}
    summ={'version':PHASE5I_V01_VERSION,'case_studies':audit.case_studies,'underlying_director_identities':audit.underlying_identities,'resolved_director_identities':audit.resolved_identities,'director_film_trajectory_rows':audit.trajectory_rows,'three_stage_supported_cases':int(summary.three_stage_comparison_supported.sum()),'figures':len(reg),'estimator_model_fits_performed':0}
    for payload,name in [(protocol,'phase5i_v01_analysis_protocol.json'),(compliance,'phase5i_v01_design_compliance.json'),(summ,'phase5i_v01_summary.json')]: p=rd/name; write_json_deterministic(payload,p); outputs.append(p)
    complete=rd/'phase5i_reports_complete.txt'; complete.write_text('\n'.join(['PASS — Phase 5I v0.1 Tier 4 director career-trajectory case studies complete.',f'Frozen director case studies: {audit.case_studies}',f'Underlying director identities resolved: {audit.resolved_identities}/{audit.underlying_identities}',f'Director-film trajectory rows: {audit.trajectory_rows}',f'Three-stage supported case studies: {int(summary.three_stage_comparison_supported.sum())}/{audit.case_studies}',f'Figures: {len(reg)}','Coen Brothers joint directing credits double-counted: NO','Film reception treated as intrinsic directing quality: NO','Estimator model fits performed: 0','Model V1/V2 modified: NO','Phase 5 model development reopened: NO','Causal interpretation allowed: NO'])+'\n',encoding='utf-8'); outputs.append(complete)
    write_output_hash_manifest(outputs,rd/'phase5i_v01_output_hashes.json',relative_to=ROOT)
    print(complete.read_text(),end='')
if __name__=='__main__': main()
