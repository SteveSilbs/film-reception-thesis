from __future__ import annotations
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5j import *
from dmc_thesis.reproducibility import sha256_file, verify_output_hash_manifest, write_csv_deterministic, write_json_deterministic, write_output_hash_manifest


def _read(path:Path)->pd.DataFrame:
    n=path.name.lower()
    if n.endswith('.csv') or n.endswith('.csv.gz'): return pd.read_csv(path,low_memory=False)
    if n.endswith('.parquet'): return pd.read_parquet(path)
    raise ValueError(f'Unsupported Phase 5J table: {path}')


def _assert_pinned(path:Path, manifest:Path)->None:
    payload=json.loads(manifest.read_text(encoding='utf-8'))
    rel=path.resolve().relative_to(ROOT.resolve()).as_posix()
    records={str(r['path']):r for r in payload.get('files',[])}
    if rel not in records: raise ValueError(f'Phase 5J input {rel} is not pinned by {manifest.relative_to(ROOT)}')
    r=records[rel]; h=sha256_file(path); b=path.stat().st_size
    if h!=r['sha256'] or b!=r['bytes']: raise ValueError(f'Phase 5J input integrity mismatch for {rel}')


def _save_role_reception(rs:pd.DataFrame,path:Path)->None:
    cases=[x[0] for x in CASE_REGISTRY]; roles=['actor_only','director_only','actor_and_director']; x=np.arange(len(cases)); w=.26
    fig,ax=plt.subplots(figsize=(15,8))
    for i,role in enumerate(roles):
        g=rs[rs.role_group.eq(role)].set_index('case_study').reindex(cases)
        ax.bar(x+(i-1)*w,g.critic_median,w,label=role)
    ax.set_xticks(x,cases,rotation=65,ha='right'); ax.set_ylim(0,100); ax.set_ylabel('Median critic score'); ax.set_title('Film reception by mutually exclusive role group'); ax.legend(fontsize=8); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_contrast(c:pd.DataFrame,path:Path,col:str,title:str)->None:
    d=c[c.pure_role_comparison_supported].sort_values(col,kind='stable'); fig,ax=plt.subplots(figsize=(9,5.5)); y=np.arange(len(d)); ax.barh(y,d[col]); ax.axvline(0,ls='--',lw=1); ax.set_yticks(y,d.case_study); ax.set_xlabel('Director-only median minus actor-only median'); ax.set_title(title); ax.grid(axis='x',alpha=.15); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_plane(rs:pd.DataFrame,path:Path)->None:
    fig,ax=plt.subplots(figsize=(10,9)); markers={'actor_only':'o','director_only':'s','actor_and_director':'^'}
    for role,m in markers.items():
        d=rs[rs.role_group.eq(role)]; ax.scatter(d.critic_median,d.audience_median,s=np.maximum(d.film_count,1)*8,alpha=.65,marker=m,label=role)
        for r in d.itertuples(): ax.annotate(r.case_study,(r.critic_median,r.audience_median),fontsize=6,xytext=(2,2),textcoords='offset points')
    ax.plot([0,100],[0,100],ls='--',lw=1); ax.set(xlim=(0,100),ylim=(0,100),xlabel='Median critic score',ylabel='Median audience score',title='Role-group reception plane'); ax.legend(fontsize=8); ax.grid(alpha=.15); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_prepost(ts:pd.DataFrame,path:Path)->None:
    d=ts[ts.transition_period.isin(['before','after'])].copy(); cases=[x[0] for x in CASE_REGISTRY]; x=np.arange(len(cases)); w=.36
    fig,ax=plt.subplots(figsize=(15,8))
    for i,p in enumerate(['before','after']):
        g=d[d.transition_period.eq(p)].set_index('case_study').reindex(cases); ax.bar(x+(i-.5)*w,g.critic_median,w,label=f'Actor-only {p}')
    ax.set_xticks(x,cases,rotation=65,ha='right'); ax.set_ylim(0,100); ax.set_ylabel('Median critic score'); ax.set_title('Actor-only film reception around first directing year'); ax.legend(); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def _save_gap_timeline(traj:pd.DataFrame,path:Path)->None:
    fig,axes=plt.subplots(5,3,figsize=(15,18),sharey=True); axes=axes.ravel()
    for ax,(case,g) in zip(axes,traj.groupby('case_study',sort=False)):
        ax.axhline(0,ls='--',lw=.8); ax.axvline(0,ls=':',lw=.8); ax.scatter(g.years_from_directing_onset,g.score_gap,s=24,alpha=.65); ax.set_title(case,fontsize=9); ax.grid(alpha=.15)
    for ax in axes[len(CASE_REGISTRY):]: ax.axis('off')
    fig.suptitle('Audience-minus-critic gap around first directing year',y=.995); fig.tight_layout(); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)


def main()->None:
    cfg=yaml.safe_load((ROOT/'config/project.yaml').read_text(encoding='utf-8'))
    c=cfg['phase5j']['tier5_actor_to_director_role_transition_v01']
    verify_output_hash_manifest(ROOT/c['phase5i_output_hash_manifest'],relative_to=ROOT)
    bridge=ROOT/c['input_entity_film_bridge']; meta=ROOT/c['input_metadata_backbone']; out=ROOT/c['input_outcomes']
    for p,m in [(bridge,ROOT/c['phase5er_output_hash_manifest']),(meta,ROOT/c['phase1a_output_hash_manifest']),(out,ROOT/c['phase1c_output_hash_manifest'])]:
        if not p.is_file(): raise FileNotFoundError(p)
        _assert_pinned(p,m)

    traj,identity,audit=build_person_role_trajectory_v01(_read(bridge),_read(meta),_read(out),expected_film_rows=int(c['expected_film_rows']))
    rs=role_group_summary_v01(traj); pure=pure_role_contrasts_v01(rs); ts=transition_period_summary_v01(traj); tc=transition_contrasts_v01(ts)
    expected_primary=int(c['expected_pure_role_supported_cases'])
    if audit.pure_role_supported_cases!=expected_primary:
        raise ValueError(f'Phase 5J expected {expected_primary} pure-role supported cases but found {audit.pure_role_supported_cases}')

    rd=ROOT/c['outputs']['report_dir']; fd=ROOT/c['outputs']['figures_dir']; rd.mkdir(parents=True,exist_ok=True); fd.mkdir(parents=True,exist_ok=True); outputs=[]
    tables=[
      (identity,'phase5j_v01_identity_registry_audit.csv'),
      (traj,'phase5j_v01_person_film_role_trajectories.csv'),
      (rs,'phase5j_v01_role_group_summary.csv'),
      (pure,'phase5j_v01_pure_role_contrasts.csv'),
      (ts,'phase5j_v01_transition_period_summary.csv'),
      (tc,'phase5j_v01_transition_contrasts.csv'),
    ]
    for df,name in tables:
        p=rd/name; write_csv_deterministic(df,p); outputs.append(p)

    specs=[
      ('phase5j_fig01_role_reception','Reception by mutually exclusive role group',fd/'phase5j_fig01_role_reception.png',lambda p:_save_role_reception(rs,p)),
      ('phase5j_fig02_critic_contrast','Actor-only to director-only critic contrast',fd/'phase5j_fig02_critic_contrast.png',lambda p:_save_contrast(pure,p,'director_minus_actor_critic_median','Actor-only vs director-only critic reception')),
      ('phase5j_fig03_audience_contrast','Actor-only to director-only audience contrast',fd/'phase5j_fig03_audience_contrast.png',lambda p:_save_contrast(pure,p,'director_minus_actor_audience_median','Actor-only vs director-only audience reception')),
      ('phase5j_fig04_gap_contrast','Actor-only to director-only gap contrast',fd/'phase5j_fig04_gap_contrast.png',lambda p:_save_contrast(pure,p,'director_minus_actor_gap_median','Actor-only vs director-only audience-minus-critic gap')),
      ('phase5j_fig05_role_reception_plane','Three-role critic/audience reception plane',fd/'phase5j_fig05_role_reception_plane.png',lambda p:_save_plane(rs,p)),
      ('phase5j_fig06_actor_only_prepost','Actor-only reception before/after directing onset',fd/'phase5j_fig06_actor_only_prepost.png',lambda p:_save_prepost(ts,p)),
      ('phase5j_fig07_transition_gap_timeline','Gap timeline around first directing year',fd/'phase5j_fig07_transition_gap_timeline.png',lambda p:_save_gap_timeline(traj,p)),
    ]
    reg=[]
    for fid,desc,p,fn in specs:
        fn(p); outputs.append(p); reg.append({'figure_id':fid,'description':desc,'path':p.relative_to(ROOT).as_posix()})
    fr=rd/'phase5j_v01_figure_registry.csv'; write_csv_deterministic(pd.DataFrame(reg),fr); outputs.append(fr)

    protocol={
      'version':PHASE5J_V01_VERSION,'case_studies':len(CASE_REGISTRY),'identity_policy':'frozen_exact_IMDb_ID_only',
      'role_groups':['actor_only','director_only','actor_and_director'],'role_groups_mutually_exclusive':True,
      'pure_role_min_films_each':MIN_PURE_ROLE_FILMS,'actor_only_prepost_min_films_each':MIN_TRANSITION_PERIOD_FILMS,
      'directing_onset_definition':'first_calendar_release_year_with_any_frozen_director_credit',
      'transition_year_actor_only_films_kept_separate':True,'film_scores_interpreted_as_acting_quality':False,
      'film_scores_interpreted_as_directing_quality':False,'new_estimator_fits':0,'new_model_selection':False,'causal_claim_allowed':False,
    }
    compliance={
      'all_frozen_identities_resolved':audit.resolved_identities==len(CASE_REGISTRY),'role_groups_mutually_exclusive':not traj.duplicated(['case_study','film_id']).any(),
      'unsupported_pure_role_contrasts_suppressed':bool(pure.loc[~pure.pure_role_comparison_supported,[c for c in pure if c.startswith('director_minus_actor_')]].isna().all().all()),
      'model_v1_modified':False,'model_v2_modified':False,'phase5_model_development_reopened':False,'phase6_work_modified':False,'causal_interpretation_allowed':False,
    }
    summ={
      'version':PHASE5J_V01_VERSION,'case_studies':audit.case_studies,'resolved_identities':audit.resolved_identities,'person_film_role_rows':audit.person_film_rows,
      'pure_actor_only_vs_director_only_supported_cases':audit.pure_role_supported_cases,'actor_only_prepost_supported_cases':audit.actor_only_prepost_supported_cases,
      'figures':len(reg),'estimator_model_fits_performed':0,
    }
    for payload,name in [(protocol,'phase5j_v01_analysis_protocol.json'),(compliance,'phase5j_v01_design_compliance.json'),(summ,'phase5j_v01_summary.json')]:
        p=rd/name; write_json_deterministic(payload,p); outputs.append(p)
    complete=rd/'phase5j_reports_complete.txt'
    complete.write_text('\n'.join([
      'PASS — Phase 5J v0.1 Tier 5 actor-to-director role-transition case studies complete.',
      f'Frozen case studies: {audit.case_studies}',f'Underlying identities resolved: {audit.resolved_identities}/{audit.case_studies}',
      f'Person-film role rows: {audit.person_film_rows}',f'Pure actor-only vs director-only supported cases: {audit.pure_role_supported_cases}/{audit.case_studies}',
      f'Actor-only pre/post directing-onset supported cases: {audit.actor_only_prepost_supported_cases}/{audit.case_studies}',f'Figures: {len(reg)}',
      'Role groups mutually exclusive: YES','Film reception treated as acting quality: NO','Film reception treated as directing quality: NO',
      'Estimator model fits performed: 0','Model V1/V2 modified: NO','Phase 5 model development reopened: NO','Causal interpretation allowed: NO',
    ])+'\n',encoding='utf-8'); outputs.append(complete)
    write_output_hash_manifest(outputs,rd/'phase5j_v01_output_hashes.json',relative_to=ROOT)
    print(complete.read_text(encoding='utf-8'),end='')

if __name__=='__main__': main()
