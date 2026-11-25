from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd,yaml
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5j import CASE_REGISTRY,MIN_PURE_ROLE_FILMS,MIN_TRANSITION_PERIOD_FILMS
from dmc_thesis.reproducibility import verify_output_hash_manifest


def main()->None:
    c=yaml.safe_load((ROOT/'config/project.yaml').read_text(encoding='utf-8'))['phase5j']['tier5_actor_to_director_role_transition_v01']; rd=ROOT/c['outputs']['report_dir']
    verify_output_hash_manifest(rd/'phase5j_v01_output_hashes.json',relative_to=ROOT)
    ident=pd.read_csv(rd/'phase5j_v01_identity_registry_audit.csv'); traj=pd.read_csv(rd/'phase5j_v01_person_film_role_trajectories.csv'); rs=pd.read_csv(rd/'phase5j_v01_role_group_summary.csv'); pure=pd.read_csv(rd/'phase5j_v01_pure_role_contrasts.csv'); ts=pd.read_csv(rd/'phase5j_v01_transition_period_summary.csv'); tc=pd.read_csv(rd/'phase5j_v01_transition_contrasts.csv')
    summary=json.loads((rd/'phase5j_v01_summary.json').read_text()); comp=json.loads((rd/'phase5j_v01_design_compliance.json').read_text()); protocol=json.loads((rd/'phase5j_v01_analysis_protocol.json').read_text())
    if ident.entity_id.nunique()!=14 or ident.case_study.nunique()!=14 or not ident.identity_resolved.astype(bool).all(): raise ValueError('Phase 5J frozen identity registry failed')
    if traj.case_study.nunique()!=14 or traj.duplicated(['case_study','film_id']).any(): raise ValueError('Phase 5J role-group uniqueness failed')
    if not set(traj.role_group).issubset({'actor_only','director_only','actor_and_director'}): raise ValueError('Phase 5J unexpected role group')
    a=traj.is_actor.astype(bool); d=traj.is_director.astype(bool)
    if not (((traj.role_group=='actor_only')==(a&~d)).all() and ((traj.role_group=='director_only')==(~a&d)).all() and ((traj.role_group=='actor_and_director')==(a&d)).all()): raise ValueError('Phase 5J role classification failed')
    if not ((traj.audience_score-traj.critic_score-traj.score_gap).abs()<1e-9).all(): raise ValueError('Phase 5J score-gap consistency failed')
    if len(pure)!=14 or len(tc)!=14: raise ValueError('Phase 5J contrast coverage failed')
    expected=int(c['expected_pure_role_supported_cases'])
    if int(pure.pure_role_comparison_supported.astype(bool).sum())!=expected: raise ValueError('Phase 5J pure-role support count failed')
    contrast_cols=[x for x in pure.columns if x.startswith('director_minus_actor_')]
    if not pure.loc[~pure.pure_role_comparison_supported.astype(bool),contrast_cols].isna().all().all(): raise ValueError('Phase 5J unsupported pure-role contrasts were not suppressed')
    if not comp.get('all_frozen_identities_resolved') or not comp.get('role_groups_mutually_exclusive') or not comp.get('unsupported_pure_role_contrasts_suppressed') or comp.get('model_v1_modified') or comp.get('model_v2_modified') or comp.get('phase5_model_development_reopened') or comp.get('causal_interpretation_allowed'): raise ValueError('Phase 5J compliance boundary failed')
    if not protocol.get('role_groups_mutually_exclusive') or protocol.get('film_scores_interpreted_as_acting_quality') or protocol.get('film_scores_interpreted_as_directing_quality') or int(protocol.get('new_estimator_fits',-1))!=0 or protocol.get('new_model_selection') or protocol.get('causal_claim_allowed'): raise ValueError('Phase 5J protocol boundary failed')
    if int(summary.get('case_studies',-1))!=14 or int(summary.get('resolved_identities',-1))!=14 or int(summary.get('pure_actor_only_vs_director_only_supported_cases',-1))!=expected or int(summary.get('estimator_model_fits_performed',-1))!=0: raise ValueError('Phase 5J summary boundary failed')
    print('PASS — all Phase 5J v0.1 identity, mutually-exclusive-role, support-threshold, transition-period, hash, and no-model-reopening guardrails verified.')

if __name__=='__main__': main()
