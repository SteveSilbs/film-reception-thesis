from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd, yaml
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5i import CASE_REGISTRY, ID_TO_CASE, MIN_STAGE_FILMS
from dmc_thesis.reproducibility import verify_output_hash_manifest

def main():
 c=yaml.safe_load((ROOT/'config/project.yaml').read_text(encoding='utf-8'))['phase5i']['tier4_director_career_case_studies_v01']; rd=ROOT/c['outputs']['report_dir']
 verify_output_hash_manifest(rd/'phase5i_v01_output_hashes.json',relative_to=ROOT)
 ident=pd.read_csv(rd/'phase5i_v01_identity_registry_audit.csv'); traj=pd.read_csv(rd/'phase5i_v01_director_film_trajectories.csv'); stage=pd.read_csv(rd/'phase5i_v01_career_stage_summary.csv'); summ=pd.read_csv(rd/'phase5i_v01_director_career_summary.csv')
 summary=json.loads((rd/'phase5i_v01_summary.json').read_text()); comp=json.loads((rd/'phase5i_v01_design_compliance.json').read_text()); protocol=json.loads((rd/'phase5i_v01_analysis_protocol.json').read_text())
 if ident.case_study.nunique()!=21 or ident.entity_id.nunique()!=22 or not ident.identity_resolved.astype(bool).all(): raise ValueError('Phase 5I frozen identity registry failed')
 if summ.case_study.nunique()!=21 or traj.case_study.nunique()!=21: raise ValueError('Phase 5I case-study coverage failed')
 co=traj[traj.case_study.eq('Coen Brothers')];
 if co.film_id.duplicated().any(): raise ValueError('Phase 5I Coen case double-counts film IDs')
 if not ((traj.audience_score-traj.critic_score-traj.score_gap).abs()<1e-9).all(): raise ValueError('Phase 5I score-gap consistency failed')
 for case,g in traj.groupby('case_study'):
  if list(g.sort_values('career_film_index').career_film_index)!=list(range(1,len(g)+1)): raise ValueError(f'Phase 5I career index invalid for {case}')
  supported=bool(g.three_stage_comparison_supported.iloc[0]); counts=g.career_stage.value_counts(); expected=all(int(counts.get(s,0))>=MIN_STAGE_FILMS for s in ['early','middle','late'])
  if supported!=expected: raise ValueError(f'Phase 5I stage support flag invalid for {case}')
 if int(summary.get('case_studies',-1))!=21 or int(summary.get('resolved_director_identities',-1))!=22 or int(summary.get('estimator_model_fits_performed',-1))!=0: raise ValueError('Phase 5I summary boundary failed')
 if not comp.get('all_frozen_director_identities_resolved') or comp.get('coen_joint_films_double_counted') or comp.get('model_v1_modified') or comp.get('model_v2_modified') or comp.get('phase5_model_development_reopened') or comp.get('causal_interpretation_allowed'): raise ValueError('Phase 5I compliance boundary failed')
 if protocol.get('film_scores_interpreted_as_directing_quality') or int(protocol.get('new_estimator_fits',-1))!=0 or protocol.get('new_model_selection') or protocol.get('causal_claim_allowed'): raise ValueError('Phase 5I protocol boundary failed')
 print('PASS — all Phase 5I v0.1 director-identity, Coen-deduplication, career-stage, trajectory, hash, and no-model-reopening guardrails verified.')
if __name__=='__main__': main()
