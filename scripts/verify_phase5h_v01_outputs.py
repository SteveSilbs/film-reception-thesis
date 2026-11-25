from __future__ import annotations
import json,sys
from pathlib import Path
import pandas as pd, yaml
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'src') not in sys.path: sys.path.insert(0,str(ROOT/'src'))
from dmc_thesis.phase5h import EXPECTED_FILM_ROWS,RUNTIME_BANDS
from dmc_thesis.reproducibility import verify_output_hash_manifest

def main():
    cfg=yaml.safe_load((ROOT/'config/project.yaml').read_text()); pcfg=cfg['phase5h']['tier3_runtime_reception_signal_hunt_v01']; rd=ROOT/pcfg['outputs']['report_dir']; verify_output_hash_manifest(rd/'phase5h_v01_output_hashes.json',relative_to=ROOT)
    cov=pd.read_csv(rd/'phase5h_v01_runtime_coverage_provenance.csv'); bands=pd.read_csv(rd/'phase5h_v01_runtime_band_reception.csv'); bd=pd.read_csv(rd/'phase5h_v01_runtime_band_decade_reception.csv'); corr=pd.read_csv(rd/'phase5h_v01_runtime_score_correlations.csv'); q=pd.read_csv(rd/'phase5h_v01_within_decade_runtime_quartile_reception.csv'); gr=pd.read_csv(rd/'phase5h_v01_genre_runtime_correlations.csv'); figs=pd.read_csv(rd/'phase5h_v01_figure_registry.csv'); summary=json.loads((rd/'phase5h_v01_summary.json').read_text()); comp=json.loads((rd/'phase5h_v01_design_compliance.json').read_text()); prot=json.loads((rd/'phase5h_v01_analysis_protocol.json').read_text())
    expected=int(pcfg.get('expected_film_rows',EXPECTED_FILM_ROWS));
    if int(cov.all_films.sum())!=expected: raise ValueError('Phase 5H coverage does not reconstruct universe')
    if set(bands.runtime_band.astype(str))!={x[0] for x in RUNTIME_BANDS}: raise ValueError('Phase 5H runtime bands differ from frozen scope')
    if len(bd)!=len(cov)*len(RUNTIME_BANDS): raise ValueError('Phase 5H band × decade grid incomplete')
    if set(corr.outcome)!={'critic_score','audience_score','score_gap'}: raise ValueError('Phase 5H correlation outcomes incomplete')
    if len(figs)!=7 or figs.may_influence_model_selection.astype(bool).any() or figs.causal_interpretation_allowed.astype(bool).any(): raise ValueError('Phase 5H figure registry violates boundaries')
    if (gr.n < int(pcfg['genre_stratification']['min_runtime_complete_films'])).any(): raise ValueError('Phase 5H genre support threshold violated')
    for k in ['phase5g_output_hashes_verified','phase1a_metadata_input_hash_verified','phase1c_outcome_input_hash_verified','canonical_film_universe_preserved','runtime_missingness_not_imputed','fixed_runtime_bands_used','within_decade_quartiles_used','genre_min_support_enforced']:
        if not bool(comp.get(k)): raise ValueError(f'Phase 5H compliance missing safeguard: {k}')
    if bool(comp.get('model_v2_modified')) or bool(comp.get('phase5_model_development_reopened')) or bool(comp.get('causal_claim_allowed')): raise ValueError('Phase 5H model/descriptive boundary violated')
    if int(summary.get('film_rows',-1))!=expected or int(summary.get('estimator_model_fits_performed',-1))!=0: raise ValueError('Phase 5H summary boundary violated')
    if int(prot.get('new_estimator_fits',-1))!=0 or bool(prot.get('new_model_selection')) or bool(prot.get('causal_claim_allowed')): raise ValueError('Phase 5H protocol boundary violated')
    print('PASS — all Phase 5H v0.1 runtime-coverage, runtime-band, temporal-stratification, genre-support, hash, and no-model-reopening guardrails verified.')
if __name__=='__main__': main()
