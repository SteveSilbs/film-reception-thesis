#!/usr/bin/env python3
"""DMC Chapter 3.3: read-only reuse and 4-target reconciliation of the existing Phase 5L person-film-role panel.

Does not fit new models, infer first professional debut, or change any legacy outputs.
Passes only with exact/verified canonical score parity and film-key linkage.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

SHA='d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2'
MASTER_CANDIDATES=['film_id','rt_film_id','imdb_id','imdb_title_id','tconst','effective_imdb_id','resolved_imdb_id','canonical_imdb_id']
ROLES={'actor','director','writer'}
LEGACY=['phase5l_v01_person_film_age_bridge.csv.gz','phase5l_v01_creator_support.csv.gz',
        'phase5l_v02_person_film_age_reception_bridge.csv.gz','phase5l_v02_outcome_join_audit.json',
        'phase5l_v02_analysis_protocol.json','phase5l_v02_design_compliance.json',
        'phase5l_v03_reports_complete.txt','phase5l_v04_reports_complete.txt',
        'phase5l_v05_reports_complete.txt','phase5l_v06_reports_complete.txt']

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as fh:
        for x in iter(lambda:fh.read(1024*1024),b''): h.update(x)
    return h.hexdigest()

def load(p):
    s=''.join(p.suffixes).lower()
    if s.endswith('.parquet'):return pd.read_parquet(p)
    if s.endswith('.csv') or s.endswith('.csv.gz'):return pd.read_csv(p,low_memory=False)
    raise ValueError('Expected CSV, .csv.gz, or Parquet: '+str(p))

def norm(s):return s.astype('string').str.strip().fillna('')

def validate(master,bridge,overlap_threshold=.75):
    for c in ['film_id','critic_score','audience_score','release_year']:
        if c not in master:raise ValueError('Canonical master missing '+c)
    if master.film_id.isna().any() or master.film_id.duplicated().any():raise ValueError('Master film_id not unique/non-null')
    required=['film_key','person_id','role','age_at_release','release_year','critic_score','audience_score']
    missing=[c for c in required if c not in bridge]
    if missing:raise ValueError('Legacy v02 bridge missing columns: '+repr(missing))
    b=bridge.copy()
    b['film_key']=norm(b['film_key']);b['person_id']=norm(b['person_id']);b['role']=norm(b['role']).str.lower()
    if b[['film_key','person_id','role']].eq('').any().any(): raise ValueError('Blank legacy identity or role')
    if not set(b.role.unique()).issubset(ROLES):raise ValueError('Unrecognized legacy creator role')
    if b.duplicated(['person_id','film_key','role']).any():raise ValueError('Legacy duplicate person-film-role')
    # Same source film key may appear many times (multiple people), but must have identical outcomes.
    u=b[['film_key','critic_score','audience_score','release_year']].copy()
    for c in ('critic_score','audience_score','release_year'):u[c]=pd.to_numeric(u[c],errors='coerce')
    for c in ('critic_score','audience_score','release_year'):
        if (u.groupby('film_key')[c].nunique(dropna=True)>1).any():raise ValueError('Conflicting legacy '+c+' within film_key')
    u=u.drop_duplicates('film_key')
    ck=set(u.film_key)
    audits=[];matches=[]
    for c in MASTER_CANDIDATES:
        if c not in master:continue
        x=master[[c,'critic_score','audience_score','release_year']].copy()
        x['key']=norm(x[c]);x=x[x.key.ne('')]
        if x.key.duplicated().any():
            audits.append(dict(master_key=c,unique=False,key_overlap=0,bridge_coverage=0,score_mismatches=-1,comparable_films=0,note='NON_UNIQUE_CANONICAL_KEY'))
            continue
        merged=u.merge(x[['key','critic_score','audience_score','release_year']],left_on='film_key',right_on='key',suffixes=('_legacy','_master'),how='inner',validate='one_to_one')
        n=len(merged);cov=n/len(u) if len(u) else 0
        comparable=np.ones(n,dtype=bool)
        mismatches=0
        for t in ['critic_score','audience_score']:
            a=merged[t+'_legacy'].to_numpy(dtype=float);z=merged[t+'_master'].to_numpy(dtype=float)
            mask=np.isfinite(a)&np.isfinite(z)
            comparable &= mask
            mismatches+=int(np.sum(mask & ~np.isclose(a,z,rtol=0,atol=1e-6)))
        ncomp=int(comparable.sum())
        yr=merged[['release_year_legacy','release_year_master']].dropna()
        year_mis=int((yr.release_year_legacy!=yr.release_year_master).sum())
        audits.append(dict(master_key=c,unique=True,key_overlap=n,bridge_coverage=cov,score_mismatches=mismatches,comparable_films=ncomp,release_year_mismatches=year_mis,note='CANDIDATE'))
        matches.append((c,merged,cov,mismatches,ncomp,year_mis))
    # We refuse guessing; must have sufficient film-key overlap and exact score parity.
    eligible=[x for x in matches if x[2]>=overlap_threshold and x[3]==0 and x[4]>=max(1,int(.90*x[1].shape[0]))]
    if not eligible:
        return pd.DataFrame(audits),None,None, {'status':'STOP_KEY_OR_SCORE_PARITY_UNVERIFIED','reason':'No unique key reached overlap threshold with zero score mismatches and >=90% scored matched films.','unique_bridge_films':len(u)}
    eligible.sort(key=lambda v:(v[2],v[4]),reverse=True)
    selected=eligible[0]
    if len(eligible)>1 and eligible[1][2]==selected[2] and eligible[1][4]==selected[4] and not eligible[1][1]['key'].equals(selected[1]['key']):
        return pd.DataFrame(audits),None,None,{'status':'STOP_AMBIGUOUS_KEY','reason':'Two equally strong but different crosswalks: review them explicitly','unique_bridge_films':len(u)}
    chosen=selected[0];x=master[[chosen,'film_id','release_year','critic_score','audience_score']].copy();x['join_key']=norm(x[chosen]);x=x[x.join_key.ne('')]
    x=x.rename(columns={'film_id':'canonical_film_id','release_year':'canonical_release_year','critic_score':'canonical_critic_score','audience_score':'canonical_audience_score'})
    out=b.merge(x[['join_key','canonical_film_id','canonical_release_year','canonical_critic_score','canonical_audience_score']],left_on='film_key',right_on='join_key',how='inner',validate='many_to_one')
    # Individual rows should never override frozen canonical scores.
    for t in ('critic_score','audience_score'):
        old=pd.to_numeric(out[t],errors='coerce');new=pd.to_numeric(out['canonical_'+t],errors='coerce')
        if bool((old.notna()&new.notna()&~np.isclose(old,new,rtol=0,atol=1e-6)).any()):raise ValueError('Legacy score mismatch after final linkage')
    out['critic_score']=pd.to_numeric(out['canonical_critic_score'],errors='coerce')
    out['audience_score']=pd.to_numeric(out['canonical_audience_score'],errors='coerce')
    out['signed_gap_audience_minus_critic']=out.audience_score-out.critic_score
    out['absolute_gap']=out.signed_gap_audience_minus_critic.abs()
    for old,new in [('score_gap','signed_gap_audience_minus_critic'),('absolute_score_gap','absolute_gap')]:
        if old in out:
            a=pd.to_numeric(out[old],errors='coerce');bnum=out[new]
            if bool((a.notna()&bnum.notna()&~np.isclose(a,bnum,atol=1e-6,rtol=0)).any()):raise ValueError('Legacy gap parity fail: '+old)
    out['age_at_release']=pd.to_numeric(out.age_at_release,errors='coerce')
    out['career_age_years']=pd.to_numeric(out.get('career_age_years',pd.Series(np.nan,index=out.index)),errors='coerce')
    out['age_stage']=pd.cut(out.age_at_release,[-np.inf,35,55,np.inf],labels=['young_lt35','mid_35_54','older_55plus'],right=False)
    out['observed_career_stage']=pd.cut(out.career_age_years,[-np.inf,10,20,np.inf],labels=['early_0_9','middle_10_19','late_20plus'],right=False)
    keep=['canonical_film_id','film_key','person_id','role','canonical_release_year','age_at_release','age_stage','career_age_years','observed_career_stage','critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']
    out=out[keep].copy()
    all_outcomes=out[['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']].notna().all(axis=1)
    info={'status':'READY_DESCRIPTIVE_FOUR_TARGET_PANEL','master_join_column':chosen,'bridge_unique_films':len(u),'canonical_matched_films':int(out.canonical_film_id.nunique()),'linked_person_film_role_rows':len(out),'valid_age_rows':int(out.age_at_release.notna().sum()),'valid_observed_career_year_rows':int(out.career_age_years.notna().sum()),'all_four_targets_rows':int(all_outcomes.sum()),'legacy_canonical_year_disagreement_unique_films':selected[5],'true_professional_debut_established':False,'new_inferential_models_fitted':False}
    return pd.DataFrame(audits),out,chosen,info

def profiles(panel):
    results=[]
    for dim in ['age_stage','observed_career_stage']:
        for (role,stage),g in panel.dropna(subset=[dim]).groupby(['role',dim],observed=True):
            if not len(g):continue
            for target in ['critic_score','audience_score','signed_gap_audience_minus_critic','absolute_gap']:
                h=g[['person_id',target]].dropna();cm=h.groupby('person_id')[target].mean()
                results.append(dict(role=role,dimension=dim,stage=str(stage),target=target,person_film_rows=len(h),unique_creators=int(h.person_id.nunique()),unique_films=int(g.canonical_film_id.nunique()),film_credit_weighted_mean=float(h[target].mean()) if len(h) else np.nan,creator_balanced_mean=float(cm.mean()) if len(cm) else np.nan))
    return pd.DataFrame(results)

def run(root,output,master_path=None,legacy_path=None,expect_sha=SHA,min_overlap=.75):
    master_path=master_path or root/'data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet'
    legacy_path=legacy_path or root/'reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz'
    if output.exists() and any(output.iterdir()):raise FileExistsError('Output is not empty: '+str(output))
    files=[]
    for fname in LEGACY:
        p=root/'reports/phase5l'/fname;files.append(dict(file=fname,exists=p.exists(),bytes=p.stat().st_size if p.exists() else None))
    if not master_path.is_file():raise FileNotFoundError('Missing canonical master: '+str(master_path))
    if not legacy_path.is_file():
        # Missing legacy: still preserve useful inventory without pretending readiness.
        output.mkdir(parents=True,exist_ok=True);pd.DataFrame(files).to_csv(output/'phase33_legacy_file_inventory.csv',index=False)
        (output/'phase33_readiness.txt').write_text('STATUS: STOP_LEGACY_V02_BRIDGE_MISSING\nExpected: '+str(legacy_path)+'\nFind or restore verified Phase 5L v0.2 output before fitting Chapter 3.3.\n',encoding='utf-8')
        print('STOP_LEGACY_V02_BRIDGE_MISSING — inventory saved:',output)
        return 'STOP_LEGACY_V02_BRIDGE_MISSING'
    if expect_sha and digest(master_path)!=expect_sha:raise ValueError('Canonical master SHA mismatch: refuse to proceed.')
    master=load(master_path);bridge=load(legacy_path)
    if expect_sha and (len(master)!=13180 or master.film_id.nunique()!=13180):raise ValueError('Canonical film cohort changed')
    checks,panel,selected,info=validate(master,bridge,min_overlap)
    info.update({'canonical_master_sha256':digest(master_path),'legacy_v02_bridge_sha256':digest(legacy_path),'input_master':str(master_path),'input_legacy':str(legacy_path)})
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(files).to_csv(output/'phase33_legacy_file_inventory.csv',index=False)
    checks.to_csv(output/'phase33_film_key_candidates.csv',index=False)
    (output/'phase33_bridge_audit.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    if panel is None:
        (output/'phase33_readiness.txt').write_text('STATUS: '+info['status']+'\n'+info['reason']+'\nSee phase33_film_key_candidates.csv\n',encoding='utf-8')
        print(info['status'],'— score/linkage parity unverified; no panel created')
        return info['status']
    for role,part in panel.groupby('role'):
        info['role_'+role]={'credits':len(part),'people':int(part.person_id.nunique()),'films':int(part.canonical_film_id.nunique()),'valid_age_pct':round(100*part.age_at_release.notna().mean(),2)}
    (output/'phase33_bridge_audit.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    panel.to_csv(output/'phase33_four_target_creator_panel.csv.gz',index=False,compression='gzip')
    profiles(panel).to_csv(output/'phase33_descriptive_stage_profiles.csv',index=False)
    status=['STATUS: READY_DESCRIPTIVE_FOUR_TARGET_PANEL','Preserved legacy Phase 5L creator-film-role identities and age/career stages.',
        'All individual outcomes reconcile with canonical 13,180-film master.',
        'This prepares but DOES NOT run age/career fixed-effects comparisons for the four targets.',
        'No new causality or true professional debut verified.',
        'The career_age_years field means YEARS SINCE FIRST OBSERVED ROLE-SPECIFIC FILM in legacy Phase 5L.',
        'Age and observed tenure are still collinear in an unrestricted within-person time trend.',
        'Check release-year disagreements, missing age coverage and old Phase 5L v0.3-v0.6 results before fitting new gap-stage models.']
    (output/'phase33_readiness.txt').write_text('\n'.join(status)+'\n',encoding='utf-8')
    print('\n'.join(status));print(json.dumps(info,indent=2))
    return info['status']

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--master',type=Path)
    ap.add_argument('--legacy-v02-bridge',type=Path)
    ap.add_argument('--minimum-linkage-overlap',type=float,default=.75)
    ap.add_argument('--expected-master-sha256',default=SHA)
    a=ap.parse_args()
    run(a.root,a.output,a.master,a.legacy_v02_bridge,a.expected_master_sha256,a.minimum_linkage_overlap)
if __name__=='__main__':main()
