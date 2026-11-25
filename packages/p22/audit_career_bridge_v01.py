#!/usr/bin/env python3
"""Read-only film-person-role bridge audit. Never infers DOB or career onset from earliest corpus film."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

REQUIRED=('film_id','person_id','role','birth_year','first_professional_credit_year')
ROLES=('actor','director','writer')

def audit(bridge,master):
    missing=[c for c in REQUIRED if c not in bridge]
    if missing:raise ValueError(f'Missing required bridge columns: {missing}')
    if any(c not in master for c in ('film_id','release_year')):
        raise ValueError('Master must have film_id and release_year to audit career data.')
    b=bridge.copy()
    if b[list(REQUIRED[:3])].isna().any().any() or any(b[c].astype(str).str.strip().eq('').any() for c in REQUIRED[:3]):
        raise ValueError('Missing film_id, person_id, or role in bridge.')
    if b.duplicated(['film_id','person_id','role']).any():
        raise ValueError('Duplicate film-person-role links; audit role multiplicity before proceeding.')
    role=b.role.astype('string').str.lower().str.strip()
    if not role.isin(ROLES).all():raise ValueError('Roles should be actor, director, or writer.')
    master_ids=set(master.film_id.astype(str))
    missing_film=int((~b.film_id.astype(str).isin(master_ids)).sum())
    if missing_film:raise ValueError(f'{missing_film} bridge credits absent from canonical master.')
    m=b.merge(master[['film_id','release_year']],on='film_id',how='left',validate='many_to_one')
    yr=pd.to_numeric(m.release_year,errors='coerce')
    birth=pd.to_numeric(m.birth_year,errors='coerce')
    debut=pd.to_numeric(m.first_professional_credit_year,errors='coerce')
    age=yr-birth; experience=yr-debut
    improbable_birth=((birth<1850)|(birth>2023)) & birth.notna()
    bad_age=((age<0)|(age>110)) & age.notna()
    bad_experience=(experience<0)&experience.notna()
    inconsistent_person_birth=m.assign(_birth=birth).groupby('person_id')['_birth'].nunique(dropna=True).gt(1).sum()
    inconsistent_person_debut=m.assign(_debut=debut).groupby('person_id')['_debut'].nunique(dropna=True).gt(1).sum()
    details=[]
    for rl,part in m.groupby(role):
        ix=part.index
        details.append(dict(role=str(rl),credits=len(part),people=part.person_id.nunique(),films=part.film_id.nunique(),birth_year_coverage=float(birth.loc[ix].notna().mean()),debut_year_coverage=float(debut.loc[ix].notna().mean()),both_coverage=float((birth.loc[ix].notna()&debut.loc[ix].notna()).mean()),age_median=float(age.loc[ix].median()) if age.loc[ix].notna().any() else np.nan,experience_median=float(experience.loc[ix].median()) if experience.loc[ix].notna().any() else np.nan,people_with_5plus_credits=int(part.person_id.value_counts().ge(5).sum())))
    qc=dict(total_links=len(m),unique_people=m.person_id.nunique(),unique_films=m.film_id.nunique(),invalid_birth_year=int(improbable_birth.sum()),impossible_age=int(bad_age.sum()),negative_tenure=int(bad_experience.sum()),inconsistent_person_birth_years=int(inconsistent_person_birth),inconsistent_person_debut_years=int(inconsistent_person_debut),birth_missing=int(birth.isna().sum()),debut_missing=int(debut.isna().sum()),sources_verified='NOT VERIFIED BY SCRIPT — verify externally')
    return pd.DataFrame(details),qc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bridge',type=Path,required=True,help='Long film-person-role credit file; use person IDs, not names.')
    p.add_argument('--master',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    b=pd.read_parquet(a.bridge) if a.bridge.suffix.lower()=='.parquet' else pd.read_csv(a.bridge)
    f=pd.read_parquet(a.master) if a.master.suffix.lower()=='.parquet' else pd.read_csv(a.master)
    report,qc=audit(b,f)
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    report.to_csv(a.output/'career_bridge_role_coverage.csv',index=False)
    import json
    (a.output/'career_bridge_qc.json').write_text(json.dumps(qc,indent=2)+'\n',encoding='utf-8')
    print(report.to_string(index=False));print(json.dumps(qc,indent=2))
    print('Audit only; birth/first credit provenance must be separately documented. No decline model has been fitted.')
if __name__=='__main__':main()
