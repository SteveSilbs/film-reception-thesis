import numpy as np
import pandas as pd
import pytest
from dmc_thesis.phase5i import *
from dmc_thesis.phase5i import _stage_labels


def fixture(nfilms=60):
    films=[f"f{i:03d}" for i in range(nfilms)]
    meta=pd.DataFrame({"film_id":films,"title":[f"Film {i}" for i in range(nfilms)],"release_year":[1970+i%54 for i in range(nfilms)]})
    out=pd.DataFrame({"film_id":films,"critic_score":[40+(i*7)%60 for i in range(nfilms)],"audience_score":[45+(i*5)%55 for i in range(nfilms)]})
    out["score_gap"]=out.audience_score-out.critic_score
    rows=[]
    for j,(case,ids) in enumerate(CASE_REGISTRY):
        for k,pid in enumerate(ids):
            for x in range(6): rows.append({"film_id":films[(j*2+x)%nfilms],"entity_type":"director","entity_id":pid,"entity_name":case})
    # force Coen shared films so union-dedup can be asserted
    for pid in ("nm0001054","nm0001053"):
        rows.append({"film_id":"f059","entity_type":"director","entity_id":pid,"entity_name":"Coen"})
    return pd.DataFrame(rows),meta,out


def test_registry_has_21_cases_22_ids():
    r=frozen_identity_registry_v01(); assert r.case_study.nunique()==21; assert r.entity_id.nunique()==22

def test_build_resolves_all_and_coens_are_deduped():
    b,m,o=fixture(); t,audit_ids,a=build_director_trajectory_v01(b,m,o,expected_film_rows=60)
    assert a.case_studies==21 and a.underlying_identities==22 and a.resolved_identities==22
    co=t[t.case_study.eq("Coen Brothers")]
    assert co.film_id.is_unique

def test_stage_assignment_and_support_rule():
    assert _stage_labels(8)==["early"]*3+["middle"]*3+["late"]*2
    assert _stage_labels(9)==["early"]*3+["middle"]*3+["late"]*3

def test_gap_must_be_consistent():
    b,m,o=fixture(); o.loc[0,"score_gap"]+=1
    with pytest.raises(ValueError,match="score_gap"): build_director_trajectory_v01(b,m,o,expected_film_rows=60)

def test_missing_identity_fails():
    b,m,o=fixture(); b=b[b.entity_id.ne("nm0796117")]
    with pytest.raises(ValueError,match="unresolved"): build_director_trajectory_v01(b,m,o,expected_film_rows=60)

def test_summaries_cover_all_cases():
    b,m,o=fixture(); t,_,_=build_director_trajectory_v01(b,m,o,expected_film_rows=60)
    s=director_career_summary_v01(t); stages=career_stage_summary_v01(t)
    assert len(s)==21 and s.case_study.nunique()==21
    assert set(stages.career_stage)=={"early","middle","late"}

def test_rolling_columns_present():
    b,m,o=fixture(); t,_,_=build_director_trajectory_v01(b,m,o,expected_film_rows=60)
    for c in ["critic_score","audience_score","score_gap","absolute_gap"]: assert f"rolling5_{c}_median" in t

def test_duplicate_film_universe_rejected():
    b,m,o=fixture(); m.loc[1,"film_id"]=m.loc[0,"film_id"]
    with pytest.raises(ValueError,match="unique"): build_director_trajectory_v01(b,m,o,expected_film_rows=60)
