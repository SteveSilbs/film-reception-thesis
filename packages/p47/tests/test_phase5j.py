import pandas as pd
import pytest
from dmc_thesis.phase5j import *


def fixture(nfilms=180):
    films=[f"f{i:03d}" for i in range(nfilms)]
    meta=pd.DataFrame({"film_id":films,"title":[f"Film {i}" for i in range(nfilms)],"release_year":[1970+i%54 for i in range(nfilms)]})
    out=pd.DataFrame({"film_id":films,"critic_score":[30+(i*7)%70 for i in range(nfilms)],"audience_score":[35+(i*5)%65 for i in range(nfilms)]})
    out["score_gap"]=out.audience_score-out.critic_score
    rows=[]
    # Every person gets at least actor + director presence. First four get >=3 pure roles each.
    for j,(case,pid) in enumerate(CASE_REGISTRY):
        base=(j*11)%120
        actor_ids=[films[base+k] for k in range(7)]
        if j < 4:
            director_ids=[films[base+7+k] for k in range(4)] + [films[base+6]]
        else:
            director_ids=[films[base+5], films[base+6]]
        for fid in actor_ids:
            rows.append({"film_id":fid,"entity_type":"actor","entity_id":pid,"entity_name":case})
        for fid in director_ids:
            rows.append({"film_id":fid,"entity_type":"director","entity_id":pid,"entity_name":case})
    return pd.DataFrame(rows),meta,out


def test_registry_has_14_unique_identities():
    r=frozen_identity_registry_v01(); assert len(r)==14; assert r.entity_id.nunique()==14


def test_role_groups_are_mutually_exclusive_and_overlap_is_both():
    b,m,o=fixture(); t,_,_=build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
    assert not t.duplicated(["case_study","film_id"]).any()
    assert set(t.role_group) <= {"actor_only","director_only","actor_and_director"}
    both=t[t.role_group.eq("actor_and_director")]
    assert len(both)>0 and both.is_actor.all() and both.is_director.all()


def test_expected_four_pure_role_supported_in_fixture():
    b,m,o=fixture(); t,_,a=build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
    assert a.pure_role_supported_cases==4
    assert t.groupby("case_study").pure_role_comparison_supported.first().sum()==4


def test_pure_role_contrasts_only_when_supported():
    b,m,o=fixture(); t,_,_=build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
    rs=role_group_summary_v01(t); c=pure_role_contrasts_v01(rs)
    assert len(c)==14
    assert c.loc[~c.pure_role_comparison_supported,"director_minus_actor_critic_median"].isna().all()
    assert c.loc[c.pure_role_comparison_supported,"director_minus_actor_critic_median"].notna().all()


def test_transition_year_not_forced_before_or_after():
    b,m,o=fixture(); t,_,_=build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
    actor=t[t.role_group.eq("actor_only")]
    same=actor[actor.release_year.eq(actor.first_directing_year)]
    if len(same): assert same.transition_period.eq("transition_year").all()


def test_transition_summary_keeps_actor_only_separate_from_role_analysis():
    b,m,o=fixture(); t,_,_=build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
    s=transition_period_summary_v01(t)
    assert set(s.transition_period) <= {"before","transition_year","after"}
    c=transition_contrasts_v01(s); assert len(c)==14


def test_gap_consistency_is_enforced():
    b,m,o=fixture(); o.loc[0,"score_gap"]+=1
    with pytest.raises(ValueError,match="score_gap"):
        build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)


def test_unresolved_identity_fails():
    b,m,o=fixture(); b=b[b.entity_id.ne(CASE_REGISTRY[-1][1])]
    with pytest.raises(ValueError,match="unresolved"):
        build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)


def test_duplicate_film_universe_rejected():
    b,m,o=fixture(); m.loc[1,"film_id"]=m.loc[0,"film_id"]
    with pytest.raises(ValueError,match="unique"):
        build_person_role_trajectory_v01(b,m,o,expected_film_rows=180)
