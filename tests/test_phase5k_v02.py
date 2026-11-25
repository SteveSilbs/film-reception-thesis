import numpy as np
import pandas as pd

from dmc_thesis.phase5k_v02 import (
    build_analysis_unit_registry_v02,
    build_person_film_panel_v02,
    summarize_person_prepost_v02,
    winner_prepost_results_v02,
    matched_event_contrasts_v02,
    matched_results_summary_v02,
    bootstrap_interval_v02,
)


def _fixture():
    events = pd.DataFrame([
        dict(event_id="E1", academy_record_id="W1", academy_award_year=2000, award_category="actor_leading",
             academy_nominee_name="Winner", academy_film_title="Event", imdb_person_id="nm1", film_id="f_event",
             imdb_event_film_id="tt_event", pre_start_year=1996, pre_end_year=2000, washout_year=2001,
             post_start_year=2002, post_end_year=2006, pre_acting_film_count=3, post_acting_film_count=3,
             primary_support_eligible=True),
        dict(event_id="E2", academy_record_id="W2", academy_award_year=2000, award_category="actress_leading",
             academy_nominee_name="Thin", academy_film_title="Thin Event", imdb_person_id="nm3", film_id="fthin",
             imdb_event_film_id="ttthin", pre_start_year=1996, pre_end_year=2000, washout_year=2001,
             post_start_year=2002, post_end_year=2006, pre_acting_film_count=1, post_acting_film_count=1,
             primary_support_eligible=False),
    ])
    controls = pd.DataFrame([
        dict(event_id="E1", academy_award_year=2000, award_category="actor_leading", control_academy_record_id="C1",
             control_nominee_name="Control", control_nominated_film="C Event", control_imdb_person_id="nm2",
             control_film_id="c_event", pre_acting_film_count=3, post_acting_film_count=3,
             prior_competitive_acting_win=False, subsequent_win_through_focal_post_horizon=False,
             support_eligible=True, control_eligible=True),
        dict(event_id="E2", academy_award_year=2000, award_category="actress_leading", control_academy_record_id="C2",
             control_nominee_name="Unused", control_nominated_film="U Event", control_imdb_person_id="nm4",
             control_film_id="u_event", pre_acting_film_count=3, post_acting_film_count=3,
             prior_competitive_acting_win=False, subsequent_win_through_focal_post_horizon=False,
             support_eligible=True, control_eligible=True),
    ])
    crosswalk = pd.DataFrame([
        dict(academy_record_id="C1", imdb_event_film_id="tt_c", identity_resolution_status="resolved"),
        dict(academy_record_id="C2", imdb_event_film_id="tt_u", identity_resolution_status="resolved"),
    ])
    films=[]; links=[]; outcomes=[]
    # winner and matched control: 3 pre, event, washout, 3 post
    specs = {
        "nm1": [("wpre1",1997,50,55),("wpre2",1998,60,65),("wpre3",1999,70,75),("f_event",2000,99,99),("wwash",2001,10,10),("wpost1",2002,60,70),("wpost2",2003,70,80),("wpost3",2004,80,90)],
        "nm2": [("cpre1",1997,50,50),("cpre2",1998,50,50),("cpre3",1999,50,50),("c_event",2000,99,99),("cpost1",2002,55,55),("cpost2",2003,55,55),("cpost3",2004,55,55)],
        "nm4": [("upre1",1997,40,40),("upre2",1998,40,40),("upre3",1999,40,40),("u_event",2000,99,99),("upost1",2002,45,45),("upost2",2003,45,45),("upost3",2004,45,45)],
    }
    for pid, vals in specs.items():
        for fid,year,c,a in vals:
            films.append({"film_id":fid,"title":fid,"release_year":year})
            outcomes.append({"film_id":fid,"critic_score":c,"audience_score":a,"score_gap":a-c})
            links.append({"film_id":fid,"person_id":pid,"credit_role":"principal_cast","credit_category":"actor"})
    meta=pd.DataFrame(films).drop_duplicates("film_id")
    out=pd.DataFrame(outcomes).drop_duplicates("film_id")
    pl=pd.DataFrame(links).drop_duplicates(["film_id","person_id"])
    return events, controls, crosswalk, pl, meta, out


def test_unit_registry_uses_frozen_flags_and_marks_matched_subset():
    events, controls, crosswalk, *_ = _fixture()
    u=build_analysis_unit_registry_v02(events,controls,crosswalk)
    assert len(u)==3
    assert len(u[u.unit_type.eq("winner")])==1
    assert u[u.event_id.eq("E1")].primary_matched_analysis_eligible.all()
    assert not bool(u.loc[u.event_id.eq("E2"),"primary_matched_analysis_eligible"].iloc[0])


def test_panel_excludes_event_and_washout_and_reconciles_support():
    events, controls, crosswalk, pl, meta, out = _fixture()
    u=build_analysis_unit_registry_v02(events,controls,crosswalk)
    p=build_person_film_panel_v02(u,pl,meta,out,expected_film_rows=len(meta))
    assert not p.film_id.isin(["f_event","c_event","u_event","wwash"]).any()
    assert not p.relative_year.eq(1).any()
    counts=p.groupby(["unit_id","period"]).film_id.nunique().unstack()
    assert (counts["pre"]==3).all() and (counts["post"]==3).all()


def test_prepost_medians_and_matched_contrast():
    events, controls, crosswalk, pl, meta, out = _fixture()
    u=build_analysis_unit_registry_v02(events,controls,crosswalk)
    p=build_person_film_panel_v02(u,pl,meta,out,expected_film_rows=len(meta))
    s=summarize_person_prepost_v02(u,p)
    w=s[s.unit_type.eq("winner")].iloc[0]
    assert w.pre_critic_score_median==60
    assert w.post_critic_score_median==70
    assert w.delta_critic_score_median==10
    c=matched_event_contrasts_v02(s)
    critic=c[c.outcome.eq("critic_score")].iloc[0]
    assert critic.control_set_median_prepost_change==5
    assert critic.winner_minus_control_median_change==5


def test_winner_and_matched_result_tables_have_four_outcomes():
    events, controls, crosswalk, pl, meta, out = _fixture()
    u=build_analysis_unit_registry_v02(events,controls,crosswalk)
    p=build_person_film_panel_v02(u,pl,meta,out,expected_film_rows=len(meta))
    s=summarize_person_prepost_v02(u,p)
    assert len(winner_prepost_results_v02(s,reps=100))==4
    contrasts=matched_event_contrasts_v02(s)
    assert len(matched_results_summary_v02(contrasts,reps=100))==8


def test_bootstrap_is_deterministic():
    a=[1,2,3,4,5]
    x=bootstrap_interval_v02(a,statistic="median",label="x",reps=200)
    y=bootstrap_interval_v02(a,statistic="median",label="x",reps=200)
    assert x==y


def test_score_gap_consistency_is_enforced():
    events, controls, crosswalk, pl, meta, out = _fixture()
    u=build_analysis_unit_registry_v02(events,controls,crosswalk)
    out.loc[0,"score_gap"] += 1
    try:
        build_person_film_panel_v02(u,pl,meta,out,expected_film_rows=len(meta))
    except ValueError as e:
        assert "score_gap" in str(e)
    else:
        raise AssertionError("expected score-gap validation failure")
