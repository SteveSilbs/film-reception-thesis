from pathlib import Path
import pandas as pd
import pytest

from dmc_thesis.phase5k import (
    parse_academy_results_html, merge_nominees_and_winners, build_identity_crosswalk_v01,
    apply_identity_overrides_v01, apply_event_film_outside_backbone_exceptions_v01,
    build_first_win_event_registry_v01, add_event_support_counts_v01,
    build_control_registry_v01, assert_outcome_blind_v01, verify_source_page_manifest_v01,
)
from dmc_thesis.reproducibility import sha256_file


def _html(year=1974, show=47, include_support=True):
    support = '''<div>ACTRESS IN A SUPPORTING ROLE</div><div>Val Actress</div><div>--</div><div>Film C</div><div>{"Val"}</div>''' if include_support else ''
    return f'''<html><body><div>{year} ({show}th)</div><div>ACTOR</div>
    <div>Win Actor</div><div>--</div><div>Film A</div><div>{{"Hero"}}</div>
    <div>Control Actor</div><div>--</div><div>Film B</div><div>{{"Other"}}</div>
    {support}<div>BEST PICTURE</div><div>Ignore Person</div><div>--</div><div>Ignore Film</div></body></html>'''


def _registry():
    allr = parse_academy_results_html(_html(), page_kind="all")
    winhtml = '''<html><body><div>1974 (47th)</div><div>ACTOR</div><div>Win Actor</div><div>--</div><div>Film A</div><div>{"Hero"}</div></body></html>'''
    wins = parse_academy_results_html(winhtml, page_kind="winners")
    return merge_nominees_and_winners(allr, wins)


def _data():
    rows=[]; meta=[]
    for pid,name,prefix in [("nm1","Win Actor","w"),("nm2","Control Actor","c"),("nm3","Val Actress","v")]:
        for y in range(1970,1981):
            fid=f"{prefix}{y}"
            title={1974:{"nm1":"Film A","nm2":"Film B","nm3":"Film C"}.get(pid,f"T {fid}")}.get(y,f"T {fid}")
            rows.append({"film_id":fid,"imdb_id":f"tt{fid}","person_id":pid,"person_name":name,"credit_role":"principal_cast","credit_category":"actor" if pid!="nm3" else "actress"})
            meta.append({"film_id":fid,"imdb_id":f"tt{fid}","title":title,"release_year":y,"imdb_start_year":y,"imdb_primary_title":title,"imdb_original_title":title})
    return pd.DataFrame(rows), pd.DataFrame(meta)


def test_parser_acting_categories_and_character():
    r=parse_academy_results_html(_html(),page_kind="all")
    assert len(r)==3
    assert set(r.award_category)=={"actor_leading","actress_supporting"}
    assert r.loc[r.academy_nominee_name.eq("Win Actor"),"character_name"].iloc[0]=="Hero"


def test_winner_merge_is_explicit():
    r=_registry()
    assert r.loc[r.academy_nominee_name.eq("Win Actor"),"winner_flag"].iloc[0]
    assert not r.loc[r.academy_nominee_name.eq("Control Actor"),"winner_flag"].iloc[0]


def test_exact_crosswalk_and_manual_queue():
    reg=_registry(); links,meta=_data()
    x,q=build_identity_crosswalk_v01(reg,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    assert (x.identity_resolution_status=="auto_exact_name_title_year").all()
    bad=reg.copy(); bad.loc[bad.academy_nominee_name.eq("Control Actor"),"academy_film_title"]="Wrong"
    x2,q2=build_identity_crosswalk_v01(bad,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    assert "unresolved" in set(x2.identity_resolution_status)
    assert len(q2)==1


def test_override_requires_frozen_person_and_film_but_not_principal_pair():
    reg=_registry(); links,meta=_data()
    bad=reg.copy(); bad.loc[bad.academy_nominee_name.eq("Control Actor"),"academy_film_title"]="Wrong"
    x,_=build_identity_crosswalk_v01(bad,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    rid=x.loc[x.academy_nominee_name.eq("Control Actor"),"academy_record_id"].iloc[0]
    ov=pd.DataFrame([{"academy_record_id":rid,"imdb_person_id":"nm2","film_id":"w1974","override_note":"Academy/manual verification"}])
    fixed=apply_identity_overrides_v01(x,ov,links,meta)
    assert fixed.loc[fixed.academy_record_id.eq(rid),"identity_resolution_status"].iloc[0]=="manual_override"
    ov.loc[0,"imdb_person_id"]="nm_missing"
    with pytest.raises(ValueError): apply_identity_overrides_v01(x,ov,links,meta)
    ov.loc[0,"imdb_person_id"]="nm2"; ov.loc[0,"film_id"]="film_missing"
    with pytest.raises(ValueError): apply_identity_overrides_v01(x,ov,links,meta)


def test_event_film_outside_backbone_exception_resolves_person_without_internal_film():
    reg=_registry(); links,meta=_data()
    bad=reg.copy()
    bad.loc[bad.academy_nominee_name.eq("Win Actor"),"academy_film_title"]="Absent Event Film"
    x,_=build_identity_crosswalk_v01(bad,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    rid=x.loc[x.academy_nominee_name.eq("Win Actor"),"academy_record_id"].iloc[0]
    ex=pd.DataFrame([{
        "academy_record_id":rid,
        "imdb_person_id":"nm1",
        "imdb_event_film_id":"tt99999999",
        "evidence_url":"https://example.test/title/tt99999999",
        "exception_note":"Verified event film is outside frozen Phase 1A metadata",
    }])
    fixed=apply_event_film_outside_backbone_exceptions_v01(x,ex,links,meta)
    row=fixed.loc[fixed.academy_record_id.eq(rid)].iloc[0]
    assert row.identity_resolution_status=="manual_verified_event_film_outside_backbone"
    assert row.imdb_person_id=="nm1"
    assert row.film_id==""
    assert row.imdb_event_film_id=="tt99999999"

    ev=add_event_support_counts_v01(build_first_win_event_registry_v01(bad,fixed),links,meta)
    assert bool(ev.identity_resolved.iloc[0])
    assert ev.pre_acting_film_count.iloc[0]==5  # event film absent from frozen backbone

    ex.loc[0,"imdb_event_film_id"]="ttw1974"
    with pytest.raises(ValueError):
        apply_event_film_outside_backbone_exceptions_v01(x,ex,links,meta)


def test_independent_exact_identity_recovers_missing_principal_pair():
    reg=_registry(); links,meta=_data()
    # Remove the nominated-film principal row while retaining this actor elsewhere.
    links2=links[~((links.person_id=="nm2") & (links.film_id=="c1974"))].copy()
    x,_=build_identity_crosswalk_v01(reg,links2,meta,analysis_year_min=1974,analysis_year_max=1974)
    row=x.loc[x.academy_nominee_name.eq("Control Actor")].iloc[0]
    assert row.identity_resolution_status=="auto_independent_exact_name_title_year"
    assert row.imdb_person_id=="nm2" and row.film_id=="c1974"


def test_compact_title_recovery_requires_frozen_principal_pair():
    reg=_registry(); links,meta=_data()
    reg2=reg.copy()
    reg2.loc[reg2.academy_nominee_name.eq("Control Actor"),"academy_film_title"]="FilmB"
    meta2=meta.copy()
    meta2.loc[meta2.film_id.eq("c1974"),["title","imdb_primary_title","imdb_original_title"]]="Film B"
    x,_=build_identity_crosswalk_v01(reg2,links,meta2,analysis_year_min=1974,analysis_year_max=1974)
    row=x.loc[x.academy_nominee_name.eq("Control Actor")].iloc[0]
    assert row.identity_resolution_status=="auto_compact_title_year_linked"
    assert row.film_id=="c1974"


def test_first_win_support_and_event_film_exclusion():
    reg=_registry(); links,meta=_data(); x,_=build_identity_crosswalk_v01(reg,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    ev=build_first_win_event_registry_v01(reg,x)
    ev=add_event_support_counts_v01(ev,links,meta)
    assert len(ev)==1 and ev.primary_support_eligible.iloc[0]
    assert ev.pre_acting_film_count.iloc[0]==4  # 1970-73; event film excluded
    assert ev.post_acting_film_count.iloc[0]==5  # 1976-80


def test_control_contamination_prior_or_future_win():
    reg=_registry(); links,meta=_data(); x,_=build_identity_crosswalk_v01(reg,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    ev=add_event_support_counts_v01(build_first_win_event_registry_v01(reg,x),links,meta)
    ctl=build_control_registry_v01(ev,reg,x,links,meta)
    assert len(ctl)==1 and ctl.control_eligible.iloc[0]
    # Add a future winner record for the control in 1977.
    future=reg.iloc[[0]].copy()
    future["academy_award_year"]=1977; future["academy_nominee_name"]="Control Actor"; future["winner_flag"]=True
    future["academy_record_id"]="future"
    reg2=pd.concat([reg,future],ignore_index=True)
    ctl2=build_control_registry_v01(ev,reg2,x,links,meta)
    assert ctl2.subsequent_win_through_focal_post_horizon.iloc[0]
    assert not ctl2.control_eligible.iloc[0]


def test_outcome_blind_guard_rejects_scores():
    with pytest.raises(ValueError): assert_outcome_blind_v01(pd.DataFrame({"critic_score":[1]}))


def test_source_manifest_hash_verification(tmp_path: Path):
    raw=tmp_path/"raw"; raw.mkdir();
    for kind in ("all","winners"):
        p=raw/f"001_{kind}.html"; p.write_text(_html(),encoding="utf-8")
    man=pd.DataFrame([
        {"academy_show_number":1,"page_kind":k,"relative_path":f"001_{k}.html","sha256":sha256_file(raw/f"001_{k}.html"),"source_url":"https://example"}
        for k in ("all","winners")
    ])
    verify_source_page_manifest_v01(man,raw)
    (raw/"001_all.html").write_text("changed",encoding="utf-8")
    with pytest.raises(ValueError): verify_source_page_manifest_v01(man,raw)



def test_event_film_exception_explicitly_allows_person_outside_phase1a():
    reg=_registry(); links,meta=_data()
    bad=reg.copy()
    bad.loc[bad.academy_nominee_name.eq("Control Actor"),"academy_nominee_name"]="External Person"
    bad.loc[bad.academy_nominee_name.eq("External Person"),"academy_film_title"]="Absent External Film"
    x,_=build_identity_crosswalk_v01(bad,links,meta,analysis_year_min=1974,analysis_year_max=1974)
    rid=x.loc[x.academy_nominee_name.eq("External Person"),"academy_record_id"].iloc[0]
    ex=pd.DataFrame([{
        "academy_record_id":rid,
        "imdb_person_id":"nm9999999",
        "imdb_event_film_id":"tt99999998",
        "evidence_url":"https://example.test/title/tt99999998",
        "exception_note":"Frozen IMDb verification outside Phase 1A",
        "person_outside_phase1a":True,
    }])
    fixed=apply_event_film_outside_backbone_exceptions_v01(x,ex,links,meta)
    row=fixed.loc[fixed.academy_record_id.eq(rid)].iloc[0]
    assert row.identity_resolution_status=="manual_verified_person_and_event_film_outside_phase1a"
    assert row.imdb_person_id=="nm9999999"
    assert row.film_id==""

    ex.loc[0,"person_outside_phase1a"]=False
    with pytest.raises(ValueError):
        apply_event_film_outside_backbone_exceptions_v01(x,ex,links,meta)
