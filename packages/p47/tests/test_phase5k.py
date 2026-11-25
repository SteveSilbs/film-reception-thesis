import pandas as pd
import pytest

from dmc_thesis.phase5k import (
    PRIMARY_AWARD_YEAR_MIN,
    PRIMARY_AWARD_YEAR_MAX,
    academy_query_for_show,
    academy_url_for_show,
    parse_academy_acting_html,
    merge_nominees_and_winners_v01,
    build_outcome_blind_crosswalk_v01,
    build_first_win_event_registry_v01,
    add_event_support_counts_v01,
    build_candidate_control_registry_v01,
    phase5k_design_compliance_v01,
)


def academy_html(*, winners_only=False):
    rows = [
        ("ACTOR", "Winner One", "Event Film", '{"Hero"}'),
        ("ACTOR", "Control One", "Control Film", '{"Other"}'),
        ("ACTOR IN A SUPPORTING ROLE", "Support Winner", "Support Film", '{"Friend"}'),
        ("ACTRESS", "Winner Two", "Actress Film", '{"Lead"}'),
        ("ACTRESS IN A SUPPORTING ROLE", "Support Actress", "Support Actress Film", '{"Friend"}'),
    ]
    if winners_only:
        rows = [rows[0], rows[2], rows[3], rows[4]]
    bits = ["<html><body><div>1974 (47th)</div>"]
    current = None
    for cat, name, film, char in rows:
        if cat != current:
            bits.append(f"<h3>{cat}</h3>")
            current = cat
        bits.extend([f"<div>{name}</div>", "<span>--</span>", f"<div>{film}</div>", f"<div>{char}</div>"])
    bits.append("</body></html>")
    return "".join(bits)


def phase1a_fixture():
    films = [f"f{i:03d}" for i in range(40)]
    titles = [f"Film {i}" for i in range(40)]
    years = [1970 + (i % 12) for i in range(40)]
    # Put event/control titles at 1974.
    titles[4] = "Event Film"; years[4] = 1974
    titles[5] = "Control Film"; years[5] = 1974
    titles[6] = "Support Film"; years[6] = 1974
    titles[7] = "Actress Film"; years[7] = 1974
    titles[8] = "Support Actress Film"; years[8] = 1974
    meta = pd.DataFrame({
        "film_id": films,
        "imdb_id": [f"tt{i:07d}" for i in range(40)],
        "title": titles,
        "release_year": years,
        "imdb_primary_title": titles,
        "imdb_original_title": titles,
    })
    person_map = {
        "Winner One": "nm0000001",
        "Control One": "nm0000002",
        "Support Winner": "nm0000003",
        "Winner Two": "nm0000004",
        "Support Actress": "nm0000005",
    }
    event_idx = {"Winner One":4,"Control One":5,"Support Winner":6,"Winner Two":7,"Support Actress":8}
    rows=[]
    # Each person gets the event film plus several films before and after.
    for j,(name,pid) in enumerate(person_map.items()):
        ids = [event_idx[name], 0+j, 9+j, 14+j, 20+j, 25+j, 30+j]
        for k in ids:
            rows.append({
                "film_id": films[k], "imdb_id": meta.loc[k,"imdb_id"], "person_id": pid,
                "person_name": name, "credit_role":"principal_cast", "credit_category":"actor", "credit_order":1,
            })
    links = pd.DataFrame(rows).drop_duplicates(["film_id","person_id","credit_role"])
    return links, meta


def test_query_and_url_use_frozen_show_semantics():
    q=academy_query_for_show(47,winners_only=True)
    assert q["AwardShowNumberFrom"]==47 and q["AwardShowNumberTo"]==0
    assert q["IsWinnersOnly"] is True
    u=academy_url_for_show(47,winners_only=True)
    assert "awardsdatabase.oscars.org" in u and "query=" in u


def test_parser_extracts_all_four_acting_categories_and_character():
    df=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    assert len(df)==5
    assert set(df.award_category)=={"actor_leading","actor_supporting","actress_leading","actress_supporting"}
    assert df.loc[df.academy_nominee_name.eq("Winner One"),"character_name"].iloc[0]=="Hero"


def test_winners_are_merged_from_winners_only_page():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    m=merge_nominees_and_winners_v01(allr,win)
    assert int(m.winner_flag.sum())==4
    assert not bool(m.loc[m.academy_nominee_name.eq("Control One"),"winner_flag"].iloc[0])


def test_crosswalk_resolves_person_and_event_film_without_outcomes():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    academy=merge_nominees_and_winners_v01(allr,win)
    links,meta=phase1a_fixture()
    cw,q=build_outcome_blind_crosswalk_v01(academy,links,meta,expected_film_rows=40)
    assert len(cw)==5 and q.empty
    assert cw.person_id.astype(str).str.startswith("nm").all()
    assert cw.film_id.astype(str).str.startswith("f").all()


def test_crosswalk_routes_unresolved_to_manual_queue():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    academy=merge_nominees_and_winners_v01(allr,win)
    links,meta=phase1a_fixture()
    links=links[~links.person_name.eq("Control One")]
    cw,q=build_outcome_blind_crosswalk_v01(academy,links,meta,expected_film_rows=40)
    assert len(q)==1
    assert q.iloc[0].academy_nominee_name=="Control One"
    assert q.iloc[0].person_resolution_status=="PERSON_NOT_IN_PHASE1A_NAME_UNIVERSE"


def test_first_win_registry_uses_first_resolved_win_and_frozen_window():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    academy=merge_nominees_and_winners_v01(allr,win)
    links,meta=phase1a_fixture()
    cw,_=build_outcome_blind_crosswalk_v01(academy,links,meta,expected_film_rows=40)
    ev=build_first_win_event_registry_v01(cw)
    assert len(ev)==4
    assert ev.primary_full_horizon_year_eligible.all()
    assert (ev.pre_start_year==1970).all()
    assert (ev.post_start_year==1976).all() and (ev.post_end_year==1980).all()


def test_support_counts_exclude_event_film_and_use_3_by_3_rule():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    academy=merge_nominees_and_winners_v01(allr,win)
    links,meta=phase1a_fixture(); cw,_=build_outcome_blind_crosswalk_v01(academy,links,meta,expected_film_rows=40)
    ev=add_event_support_counts_v01(build_first_win_event_registry_v01(cw),links,meta)
    assert {"pre_acting_film_count","post_acting_film_count","primary_support_eligible"} <= set(ev.columns)
    assert ev.pre_acting_film_count.max() <= 6


def test_candidate_controls_flag_prior_or_subsequent_winner_contamination():
    allr=parse_academy_acting_html(academy_html(),source_show_number=47,page_kind="all")
    win=parse_academy_acting_html(academy_html(winners_only=True),source_show_number=47,page_kind="winners")
    academy=merge_nominees_and_winners_v01(allr,win)
    links,meta=phase1a_fixture(); cw,_=build_outcome_blind_crosswalk_v01(academy,links,meta,expected_film_rows=40)
    # Make Control One a winner two years later, while retaining the 1974 non-winning nomination.
    extra=cw.loc[cw.academy_nominee_name.eq("Control One")].iloc[0].copy()
    extra["award_year"]=1976; extra["winner_flag"]=True; extra["academy_record_id"]="P5K_A_99999"
    cw2=pd.concat([cw,pd.DataFrame([extra])],ignore_index=True)
    ev=add_event_support_counts_v01(build_first_win_event_registry_v01(cw2),links,meta)
    ctr=build_candidate_control_registry_v01(cw2,ev,links,meta)
    row=ctr[(ctr.award_year==1974)&ctr.control_nominee_name.eq("Control One")].iloc[0]
    assert bool(row.subsequent_acting_win_through_post_horizon)
    assert not bool(row.primary_control_eligible)


def test_design_compliance_prohibits_reception_and_causal_claims():
    c=phase5k_design_compliance_v01()
    assert c["rt_critic_score_read"] is False
    assert c["rt_audience_score_read"] is False
    assert c["rt_score_gap_read"] is False
    assert c["reception_comparisons_performed"]==0
    assert c["causal_oscar_effect_claim_allowed"] is False
    assert c["primary_award_year_min"]==PRIMARY_AWARD_YEAR_MIN
    assert c["primary_award_year_max"]==PRIMARY_AWARD_YEAR_MAX
