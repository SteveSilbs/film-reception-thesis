import pandas as pd
import pytest

from dmc_thesis.phase6b_v022 import (
    availability_by_blind_film_v022,
    availability_by_pair_v022,
    coding_coverage_decision_v022,
    validate_phase6b_v022_handoff,
)


def _selected():
    rows=[]
    for p in range(1,4):
        for side in ["A","B"]:
            for slot in range(1,7):
                rows.append({"pair_id":f"P{p:02d}","blind_film_id":f"P{p:02d}_{side}","review_id":f"r{p}_{side}_{slot}"})
    return pd.DataFrame(rows)


def _recode(selected):
    return pd.DataFrame({"review_id":selected["review_id"].head(7).tolist()})


def test_availability_by_blind_film_counts_codable_and_recode_units():
    s=_selected(); r=_recode(s)
    u=pd.DataFrame({"review_id":["r1_A_1","r1_A_2","r2_B_1"],"unavailable_reason":["x","x","x"]})
    out=availability_by_blind_film_v022(s,r,u,primary_min_codable_reviews_per_film=4,expected_blind_films=6)
    a=out.loc[out["blind_film_id"].eq("P01_A")].iloc[0]
    assert a["codable_review_ids"]==4 and a["unavailable_review_ids"]==2
    assert a["film_coverage_status"]=="primary_partial_coverage"
    assert out["frozen_review_ids"].sum()==36


def test_pair_rule_retains_partial_pair_but_downgrades_side_below_four():
    s=_selected(); r=_recode(s)
    u=pd.DataFrame({"review_id":["r1_A_1","r1_A_2","r2_B_1","r2_B_2","r2_B_3"],"unavailable_reason":["x"]*5})
    f=availability_by_blind_film_v022(s,r,u,primary_min_codable_reviews_per_film=4,expected_blind_films=6)
    p=availability_by_pair_v022(f,primary_min_codable_reviews_per_film=4,expected_pairs=3)
    p1=p.loc[p["pair_id"].eq("P01")].iloc[0]
    p2=p.loc[p["pair_id"].eq("P02")].iloc[0]
    assert bool(p1["included_in_primary_matched_pair_synthesis"])
    assert p1["pair_synthesis_status"]=="primary_partial"
    assert not bool(p2["included_in_primary_matched_pair_synthesis"])
    assert "contextual_only" in p2["pair_synthesis_status"]


def test_all_contextual_reviews_remain_in_coding_scope():
    s=_selected(); r=_recode(s)
    u=pd.DataFrame({"review_id":["r2_B_1","r2_B_2","r2_B_3"],"unavailable_reason":["x"]*3})
    f=availability_by_blind_film_v022(s,r,u,expected_blind_films=6)
    p=availability_by_pair_v022(f,expected_pairs=3)
    d=coding_coverage_decision_v022(f,p)
    assert d["contextual_only_pairs"]==1
    assert d["all_codable_reviews_remain_in_blinded_coding_packet"] is True
    assert d["contextual_pair_reviews_still_coded"] is True
    assert d["post_freeze_review_substitutions"]==0


def test_no_unavailable_reviews_yields_full_pairs():
    s=_selected(); r=_recode(s)
    u=pd.DataFrame(columns=["review_id","unavailable_reason"])
    f=availability_by_blind_film_v022(s,r,u,expected_blind_films=6)
    p=availability_by_pair_v022(f,expected_pairs=3)
    assert (p["pair_synthesis_status"]=="primary_full").all()


def test_handoff_requires_accounting_and_no_substitution():
    v01s={"selected_pairs":10,"selected_films":20,"selected_reviews":120,"review_quotations_examined":0}
    v01c={k:False for k in ["review_text_column_read_during_design_freeze","review_quotations_examined_during_design_freeze","review_wording_used_for_pair_selection","review_language_features_used_for_pair_selection","reception_group_or_scores_exposed_in_blinded_coding_template","model_v1_modified","model_v2_modified","phase5_model_development_reopened","causal_interpretation_allowed","pre_release_prediction_claim_allowed"]}
    v02s={"frozen_selected_reviews":120,"primary_blinded_coding_units":105,"unavailable_frozen_review_texts":15,"reliability_recode_units":20,"unavailable_reliability_recode_ids":4,"post_freeze_review_substitutions":0}
    v02c={"review_text_read_scope_limited_to_frozen_120_review_ids":True,"unavailable_frozen_review_ids_retained_in_audit":True,"primary_coding_packet_blind_to_pair_film_review_identity":True,"primary_coding_packet_blind_to_scores_and_reception_group":True,"primary_coding_packet_blind_to_critic_and_publication":True,"unavailable_frozen_review_texts_substituted":False,"review_text_persisted_in_reports":False,"phase6b_v01_sample_review_ids_codebook_hypotheses_changed":False,"model_v1_modified":False,"model_v2_modified":False,"phase5_model_development_reopened":False,"causal_interpretation_allowed":False,"pre_release_prediction_claim_allowed":False}
    audit={"post_freeze_review_substitution_performed":False}
    selected=pd.DataFrame({"review_id":[f"r{i}" for i in range(120)]})
    recode=pd.DataFrame({"review_id":[f"r{i}" for i in range(24)]})
    unavailable=pd.DataFrame({"review_id":[f"r{i}" for i in range(15)],"unavailable_reason":["x"]*15})
    validate_phase6b_v022_handoff(v01s,v01c,v02s,v02c,audit,selected,recode,unavailable)
    bad=dict(v02s); bad["post_freeze_review_substitutions"]=1
    with pytest.raises(ValueError):
        validate_phase6b_v022_handoff(v01s,v01c,bad,v02c,audit,selected,recode,unavailable)


def test_unavailable_id_uniqueness_is_required():
    v01s={"selected_pairs":10,"selected_films":20,"selected_reviews":120,"review_quotations_examined":0}
    v01c={k:False for k in ["review_text_column_read_during_design_freeze","review_quotations_examined_during_design_freeze","review_wording_used_for_pair_selection","review_language_features_used_for_pair_selection","reception_group_or_scores_exposed_in_blinded_coding_template","model_v1_modified","model_v2_modified","phase5_model_development_reopened","causal_interpretation_allowed","pre_release_prediction_claim_allowed"]}
    v02s={"frozen_selected_reviews":120,"primary_blinded_coding_units":118,"unavailable_frozen_review_texts":2,"reliability_recode_units":24,"unavailable_reliability_recode_ids":0,"post_freeze_review_substitutions":0}
    v02c={"review_text_read_scope_limited_to_frozen_120_review_ids":True,"unavailable_frozen_review_ids_retained_in_audit":True,"primary_coding_packet_blind_to_pair_film_review_identity":True,"primary_coding_packet_blind_to_scores_and_reception_group":True,"primary_coding_packet_blind_to_critic_and_publication":True,"unavailable_frozen_review_texts_substituted":False,"review_text_persisted_in_reports":False,"phase6b_v01_sample_review_ids_codebook_hypotheses_changed":False,"model_v1_modified":False,"model_v2_modified":False,"phase5_model_development_reopened":False,"causal_interpretation_allowed":False,"pre_release_prediction_claim_allowed":False}
    selected=pd.DataFrame({"review_id":[f"r{i}" for i in range(120)]}); recode=pd.DataFrame({"review_id":[f"r{i}" for i in range(24)]})
    unavailable=pd.DataFrame({"review_id":["r1","r1"],"unavailable_reason":["x","x"]})
    with pytest.raises(ValueError,match="unique"):
        validate_phase6b_v022_handoff(v01s,v01c,v02s,v02c,{"post_freeze_review_substitution_performed":False},selected,recode,unavailable)
