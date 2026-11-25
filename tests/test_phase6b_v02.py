import pandas as pd
import pytest

from dmc_thesis.phase6b_v02 import (
    FORBIDDEN_PACKET_COLUMNS,
    assert_blinded_packet_v02,
    build_primary_coding_packet_v02,
    build_recode_packet_v02,
    private_packet_manifest_records_v02,
    resolve_frozen_review_texts_v02,
    validate_phase6b_v02_handoff,
)


def _selected(n=6):
    rows=[]
    for i in range(n):
        rows.append({
            "review_id":f"r{i}",
            "pair_id":f"P{i//2+1:02d}",
            "blind_film_id":f"B{i//3+1:02d}",
            "review_slot":i%6+1,
            "is_top_critic":bool(i%2==0),
            "critic_name":f"Critic {i}",
            "publication_name":f"Pub {i}",
        })
    return pd.DataFrame(rows)


def _resolved(n=6):
    return pd.DataFrame({
        "review_id":[f"r{i}" for i in range(n)],
        "raw_review_text_sha256":[f"raw{i}" for i in range(n)],
        "coding_text_sha256":[f"clean{i}" for i in range(n)],
        "review_text_for_coding":[f"Review text {i}." for i in range(n)],
    })


def test_resolve_frozen_reviews_deduplicates_identical_rows_and_cleans_text():
    raw=pd.DataFrame({
        "reviewId":["r1","r1","r2"],
        "reviewText":["[Full Review in Spanish] Good &#8217; film.","[Full Review in Spanish] Good &#8217; film.","Content Review: Fine film."],
    })
    out,audit=resolve_frozen_review_texts_v02(raw,["r1","r2"])
    assert len(out)==2
    assert audit["exact_duplicate_source_rows_canonicalized"]==1
    assert audit["conflicting_review_text_ids"]==0
    text=" ".join(out["review_text_for_coding"]).lower()
    assert "full review in spanish" not in text
    assert "content review" not in text


def test_resolve_frozen_reviews_rejects_conflicting_duplicate_text():
    raw=pd.DataFrame({"reviewId":["r1","r1"],"reviewText":["one","two"]})
    with pytest.raises(ValueError, match="conflicting review text"):
        resolve_frozen_review_texts_v02(raw,["r1"])


def test_resolve_frozen_reviews_retains_missing_or_empty_ids_as_unavailable_without_substitution():
    raw=pd.DataFrame({"reviewId":["r1","r2"],"reviewText":["one",""]})
    out,audit=resolve_frozen_review_texts_v02(raw,["r1","r2","r3"])
    assert list(out["review_id"])==["r1"]
    assert audit["frozen_review_ids_requested"]==3
    assert audit["frozen_review_ids_resolved"]==1
    assert audit["frozen_review_ids_unavailable"]==2
    assert audit["post_freeze_review_substitution_performed"] is False
    got={r["review_id"]:r["unavailable_reason"] for r in audit["unavailable_frozen_reviews"]}
    assert got=={"r2":"empty_source_review_text","r3":"source_review_row_missing"}


def test_primary_packet_omits_unavailable_frozen_review_without_replacement():
    selected=_selected()
    resolved=_resolved().loc[lambda x: x["review_id"].ne("r2")].reset_index(drop=True)
    packet,key=build_primary_coding_packet_v02(selected,resolved,random_seed=42)
    assert len(packet)==5 and len(key)==5
    assert "r2" not in set(key["review_id"])
    assert set(key["review_id"])==set(selected["review_id"])-{"r2"}


def test_primary_packet_is_blinded_and_deterministic():
    selected=_selected(); resolved=_resolved()
    p1,k1=build_primary_coding_packet_v02(selected,resolved,random_seed=42)
    p2,k2=build_primary_coding_packet_v02(selected,resolved,random_seed=42)
    pd.testing.assert_frame_equal(p1,p2)
    pd.testing.assert_frame_equal(k1,k2)
    assert not (FORBIDDEN_PACKET_COLUMNS & set(p1.columns))
    assert p1["coding_unit_id"].str.match(r"P6B_U_\d{3}").all()
    assert (p1["coding_status"]=="not_started").all()
    assert len(k1)==len(selected)
    assert set(k1["review_id"])==set(selected["review_id"])


def test_assert_blinded_packet_rejects_identity_or_outcome_column():
    p,_=build_primary_coding_packet_v02(_selected(),_resolved(),random_seed=42)
    bad=p.copy(); bad["critic_score"]=50
    with pytest.raises(ValueError, match="forbidden columns"):
        assert_blinded_packet_v02(bad)


def test_recode_packet_is_blinded_and_maps_only_codable_frozen_subset():
    selected=_selected(); resolved=_resolved().loc[lambda x: x["review_id"].ne("r4")].reset_index(drop=True)
    primary,key=build_primary_coding_packet_v02(selected,resolved,random_seed=42)
    recode=pd.DataFrame({"recode_id":["RC1","RC2"],"review_id":["r1","r4"]})
    rp,rk=build_recode_packet_v02(recode,key,resolved,random_seed=43)
    assert len(rp)==1 and len(rk)==1
    assert not (FORBIDDEN_PACKET_COLUMNS & set(rp.columns))
    assert set(rk["review_id"])=={"r1"}
    assert rp["recode_coding_unit_id"].str.match(r"P6B_R_\d{3}").all()


def test_handoff_validation_requires_frozen_counts_and_closed_design():
    summary={"selected_pairs":10,"selected_films":20,"selected_reviews":120,"review_quotations_examined":0}
    compliance={
        "review_text_column_read_during_design_freeze":False,
        "review_quotations_examined_during_design_freeze":False,
        "review_wording_used_for_pair_selection":False,
        "review_language_features_used_for_pair_selection":False,
        "reception_group_or_scores_exposed_in_blinded_coding_template":False,
        "model_v1_modified":False,"model_v2_modified":False,"phase5_model_development_reopened":False,
        "causal_interpretation_allowed":False,"pre_release_prediction_claim_allowed":False,
        "future_quote_pool_limited_to_frozen_review_ids":True,
    }
    selected=pd.DataFrame({"review_id":[f"r{i}" for i in range(120)]})
    recode=pd.DataFrame({"review_id":[f"r{i}" for i in range(24)]})
    codebook=pd.DataFrame({"x":range(12)})
    hypotheses=pd.DataFrame({"x":range(10)})
    validate_phase6b_v02_handoff(summary,compliance,selected,recode,codebook,hypotheses)
    bad=dict(compliance); bad["review_text_column_read_during_design_freeze"]=True
    with pytest.raises(ValueError):
        validate_phase6b_v02_handoff(summary,bad,selected,recode,codebook,hypotheses)


def test_private_packet_manifest_schema_and_roles():
    records=[("primary_blinded_coding_packet","data/interim/a.csv",120,123,"abc")]
    out=private_packet_manifest_records_v02(records)
    assert list(out.columns)==["artifact_role","path","rows","bytes","sha256"]
    assert out.iloc[0]["artifact_role"]=="primary_blinded_coding_packet"
