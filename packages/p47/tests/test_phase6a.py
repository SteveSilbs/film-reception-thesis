from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmc_thesis.phase6a import (
    GROUP_ORDER,
    LEGACY_THEME_KEYWORDS,
    aggregate_review_text_for_films_v01,
    bh_adjust,
    build_film_level_language_features_v01,
    holm_adjust,
    ngram_discovery_and_replication_v01,
    omnibus_language_tests_v01,
    review_language_features_for_text_v01,
    select_close_reading_candidates_v01,
    theme_presence_tests_v01,
    validate_phase6a_handoff_v01,
)

RAW_COLS=["id","reviewId","creationDate","criticName","isTopCritic","originalScore","reviewState","publicatioName","reviewText","scoreSentiment","reviewUrl"]


def _review(film="f1",rid="r1",text="Excellent acting and beautiful cinematography.",top=False):
    return {"id":film,"reviewId":rid,"creationDate":"2020-01-01","criticName":"Critic","isTopCritic":top,"originalScore":"3/4","reviewState":"fresh","publicatioName":"Paper","reviewText":text,"scoreSentiment":"POSITIVE","reviewUrl":"https://example.test"}


def test_phase6a_requires_closed_phase5e():
    good={"estimator_model_fits_performed":0,"retuning_or_reselection_performed":False,"model_v2_overall_conclusion":"modest_task_specific_refinement_not_decisive_breakthrough","new_independent_v2_test_claim_from_2019_2023_allowed":False}
    compliance={}
    validate_phase6a_handoff_v01(good,compliance)
    bad=dict(good); bad["retuning_or_reselection_performed"]=True
    with pytest.raises(ValueError): validate_phase6a_handoff_v01(bad,compliance)


def test_review_aggregation_deduplicates_exact_review_ids(tmp_path:Path):
    rows=[_review(),_review(),_review("f1","r2","Bad and boring.",True),_review("outside","r3","Ignore")]
    p=tmp_path/"r.csv"; pd.DataFrame(rows,columns=RAW_COLS).to_csv(p,index=False)
    out,audit=aggregate_review_text_for_films_v01(p,film_ids=["f1"])
    assert audit["distinct_in_corpus_review_ids"]==2
    assert audit["redundant_in_corpus_review_rows"]==1
    assert out.loc[0,"nonempty_review_text_count"]==2
    assert out.loc[0,"nonempty_top_critic_review_text_count"]==1


def test_review_aggregation_rejects_conflicting_duplicate_review_text(tmp_path:Path):
    rows=[_review(),_review(text="Different text")]
    p=tmp_path/"r.csv"; pd.DataFrame(rows,columns=RAW_COLS).to_csv(p,index=False)
    with pytest.raises(ValueError,match="conflicting repeated reviewId"):
        aggregate_review_text_for_films_v01(p,film_ids=["f1"])


def test_review_language_features_use_word_boundaries_and_guiraud():
    f=review_language_features_for_text_v01("A beautiful visual style. Bad pacing! Maybe too long?")
    assert f["review_word_count"]>0
    assert f["lexical_diversity_guiraud"]>0
    assert f["positive_rate_per_1000_words"]>0
    assert f["negative_rate_per_1000_words"]>0
    assert f["theme_visual_style_present"]
    assert f["question_per_1000_words"]>0


def test_film_feature_builder_preserves_one_row_per_film_and_does_not_need_synopsis():
    docs=pd.DataFrame({"film_id":["f1","f2","f3"],"nonempty_review_text_count":[5,5,5],"nonempty_top_critic_review_text_count":[2,2,2],"archived_review_rows_distinct":[5,5,5],"distinct_critic_count_text_corpus":[5,5,5],"distinct_publication_count_text_corpus":[3,3,3],"all_review_text":["great acting","bad boring","smart story"],"top_critic_review_text":["great","bad","smart"]})
    outcomes=pd.DataFrame({"film_id":["f1","f2","f3"],"critic_score":[80,50,30],"audience_score":[50,52,70],"score_gap":[-30,2,40],"gap_direction_class":GROUP_ORDER})
    metadata=pd.DataFrame({"film_id":["f1","f2","f3"],"title":["A","B","C"],"release_date_us_rt":pd.to_datetime(["2000-01-01","2001-01-01","2002-01-01"])})
    out=build_film_level_language_features_v01(docs,outcomes,metadata)
    assert len(out)==3 and out["film_id"].nunique()==3
    assert "all_positive_rate_per_1000_words" in out
    assert "synopsis" not in out


def test_multiple_testing_adjustments_are_monotone_and_bounded():
    p=[0.001,0.02,0.03,0.8]
    b=bh_adjust(p); h=holm_adjust(p)
    assert np.all((b>=0)&(b<=1)); assert np.all((h>=0)&(h<=1))
    assert b[0]<=b[1]<=b[2]<=b[3]


def _text_docs_for_replication():
    rows=[]
    # Make "spectacle" reliably audience-higher in both periods and "portrait" critic-higher.
    for period,years in [("d",range(2000,2006)),("r",range(2015,2021))]:
        for y in years:
            for g in GROUP_ORDER:
                for i in range(12):
                    if g=="audience_higher": text="spectacle fun crowd "*3
                    elif g=="critic_higher": text="portrait intimate cinema "*3
                    else: text="ordinary movie review "*3
                    rows.append({"film_id":f"{period}{y}{g}{i}","release_year":y,"gap_direction_class":g,"all_review_text":text,"nonempty_review_text_count":5})
    return pd.DataFrame(rows)


def test_ngram_vocabulary_is_discovery_only_and_can_replicate():
    docs=_text_docs_for_replication()
    discovery,replication,audit=ngram_discovery_and_replication_v01(docs,min_df=5,max_df=.95,max_features=1000,discovery_q=.05,replication_q=.05,min_prevalence_diff=.10)
    assert audit["discovery_rows"]>0 and audit["replication_rows"]>0
    assert "spectacle" in set(discovery["term"])
    hit=replication.loc[replication["term"].eq("spectacle")]
    assert len(hit)==1 and bool(hit.iloc[0]["same_direction_as_discovery"])


def test_omnibus_and_theme_tests_report_effect_sizes_and_fdr():
    rows=[]
    for g,base in zip(GROUP_ORDER,[1.0,2.0,5.0]):
        for i in range(10):
            row={"gap_direction_class":g,"all_positive_rate_per_1000_words":base+i*.01}
            for theme in LEGACY_THEME_KEYWORDS: row[f"all_theme_{theme}_present"]=(g=="audience_higher") if theme=="humor_fun" else (i%2==0)
            rows.append(row)
    d=pd.DataFrame(rows)
    omni=omnibus_language_tests_v01(d,["all_positive_rate_per_1000_words"])
    themes=theme_presence_tests_v01(d,"all_")
    assert omni.iloc[0]["effect_size_epsilon_sq"]>0 and "fdr_bh_q" in omni
    assert set(themes["theme"])==set(LEGACY_THEME_KEYWORDS) and "cramers_v" in themes


def test_close_reading_candidates_are_deterministic_six_per_group():
    rows=[]
    for gi,g in enumerate(GROUP_ORDER):
        for i in range(10): rows.append({"gap_direction_class":g,"film_id":f"{g}{i}","title":f"T{i}","release_year":2000+i,"critic_score":50,"audience_score":50+i,"score_gap":(-20 if gi==0 else 0 if gi==1 else 20)+i,"nonempty_review_text_count":10+i})
    d=pd.DataFrame(rows)
    a=select_close_reading_candidates_v01(d); b=select_close_reading_candidates_v01(d)
    pd.testing.assert_frame_equal(a,b)
    assert a.groupby("gap_direction_class").size().to_dict()=={g:6 for g in GROUP_ORDER}


def test_degenerate_constant_language_features_do_not_crash_inference():
    rows=[]
    for g in GROUP_ORDER:
        for i in range(5):
            row={"gap_direction_class":g,"all_positive_rate_per_1000_words":0.0}
            for theme in LEGACY_THEME_KEYWORDS:
                row[f"all_theme_{theme}_present"]=False
            rows.append(row)
    d=pd.DataFrame(rows)
    omni=omnibus_language_tests_v01(d,["all_positive_rate_per_1000_words"])
    themes=theme_presence_tests_v01(d,"all_")
    assert float(omni.iloc[0]["statistic"])==0.0 and float(omni.iloc[0]["p_value"])==1.0
    assert (themes["chi2_statistic"]==0.0).all() and (themes["p_value"]==1.0).all()


def test_persistent_review_count_names_are_not_raw_text_columns():
    cols=["nonempty_review_text_count","nonempty_top_critic_review_text_count","all_review_word_count"]
    forbidden={"all_review_text","top_critic_review_text","review_text","reviewtext"}
    assert not any(str(c).strip().casefold() in forbidden or str(c).strip().casefold().endswith("_review_text") for c in cols)
    assert any(str(c).strip().casefold() in forbidden or str(c).strip().casefold().endswith("_review_text") for c in ["all_review_text"])
