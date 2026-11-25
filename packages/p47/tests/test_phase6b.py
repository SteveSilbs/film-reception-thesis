import pandas as pd
import pytest

from dmc_thesis.phase6b import (
    ERA_ORDER,
    PAIR_GROUPS,
    coding_codebook_v01,
    prepare_pair_universe_v01,
    reliability_recode_subset_v01,
    select_era_balanced_pairs_v01,
    select_review_metadata_v01,
    strict_pair_candidates_v01,
    validate_phase6b_handoff_v01,
)


def _features():
    rows=[]
    eras=[1975,1995,2005,2015,2020]
    for eidx, year in enumerate(eras):
        for j in range(4):
            g = PAIR_GROUPS[j%2]
            # same critic bin/support/genre/mpa/pattern within era; two distinct candidate strata by genre
            rows.append({
                "film_id":f"f{eidx}_{j}", "title":f"Film {eidx}-{j}", "release_year":year+j%2,
                "critic_score":70+(j%2), "audience_score":50 if g=="critic_higher" else 90,
                "score_gap":-20 if g=="critic_higher" else 20, "gap_direction_class":g,
                "nonempty_review_text_count":30+j, "nonempty_top_critic_review_text_count":5,
            })
    return pd.DataFrame(rows)


def _metadata(features):
    rows=[]
    for i,r in features.iterrows():
        # make two genres per era so two pair candidates survive exact stratum matching
        genre = "Drama" if int(r.film_id.split('_')[1]) < 2 else "Comedy"
        rows.append({"film_id":r.film_id,"genre_primary_rt":genre,"mpa_rating":"R","tmdb_us_theatrical_pattern":"theatrical"})
    return pd.DataFrame(rows)


def test_handoff_rejects_model_reopening():
    with pytest.raises(ValueError):
        validate_phase6b_handoff_v01({"estimator_model_fits_performed":1}, {})


def test_pair_universe_uses_strict_keys_and_no_language_columns():
    f=_features(); m=_metadata(f)
    u=prepare_pair_universe_v01(f,m,min_reviews_per_film=10)
    assert len(u)==len(f)
    assert "strict_stratum_id" in u
    assert not any("theme_" in c or "sentiment" in c for c in u.columns)


def test_pair_candidate_and_era_selection_are_deterministic():
    f=_features(); m=_metadata(f); u=prepare_pair_universe_v01(f,m,min_reviews_per_film=10)
    c=strict_pair_candidates_v01(u)
    assert set(c.release_era)==set(ERA_ORDER)
    s1,a1=select_era_balanced_pairs_v01(c,pairs_per_era=2,max_pairs_per_genre=3)
    s2,a2=select_era_balanced_pairs_v01(c,pairs_per_era=2,max_pairs_per_genre=3)
    pd.testing.assert_frame_equal(s1,s2); pd.testing.assert_frame_equal(a1,a2)
    assert len(s1)==10
    assert (s1.release_era.value_counts()==2).all()


def test_review_selection_is_metadata_only_and_deterministic():
    f=_features(); m=_metadata(f); u=prepare_pair_universe_v01(f,m,min_reviews_per_film=10)
    c=strict_pair_candidates_v01(u); pairs,_=select_era_balanced_pairs_v01(c,pairs_per_era=2,max_pairs_per_genre=3)
    rows=[]
    for film in set(pairs.critic_higher_film_id) | set(pairs.audience_higher_film_id):
        for k in range(10):
            rows.append({"id":film,"reviewId":f"{film}_r{k}","criticName":f"C{k}","isTopCritic":k<4,"publicatioName":f"P{k%6}"})
    reviews=pd.DataFrame(rows)
    r1=select_review_metadata_v01(reviews,pairs,reviews_per_film=6,target_top_critic_reviews=3,random_seed=1)
    r2=select_review_metadata_v01(reviews,pairs,reviews_per_film=6,target_top_critic_reviews=3,random_seed=1)
    pd.testing.assert_frame_equal(r1,r2)
    assert len(r1)==120
    assert "reviewText" not in r1.columns
    assert (r1.groupby("film_id").size()==6).all()


def test_reliability_subset_is_frozen_fraction():
    reviews=pd.DataFrame({"review_id":[f"r{i}" for i in range(100)],"pair_id":"p","blind_film_id":"b","review_slot":1,"film_id":"f","is_top_critic":False,"critic_name":"","publication_name":"","selection_method":"x"})
    out=reliability_recode_subset_v01(reviews,fraction=.2,random_seed=2)
    assert len(out)==20


def test_codebook_prespecifies_primary_robust_codes():
    cb=coding_codebook_v01()
    assert len(cb)==12
    primary=set(cb.loc[cb.status.eq("primary_robust"),"code_name"])
    assert {"acting_performance","emotion_heart","humor_fun","fan_ip_nostalgia","uncertainty_hedging"}.issubset(primary)
